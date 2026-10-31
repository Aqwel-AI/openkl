#include "openkl/storage/nvme_stream.hpp"
#include "openkl/compute/engine.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <cstring>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <cerrno>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

namespace openkl {
namespace nvme {

namespace {
constexpr const char* NVME_MAGIC = "OKL_NVME";
constexpr size_t PAGE_SIZE_BYTES = 4096;

struct ScopedFile {
    int fd;
    explicit ScopedFile(int value) : fd(value) {}
    ~ScopedFile() { if (fd >= 0) ::close(fd); }
    ScopedFile(const ScopedFile&) = delete;
};

bool read_exact_at(int fd, void* data, size_t bytes, size_t offset) {
    auto* destination = static_cast<char*>(data);
    size_t completed = 0;
    while (completed < bytes) {
        ssize_t count = ::pread(fd, destination + completed, bytes - completed, offset + completed);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) {
            if (count == 0) errno = EIO;
            return false;
        }
        completed += static_cast<size_t>(count);
    }
    return true;
}
}

NVMeDirectStreamer::NVMeDirectStreamer(const std::string& filepath, const NVMeStreamOptions& options)
    : filepath_(filepath), options_(options) {
    if (options_.batch_size_rows == 0) throw std::invalid_argument("NVMe batch size must be positive");
    open_file();
    try { read_header(); }
    catch (...) { close_file(); throw; }
}

NVMeDirectStreamer::~NVMeDirectStreamer() {
    close_file();
}

void NVMeDirectStreamer::open_file() {
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (options_.direct_io) {
        flags |= O_DIRECT;
    }
#endif

    fd_ = ::open(filepath_.c_str(), flags);
    if (fd_ < 0) {
        // Fallback without O_DIRECT if filesystem does not support alignment
        fd_ = ::open(filepath_.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("NVMeDirectStreamer: Failed to open file " + filepath_);
        }
    }

#if defined(__APPLE__) && defined(F_NOCACHE)
    if (options_.direct_io) {
        // Disable OS page cache on macOS to stream directly from NVMe
        ::fcntl(fd_, F_NOCACHE, 1);
    }
#endif

    struct stat st;
    if (::fstat(fd_, &st) == 0) {
        file_size_ = static_cast<size_t>(st.st_size);
    }
}

void NVMeDirectStreamer::close_file() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void NVMeDirectStreamer::read_header() {
    if (file_size_ < 20) {
        throw std::runtime_error("NVMeDirectStreamer: File too small or corrupt: " + filepath_);
    }

    // O_DIRECT requires aligned addresses, lengths, and offsets. Metadata has
    // variable-length fields, so read it using a separate buffered descriptor.
    ScopedFile metadata_fd(-1);
#if defined(__linux__) && defined(O_DIRECT)
    if (options_.direct_io) {
        metadata_fd.fd = ::open(filepath_.c_str(), O_RDONLY);
        if (metadata_fd.fd < 0) throw std::runtime_error("NVMeDirectStreamer: Cannot open metadata " + filepath_);
    }
#endif
    int header_fd = metadata_fd.fd >= 0 ? metadata_fd.fd : fd_;
    auto read_header_field = [&](void* destination, size_t bytes, size_t offset) {
        if (offset > file_size_ || bytes > file_size_ - offset || !read_exact_at(header_fd, destination, bytes, offset))
            throw std::runtime_error("NVMeDirectStreamer: Truncated or invalid header in " + filepath_);
    };
    char magic[8];
    read_header_field(magic, 8, 0);
    if (std::memcmp(magic, NVME_MAGIC, 8) != 0) {
        throw std::runtime_error("NVMeDirectStreamer: Invalid magic header in " + filepath_);
    }

    uint64_t total_rows_u64 = 0;
    uint32_t num_cols = 0;
    size_t offset = 8;

    read_header_field(&total_rows_u64, sizeof(uint64_t), offset);
    offset += sizeof(uint64_t);
    total_rows_ = static_cast<size_t>(total_rows_u64);

    read_header_field(&num_cols, sizeof(uint32_t), offset);
    offset += sizeof(uint32_t);
    if (num_cols > (file_size_ - offset) / 16)
        throw std::runtime_error("NVMeDirectStreamer: Invalid column count in header");

    col_names_.resize(num_cols);
    col_types_.resize(num_cols);
    col_offsets_.resize(num_cols);

    for (uint32_t c = 0; c < num_cols; ++c) {
        uint32_t name_len = 0;
        read_header_field(&name_len, sizeof(uint32_t), offset);
        offset += sizeof(uint32_t);
        if (offset > file_size_ || name_len > file_size_ - offset)
            throw std::runtime_error("NVMeDirectStreamer: Invalid name length in header");

        std::string col_name(name_len, '\0');
        read_header_field(col_name.data(), name_len, offset);
        offset += name_len;
        col_names_[c] = std::move(col_name);

        uint32_t dt_raw = 0;
        read_header_field(&dt_raw, sizeof(uint32_t), offset);
        offset += sizeof(uint32_t);
        col_types_[c] = static_cast<DataType>(dt_raw);

        uint64_t col_data_offset = 0;
        read_header_field(&col_data_offset, sizeof(uint64_t), offset);
        offset += sizeof(uint64_t);
        col_offsets_[c] = static_cast<size_t>(col_data_offset);
    }

    header_size_ = ((offset + PAGE_SIZE_BYTES - 1) / PAGE_SIZE_BYTES) * PAGE_SIZE_BYTES;

    total_batches_ = (total_rows_ + options_.batch_size_rows - 1) / options_.batch_size_rows;
    current_batch_idx_ = 0;
    rows_read_ = 0;
}

void NVMeDirectStreamer::reset() {
    current_batch_idx_ = 0;
    rows_read_ = 0;
}

bool NVMeDirectStreamer::has_next() {
    return rows_read_ < total_rows_;
}

std::shared_ptr<Table> NVMeDirectStreamer::next_batch() {
    if (!has_next()) return nullptr;

    auto start_time = std::chrono::high_resolution_clock::now();

    size_t batch_rows = std::min(options_.batch_size_rows, total_rows_ - rows_read_);
    size_t row_start = rows_read_;

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(col_names_.size());

    size_t batch_ram_bytes = 0;

    for (size_t c = 0; c < col_names_.size(); ++c) {
        // Check projection pushdown
        if (!options_.projection.empty()) {
            bool requested = false;
            for (const auto& proj_col : options_.projection) {
                if (proj_col == col_names_[c]) { requested = true; break; }
            }
            if (!requested) continue;
        }

        DataType dt = col_types_[c];
        size_t elem_size = data_type_size(dt);
        size_t chunk_bytes = batch_rows * elem_size;
        batch_ram_bytes += chunk_bytes;

        size_t file_col_offset = col_offsets_[c] + (row_start * elem_size);

        DeviceType dev = DeviceType::CPU;
#ifdef OPENKL_ENABLE_METAL
        void* native_h = nullptr;
        if (options_.enable_gpu_direct && metal::is_available()) {
            void* mapped_ptr = metal::map_file_to_metal_buffer(fd_, file_col_offset, chunk_bytes, &native_h);
            if (mapped_ptr) {
                dev = DeviceType::Metal;
                stats_.gpu_direct_used = true;
                auto metal_buf = Buffer::from_data(mapped_ptr, chunk_bytes, DeviceType::CPU);
                columns.push_back(std::make_shared<Column>(dt, batch_rows, std::move(metal_buf), nullptr, col_names_[c]));
                continue;
            }
        }
#endif

        auto buf = Buffer::create(chunk_bytes, dev);
        bool complete = read_exact_at(fd_, buf->data(), chunk_bytes, file_col_offset);
#if defined(__linux__) && defined(O_DIRECT)
        if (!complete && errno == EINVAL && options_.direct_io) {
            // An odd tail, batch offset, or CPU buffer may not meet the device's
            // direct-I/O alignment. Retain direct reads for eligible requests.
            ScopedFile fallback(::open(filepath_.c_str(), O_RDONLY));
            complete = fallback.fd >= 0 && read_exact_at(fallback.fd, buf->data(), chunk_bytes, file_col_offset);
        }
#endif
        if (!complete) {
            throw std::runtime_error("NVMeDirectStreamer: Incomplete read of column " + col_names_[c]);
        }

        stats_.total_bytes_read += chunk_bytes;
        columns.push_back(std::make_shared<Column>(dt, batch_rows, std::move(buf), nullptr, col_names_[c]));
    }

    rows_read_ += batch_rows;
    current_batch_idx_++;
    stats_.total_rows_streamed += batch_rows;

    auto end_time = std::chrono::high_resolution_clock::now();
    double batch_time = std::chrono::duration<double>(end_time - start_time).count();
    stats_.total_time_sec += batch_time;
    if (stats_.total_time_sec > 0.0) {
        stats_.throughput_gb_sec = (stats_.total_bytes_read / (1024.0 * 1024.0 * 1024.0)) / stats_.total_time_sec;
    }

    stats_.peak_ram_bytes = std::max(stats_.peak_ram_bytes, batch_ram_bytes * options_.ring_buffer_slots);

    return Table::create(columns);
}

void write_nvme_dataset(const std::string& filepath, const Table& table) {
    int fd = ::open(filepath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw std::runtime_error("write_nvme_dataset: Cannot open file " + filepath);
    }

    size_t num_rows = table.num_rows();
    size_t num_cols = table.num_columns();

    // Estimate header size
    size_t header_len = 8 + sizeof(uint64_t) + sizeof(uint32_t);
    for (size_t c = 0; c < num_cols; ++c) {
        header_len += sizeof(uint32_t) + table.column_names()[c].size() + sizeof(uint32_t) + sizeof(uint64_t);
    }
    size_t data_start_offset = ((header_len + PAGE_SIZE_BYTES - 1) / PAGE_SIZE_BYTES) * PAGE_SIZE_BYTES;

    // Build header
    std::vector<uint8_t> header_bytes(data_start_offset, 0);
    std::memcpy(header_bytes.data(), NVME_MAGIC, 8);
    size_t off = 8;

    uint64_t r64 = static_cast<uint64_t>(num_rows);
    std::memcpy(header_bytes.data() + off, &r64, sizeof(uint64_t));
    off += sizeof(uint64_t);

    uint32_t c32 = static_cast<uint32_t>(num_cols);
    std::memcpy(header_bytes.data() + off, &c32, sizeof(uint32_t));
    off += sizeof(uint32_t);

    size_t current_data_offset = data_start_offset;
    for (size_t c = 0; c < num_cols; ++c) {
        auto col = table.get_column(c);
        const std::string& name = col->name();
        uint32_t name_len = static_cast<uint32_t>(name.size());
        std::memcpy(header_bytes.data() + off, &name_len, sizeof(uint32_t));
        off += sizeof(uint32_t);

        std::memcpy(header_bytes.data() + off, name.data(), name_len);
        off += name_len;

        uint32_t dt_raw = static_cast<uint32_t>(col->type());
        std::memcpy(header_bytes.data() + off, &dt_raw, sizeof(uint32_t));
        off += sizeof(uint32_t);

        uint64_t col_data_off = static_cast<uint64_t>(current_data_offset);
        std::memcpy(header_bytes.data() + off, &col_data_off, sizeof(uint64_t));
        off += sizeof(uint64_t);

        size_t col_byte_size = (col->type() == DataType::Vector)
            ? (col->size() * col->dimension() * sizeof(float))
            : (col->size() * data_type_size(col->type()));
        current_data_offset += ((col_byte_size + 63) / 64) * 64; // 64-byte alignment
    }

    if (::pwrite(fd, header_bytes.data(), header_bytes.size(), 0) != static_cast<ssize_t>(header_bytes.size())) {
        ::close(fd);
        throw std::runtime_error("write_nvme_dataset: Header write failure");
    }

    // Write column payloads
    current_data_offset = data_start_offset;
    for (size_t c = 0; c < num_cols; ++c) {
        auto col = table.get_column(c);
        size_t col_byte_size = (col->type() == DataType::Vector)
            ? (col->size() * col->dimension() * sizeof(float))
            : (col->size() * data_type_size(col->type()));

        const void* ptr = col->buffer() ? col->buffer()->data() : nullptr;
        if (ptr && col_byte_size > 0) {
            if (::pwrite(fd, ptr, col_byte_size, current_data_offset) != static_cast<ssize_t>(col_byte_size)) {
                ::close(fd);
                throw std::runtime_error("write_nvme_dataset: Column data write failure");
            }
        }
        current_data_offset += ((col_byte_size + 63) / 64) * 64;
    }

    ::close(fd);
}

void generate_nvme_bench_dataset(const std::string& filepath, size_t num_rows) {
    std::vector<int32_t> shipdate(num_rows);
    std::vector<float> discount(num_rows);
    std::vector<float> quantity(num_rows);
    std::vector<float> extendedprice(num_rows);

    for (size_t i = 0; i < num_rows; ++i) {
        // TPC-H lineitem simulated values
        shipdate[i] = 19940101 + static_cast<int32_t>(i % 365);
        discount[i] = 0.05f + static_cast<float>((i % 3)) * 0.01f;
        quantity[i] = static_cast<float>(10 + (i % 30));
        extendedprice[i] = static_cast<float>(1000 + (i % 5000));
    }

    auto col_date = Column::from_vector<int32_t>(shipdate, DeviceType::CPU, "l_shipdate");
    auto col_disc = Column::from_vector<float>(discount, DeviceType::CPU, "l_discount");
    auto col_qty = Column::from_vector<float>(quantity, DeviceType::CPU, "l_quantity");
    auto col_price = Column::from_vector<float>(extendedprice, DeviceType::CPU, "l_extendedprice");

    auto tbl = Table::create({col_date, col_disc, col_qty, col_price});
    write_nvme_dataset(filepath, *tbl);
}

NVMeStreamStats run_tpch_q6_nvme(const std::string& filepath,
                                 double* out_revenue,
                                 const NVMeStreamOptions& options) {
    NVMeStreamOptions opt = options;
    opt.projection = {"l_shipdate", "l_discount", "l_quantity", "l_extendedprice"};

    NVMeDirectStreamer streamer(filepath, opt);
    double total_revenue = 0.0;

    while (streamer.has_next()) {
        auto batch = streamer.next_batch();
        if (!batch) break;

        const int32_t* dates = batch->get_column("l_shipdate")->data<int32_t>();
        const float* discs = batch->get_column("l_discount")->data<float>();
        const float* qtys = batch->get_column("l_quantity")->data<float>();
        const float* prices = batch->get_column("l_extendedprice")->data<float>();
        size_t n = batch->num_rows();

        for (size_t i = 0; i < n; ++i) {
            if (dates[i] >= 19940101 && dates[i] <= 19941231 &&
                discs[i] >= 0.05f && discs[i] <= 0.07f &&
                qtys[i] < 24.0f) {
                total_revenue += static_cast<double>(prices[i]) * static_cast<double>(discs[i]);
            }
        }
    }

    if (out_revenue) *out_revenue = total_revenue;
    return streamer.stats();
}

} // namespace nvme
} // namespace openkl

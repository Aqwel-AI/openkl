#include "openkl/storage/parquet_tensor.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <vector>

namespace openkl {
namespace storage {

static const uint8_t PARQUET_MAGIC[4] = { 'P', 'A', 'R', '1' };

static inline size_t align64(size_t n) {
    return (n + 63) & ~size_t(63);
}

void ParquetTensorConnector::write_parquet_tensors(const std::string& filepath,
                                                  const std::map<std::string, std::shared_ptr<NDArray>>& tensors) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("ParquetTensorConnector: Failed to open file for writing: " + filepath);
    }

    // 1. Write header PAR1 magic
    out.write(reinterpret_cast<const char*>(PARQUET_MAGIC), 4);

    struct WrittenCol {
        std::string name;
        std::vector<int64_t> shape;
        DataType dtype;
        uint64_t offset;
        uint64_t bytes;
    };
    std::vector<WrittenCol> written;

    // 2. Write column chunks
    for (const auto& kv : tensors) {
        const std::string& col_name = kv.first;
        const auto& arr = kv.second;

        // Pad to 64-byte alignment
        size_t cur = out.tellp();
        size_t aligned_offset = align64(cur);
        if (aligned_offset > cur) {
            std::vector<char> pad(aligned_offset - cur, 0);
            out.write(pad.data(), pad.size());
        }

        uint64_t data_offset = out.tellp();
        uint64_t nbytes = arr->nbytes();

        if (nbytes > 0 && arr->raw_data() != nullptr) {
            out.write(reinterpret_cast<const char*>(arr->raw_data()), nbytes);
        }

        written.push_back({ col_name, arr->shape(), arr->dtype(), data_offset, nbytes });
    }

    // 3. Write Footer (FileMetaData)
    uint64_t footer_start = out.tellp();

    uint32_t num_cols = static_cast<uint32_t>(written.size());
    out.write(reinterpret_cast<const char*>(&num_cols), sizeof(num_cols));

    for (const auto& col : written) {
        uint32_t name_len = static_cast<uint32_t>(col.name().size());
        out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        out.write(col.name().data(), name_len);

        uint32_t ndim = static_cast<uint32_t>(col.shape.size());
        out.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));

        for (int64_t d : col.shape) {
            uint64_t dim = static_cast<uint64_t>(d);
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        }

        uint32_t dt = static_cast<uint32_t>(col.dtype);
        out.write(reinterpret_cast<const char*>(&dt), sizeof(dt));

        out.write(reinterpret_cast<const char*>(&col.offset), sizeof(col.offset));
        out.write(reinterpret_cast<const char*>(&col.bytes), sizeof(col.bytes));
    }

    uint64_t footer_end = out.tellp();
    uint32_t footer_len = static_cast<uint32_t>(footer_end - footer_start);

    // 4. Write footer length and trailing PAR1 magic
    out.write(reinterpret_cast<const char*>(&footer_len), sizeof(footer_len));
    out.write(reinterpret_cast<const char*>(PARQUET_MAGIC), 4);

    out.flush();
    if (!out.good()) {
        throw std::runtime_error("ParquetTensorConnector: Error while writing to: " + filepath);
    }
}

std::vector<ParquetTensorInfo> ParquetTensorConnector::inspect_parquet_tensors(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("ParquetTensorConnector: File not found: " + filepath);
    }
    size_t file_size = in.tellg();
    if (file_size < 12) {
        throw std::runtime_error("ParquetTensorConnector: File too small to be a valid Parquet tensor file: " + filepath);
    }

    // Verify trailing PAR1 magic
    in.seekg(file_size - 4);
    uint8_t tail_magic[4];
    in.read(reinterpret_cast<char*>(tail_magic), 4);
    if (std::memcmp(tail_magic, PARQUET_MAGIC, 4) != 0) {
        throw std::runtime_error("ParquetTensorConnector: Missing trailing PAR1 magic in: " + filepath);
    }

    // Read footer length
    in.seekg(file_size - 8);
    uint32_t footer_len = 0;
    in.read(reinterpret_cast<char*>(&footer_len), sizeof(footer_len));

    if (file_size < 8 + footer_len) {
        throw std::runtime_error("ParquetTensorConnector: Corrupted footer length in: " + filepath);
    }

    // Read footer
    in.seekg(file_size - 8 - footer_len);
    uint32_t num_cols = 0;
    in.read(reinterpret_cast<char*>(&num_cols), sizeof(num_cols));

    std::vector<ParquetTensorInfo> result;
    result.reserve(num_cols);

    for (uint32_t i = 0; i < num_cols; ++i) {
        ParquetTensorInfo info;
        uint32_t name_len = 0;
        in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        info.name.resize(name_len);
        in.read(&info.name[0], name_len);

        uint32_t ndim = 0;
        in.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
        info.shape.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dim = 0;
            in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
            info.shape[d] = static_cast<int64_t>(dim);
        }

        uint32_t dt = 0;
        in.read(reinterpret_cast<char*>(&dt), sizeof(dt));
        info.dtype = static_cast<DataType>(dt);

        in.read(reinterpret_cast<char*>(&info.offset), sizeof(info.offset));
        in.read(reinterpret_cast<char*>(&info.bytes), sizeof(info.bytes));

        result.push_back(std::move(info));
    }

    return result;
}

std::shared_ptr<NDArray> ParquetTensorConnector::read_parquet_tensor(const std::string& filepath,
                                                                   const std::string& tensor_name) {
    auto infos = inspect_parquet_tensors(filepath);
    const ParquetTensorInfo* target = nullptr;
    for (const auto& info : infos) {
        if (info.name == tensor_name) {
            target = &info;
            break;
        }
    }

    if (!target) {
        throw std::runtime_error("ParquetTensorConnector: Tensor column '" + tensor_name + "' not found in: " + filepath);
    }

    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("ParquetTensorConnector: Failed to open file: " + filepath);
    }

    auto arr = NDArray::create(target->shape, target->dtype);
    if (target->bytes > 0) {
        in.seekg(target->offset);
        in.read(reinterpret_cast<char*>(arr->raw_data()), target->bytes);
    }
    return arr;
}

} // namespace storage
} // namespace openkl

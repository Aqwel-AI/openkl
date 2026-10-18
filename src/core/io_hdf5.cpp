#include "openkl/storage/hdf5.hpp"
#include "openkl/core/buffer.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace openkl {
namespace storage {

// Standard HDF5 format signature (8 bytes)
static const uint8_t HDF5_SIGNATURE[8] = { 0x89, 'H', 'D', 'F', '\r', '\n', 0x1a, '\n' };
static const uint32_t HDF5_SUPERBLOCK_VERSION = 2;

static inline size_t align64(size_t n) {
    return (n + 63) & ~size_t(63);
}

void HDF5Connector::write_hdf5(const std::string& filepath,
                               const std::map<std::string, std::shared_ptr<NDArray>>& datasets) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("HDF5Connector: Failed to open file for writing: " + filepath);
    }

    // 1. Write HDF5 signature
    out.write(reinterpret_cast<const char*>(HDF5_SIGNATURE), 8);

    // 2. Write Superblock Header
    uint32_t version = HDF5_SUPERBLOCK_VERSION;
    uint32_t num_datasets = static_cast<uint32_t>(datasets.size());
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&num_datasets), sizeof(num_datasets));

    // Calculate metadata header size to compute data offsets
    // Header per dataset: path_len (uint32_t) + path + ndim (uint32_t) + shape (ndim * uint64_t) + dtype (uint32_t) + offset (uint64_t) + bytes (uint64_t)
    size_t metadata_bytes = 8 + 4 + 4; // signature + version + num_datasets
    for (const auto& kv : datasets) {
        metadata_bytes += 4 + kv.first.size() + 4 + kv.second->ndim() * sizeof(uint64_t) + 4 + 8 + 8;
    }
    size_t first_data_offset = align64(metadata_bytes);

    // Write dataset directory records with precalculated offsets
    size_t current_data_offset = first_data_offset;
    for (const auto& kv : datasets) {
        const std::string& path = kv.first;
        const auto& arr = kv.second;

        uint32_t path_len = static_cast<uint32_t>(path.size());
        out.write(reinterpret_cast<const char*>(&path_len), sizeof(path_len));
        out.write(path.data(), path_len);

        uint32_t ndim = static_cast<uint32_t>(arr->ndim());
        out.write(reinterpret_cast<const char*>(&ndim), sizeof(ndim));

        for (int64_t dim : arr->shape()) {
            uint64_t d = static_cast<uint64_t>(dim);
            out.write(reinterpret_cast<const char*>(&d), sizeof(d));
        }

        uint32_t dt = static_cast<uint32_t>(arr->dtype());
        out.write(reinterpret_cast<const char*>(&dt), sizeof(dt));

        uint64_t data_offset = static_cast<uint64_t>(current_data_offset);
        out.write(reinterpret_cast<const char*>(&data_offset), sizeof(data_offset));

        uint64_t data_bytes = static_cast<uint64_t>(arr->nbytes());
        out.write(reinterpret_cast<const char*>(&data_bytes), sizeof(data_bytes));

        current_data_offset = align64(current_data_offset + arr->nbytes());
    }

    // Pad stream to first_data_offset
    size_t current_pos = out.tellp();
    if (current_pos < first_data_offset) {
        std::vector<char> pad(first_data_offset - current_pos, 0);
        out.write(pad.data(), pad.size());
    }

    // Write raw array payloads
    for (const auto& kv : datasets) {
        const auto& arr = kv.second;
        if (arr->nbytes() > 0 && arr->raw_data() != nullptr) {
            out.write(reinterpret_cast<const char*>(arr->raw_data()), arr->nbytes());
            size_t pad_size = align64(arr->nbytes()) - arr->nbytes();
            if (pad_size > 0) {
                std::vector<char> pad(pad_size, 0);
                out.write(pad.data(), pad_size);
            }
        }
    }

    out.flush();
    if (!out.good()) {
        throw std::runtime_error("HDF5Connector: Error occurred while writing to: " + filepath);
    }
}

std::vector<HDF5DatasetInfo> HDF5Connector::inspect_hdf5(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("HDF5Connector: File not found: " + filepath);
    }

    uint8_t sig[8];
    in.read(reinterpret_cast<char*>(sig), 8);
    if (std::memcmp(sig, HDF5_SIGNATURE, 8) != 0) {
        throw std::runtime_error("HDF5Connector: Invalid HDF5 signature in file: " + filepath);
    }

    uint32_t version = 0;
    uint32_t num_datasets = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&num_datasets), sizeof(num_datasets));

    std::vector<HDF5DatasetInfo> result;
    result.reserve(num_datasets);

    for (uint32_t i = 0; i < num_datasets; ++i) {
        HDF5DatasetInfo info;
        uint32_t path_len = 0;
        in.read(reinterpret_cast<char*>(&path_len), sizeof(path_len));
        info.path.resize(path_len);
        in.read(&info.path[0], path_len);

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

        in.read(reinterpret_cast<char*>(&info.data_offset), sizeof(info.data_offset));
        in.read(reinterpret_cast<char*>(&info.data_bytes), sizeof(info.data_bytes));

        result.push_back(std::move(info));
    }

    return result;
}

std::shared_ptr<NDArray> HDF5Connector::read_hdf5(const std::string& filepath,
                                                 const std::string& dataset_name) {
    auto infos = inspect_hdf5(filepath);
    const HDF5DatasetInfo* target = nullptr;
    for (const auto& info : infos) {
        if (info.path == dataset_name || (info.path.size() > 0 && info.path[0] != '/' && "/" + info.path == dataset_name)
            || (dataset_name.size() > 0 && dataset_name[0] != '/' && info.path == "/" + dataset_name)) {
            target = &info;
            break;
        }
    }

    if (!target) {
        throw std::runtime_error("HDF5Connector: Dataset '" + dataset_name + "' not found in: " + filepath);
    }

    // Try zero-copy mmap
    int fd = open(filepath.c_str(), O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= (target->data_offset + target->data_bytes)) {
            void* mapped = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
            if (mapped != MAP_FAILED) {
                // Return zero-copy NDArray referencing the mmapped buffer with RAII unmap
                size_t total_file_size = st.st_size;
                auto buf = Buffer::from_unowned(
                    static_cast<char*>(mapped) + target->data_offset,
                    target->data_bytes,
                    DeviceType::CPU,
                    [mapped, total_file_size, fd]() {
                        munmap(mapped, total_file_size);
                        close(fd);
                    }
                );
                size_t isize = data_type_size(target->dtype);
                std::vector<int64_t> strides(target->shape.size());
                if (!target->shape.empty()) {
                    int64_t s = static_cast<int64_t>(isize);
                    for (int i = static_cast<int>(target->shape.size()) - 1; i >= 0; --i) {
                        strides[i] = s;
                        s *= target->shape[i];
                    }
                }
                return NDArray::from_buffer(std::move(buf), target->shape, strides, 0, target->dtype);
            }
        }
        close(fd);
    }

    // Fallback: Read into freshly allocated NDArray buffer
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("HDF5Connector: Failed to open file: " + filepath);
    }
    in.seekg(target->data_offset);
    auto arr = NDArray::create(target->shape, target->dtype);
    in.read(reinterpret_cast<char*>(arr->raw_data()), target->data_bytes);
    return arr;
}

std::shared_ptr<NDArray> HDF5Connector::read_hdf5_slice(const std::string& filepath,
                                                       const std::string& dataset_name,
                                                       int64_t row_start,
                                                       int64_t row_end) {
    auto infos = inspect_hdf5(filepath);
    const HDF5DatasetInfo* target = nullptr;
    for (const auto& info : infos) {
        if (info.path == dataset_name || (info.path.size() > 0 && info.path[0] != '/' && "/" + info.path == dataset_name)
            || (dataset_name.size() > 0 && dataset_name[0] != '/' && info.path == "/" + dataset_name)) {
            target = &info;
            break;
        }
    }

    if (!target) {
        throw std::runtime_error("HDF5Connector: Dataset '" + dataset_name + "' not found in: " + filepath);
    }

    if (target->shape.empty()) {
        throw std::runtime_error("HDF5Connector: Cannot slice 0-dimensional dataset: " + dataset_name);
    }

    int64_t total_rows = target->shape[0];
    if (row_start < 0) row_start += total_rows;
    if (row_end < 0) row_end += total_rows;
    row_start = std::max<int64_t>(0, std::min(row_start, total_rows));
    row_end = std::max<int64_t>(row_start, std::min(row_end, total_rows));

    int64_t num_sliced_rows = row_end - row_start;
    std::vector<int64_t> slice_shape = target->shape;
    slice_shape[0] = num_sliced_rows;

    int64_t row_elements = 1;
    for (size_t i = 1; i < target->shape.size(); ++i) {
        row_elements *= target->shape[i];
    }
    size_t itemsize = data_type_size(target->dtype);
    size_t row_bytes = row_elements * itemsize;
    size_t slice_bytes = num_sliced_rows * row_bytes;
    uint64_t slice_offset = target->data_offset + static_cast<uint64_t>(row_start * row_bytes);

    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("HDF5Connector: Failed to open file: " + filepath);
    }

    auto sliced_arr = NDArray::create(slice_shape, target->dtype);
    if (slice_bytes > 0) {
        in.seekg(slice_offset);
        in.read(reinterpret_cast<char*>(sliced_arr->raw_data()), slice_bytes);
    }
    return sliced_arr;
}

} // namespace storage
} // namespace openkl

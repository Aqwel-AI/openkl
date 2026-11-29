#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <memory>
#include <vector>
#include <cstdint>

namespace openkl {
namespace storage {

enum class MMapMode {
    ReadOnly,       // "r"  - O_RDONLY, PROT_READ, MAP_SHARED
    ReadWrite,      // "r+" - O_RDWR, PROT_READ | PROT_WRITE, MAP_SHARED
    CreateOrTrunc,  // "w+" - O_RDWR | O_CREAT | O_TRUNC, PROT_READ | PROT_WRITE, MAP_SHARED
    CopyOnWrite     // "c"  - O_RDONLY, PROT_READ | PROT_WRITE, MAP_PRIVATE
};

class MMapArray : public std::enable_shared_from_this<MMapArray> {
public:
    MMapArray(const std::string& filepath,
              const std::vector<int64_t>& shape,
              DataType dtype,
              MMapMode mode,
              int fd,
              void* mapped_ptr,
              size_t file_size);

    ~MMapArray();

    // Factory methods
    static std::shared_ptr<MMapArray> create(const std::string& filepath,
                                            const std::vector<int64_t>& shape,
                                            DataType dtype,
                                            const std::string& mode = "w+");

    static std::shared_ptr<MMapArray> open(const std::string& filepath,
                                          const std::vector<int64_t>& shape,
                                          DataType dtype,
                                          const std::string& mode = "r");

    // Zero-copy NDArray wrapper view referencing the mmapped buffer
    std::shared_ptr<NDArray> as_ndarray();

    // Out-of-core memory management
    void sync(bool async = false);
    void prefetch(size_t offset_bytes = 0, size_t length_bytes = 0);
    void dontneed(size_t offset_bytes = 0, size_t length_bytes = 0);
    void close();

    // Properties
    const std::string& filepath() const noexcept { return filepath_; }
    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    DataType dtype() const noexcept { return dtype_; }
    MMapMode mode() const noexcept { return mode_; }
    size_t size_bytes() const noexcept { return file_size_; }
    void* raw_data() noexcept { return mapped_ptr_; }
    const void* raw_data() const noexcept { return mapped_ptr_; }
    bool is_open() const noexcept { return mapped_ptr_ != nullptr; }

private:
    std::string filepath_;
    std::vector<int64_t> shape_;
    DataType dtype_;
    MMapMode mode_;
    int fd_ = -1;
    void* mapped_ptr_ = nullptr;
    size_t file_size_ = 0;
};

} // namespace storage
} // namespace openkl

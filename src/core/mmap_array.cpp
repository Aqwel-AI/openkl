#include "openkl/storage/mmap_array.hpp"
#include "openkl/core/buffer.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace storage {

static MMapMode parse_mode(const std::string& mode) {
    if (mode == "r") return MMapMode::ReadOnly;
    if (mode == "r+") return MMapMode::ReadWrite;
    if (mode == "w+") return MMapMode::CreateOrTrunc;
    if (mode == "c") return MMapMode::CopyOnWrite;
    throw std::invalid_argument("MMapArray: Unsupported mode string: " + mode);
}

MMapArray::MMapArray(const std::string& filepath,
                     const std::vector<int64_t>& shape,
                     DataType dtype,
                     MMapMode mode,
                     int fd,
                     void* mapped_ptr,
                     size_t file_size)
    : filepath_(filepath),
      shape_(shape),
      dtype_(dtype),
      mode_(mode),
      fd_(fd),
      mapped_ptr_(mapped_ptr),
      file_size_(file_size) {}

MMapArray::~MMapArray() {
    close();
}

void MMapArray::close() {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        if (mode_ == MMapMode::ReadWrite || mode_ == MMapMode::CreateOrTrunc) {
            msync(mapped_ptr_, file_size_, MS_SYNC);
        }
        munmap(mapped_ptr_, file_size_);
        mapped_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

std::shared_ptr<MMapArray> MMapArray::create(const std::string& filepath,
                                            const std::vector<int64_t>& shape,
                                            DataType dtype,
                                            const std::string& mode_str) {
    MMapMode mode = parse_mode(mode_str);
    int64_t num_elements = 1;
    for (int64_t dim : shape) {
        num_elements *= dim;
    }
    size_t total_bytes = static_cast<size_t>(num_elements) * data_type_size(dtype);

    int oflags = O_RDWR | O_CREAT;
    if (mode == MMapMode::CreateOrTrunc) {
        oflags |= O_TRUNC;
    }

    int fd = ::open(filepath.c_str(), oflags, 0666);
    if (fd < 0) {
        throw std::runtime_error("MMapArray: Failed to open file for creation: " + filepath);
    }

    if (ftruncate(fd, total_bytes) != 0) {
        ::close(fd);
        throw std::runtime_error("MMapArray: Failed to set file size via ftruncate for: " + filepath);
    }

    int prot = PROT_READ | PROT_WRITE;
    int mflags = (mode == MMapMode::CopyOnWrite) ? MAP_PRIVATE : MAP_SHARED;

    void* ptr = mmap(nullptr, total_bytes, prot, mflags, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("MMapArray: mmap() failed on file: " + filepath);
    }

    return std::make_shared<MMapArray>(filepath, shape, dtype, mode, fd, ptr, total_bytes);
}

std::shared_ptr<MMapArray> MMapArray::open(const std::string& filepath,
                                          const std::vector<int64_t>& shape,
                                          DataType dtype,
                                          const std::string& mode_str) {
    MMapMode mode = parse_mode(mode_str);
    int oflags = (mode == MMapMode::ReadOnly || mode == MMapMode::CopyOnWrite) ? O_RDONLY : O_RDWR;

    int fd = ::open(filepath.c_str(), oflags);
    if (fd < 0) {
        throw std::runtime_error("MMapArray: Failed to open existing file: " + filepath);
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("MMapArray: fstat() failed on: " + filepath);
    }
    size_t file_size = static_cast<size_t>(st.st_size);

    int prot = PROT_READ;
    if (mode == MMapMode::ReadWrite || mode == MMapMode::CopyOnWrite) {
        prot |= PROT_WRITE;
    }

    int mflags = (mode == MMapMode::CopyOnWrite) ? MAP_PRIVATE : MAP_SHARED;
    void* ptr = mmap(nullptr, file_size, prot, mflags, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("MMapArray: mmap() failed on: " + filepath);
    }

    return std::make_shared<MMapArray>(filepath, shape, dtype, mode, fd, ptr, file_size);
}

std::shared_ptr<NDArray> MMapArray::as_ndarray() {
    if (!mapped_ptr_) {
        throw std::runtime_error("MMapArray: Cannot convert closed mmap array to NDArray");
    }

    auto self = shared_from_this();
    auto buffer = Buffer::from_unowned(
        mapped_ptr_,
        file_size_,
        DeviceType::CPU,
        [self]() {
            // Retains self reference until buffer is destroyed
        }
    );

    size_t isize = data_type_size(dtype_);
    std::vector<int64_t> strides(shape_.size());
    if (!shape_.empty()) {
        int64_t s = static_cast<int64_t>(isize);
        for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
            strides[i] = s;
            s *= shape_[i];
        }
    }
    return NDArray::from_buffer(std::move(buffer), shape_, strides, 0, dtype_);
}

void MMapArray::sync(bool async) {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        msync(mapped_ptr_, file_size_, async ? MS_ASYNC : MS_SYNC);
    }
}

void MMapArray::prefetch(size_t offset_bytes, size_t length_bytes) {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        size_t len = (length_bytes == 0) ? (file_size_ - offset_bytes) : length_bytes;
        madvise(static_cast<char*>(mapped_ptr_) + offset_bytes, len, MADV_WILLNEED);
    }
}

void MMapArray::dontneed(size_t offset_bytes, size_t length_bytes) {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        size_t len = (length_bytes == 0) ? (file_size_ - offset_bytes) : length_bytes;
        madvise(static_cast<char*>(mapped_ptr_) + offset_bytes, len, MADV_DONTNEED);
    }
}

} // namespace storage
} // namespace openkl

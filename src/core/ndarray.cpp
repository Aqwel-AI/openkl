#include "openkl/ndarray.hpp"
#include "openkl/device/dispatcher.hpp"
#include "openkl/device/profiler.hpp"
#include "openkl/device/coexec.hpp"
#include "openkl/device/context.hpp"
#include "openkl/engine/heterogeneous_splitter.hpp"
#include <algorithm>
#include <numeric>
#include <cstring>
#include <cmath>
#include <thread>
#include <iostream>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../hip/hip_engine.h"
#endif

namespace openkl {

static std::vector<int64_t> compute_c_strides(const std::vector<int64_t>& shape, size_t itemsize) {
    if (shape.empty()) return {};
    std::vector<int64_t> strides(shape.size());
    int64_t stride = static_cast<int64_t>(itemsize);
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        strides[i] = stride;
        stride *= (shape[i] == 0 ? 1 : shape[i]);
    }
    return strides;
}

static std::vector<int64_t> compute_f_strides(const std::vector<int64_t>& shape, size_t itemsize) {
    if (shape.empty()) return {};
    std::vector<int64_t> strides(shape.size());
    int64_t stride = static_cast<int64_t>(itemsize);
    for (size_t i = 0; i < shape.size(); ++i) {
        strides[i] = stride;
        stride *= (shape[i] == 0 ? 1 : shape[i]);
    }
    return strides;
}

NDArray::NDArray(const std::vector<int64_t>& shape,
                 const std::vector<int64_t>& strides,
                 DataType dtype,
                 std::shared_ptr<Buffer> buffer,
                 size_t offset_bytes,
                 std::shared_ptr<NDArray> base)
    : NDArray(std::vector<int64_t>(shape), std::vector<int64_t>(strides), dtype,
              std::move(buffer), offset_bytes, std::move(base)) {}

NDArray::NDArray(std::vector<int64_t>&& shape,
                 std::vector<int64_t>&& strides,
                 DataType dtype,
                 std::shared_ptr<Buffer> buffer,
                 size_t offset_bytes,
                 std::shared_ptr<NDArray> base)
    : shape_(std::move(shape)),
      strides_(std::move(strides)),
      dtype_(dtype),
      buffer_(std::move(buffer)),
      offset_bytes_(offset_bytes),
      base_(std::move(base)) {
    if (shape_.empty()) {
        total_elements_ = 1; // 0-D scalar
    } else {
        total_elements_ = 1;
        for (auto dim : shape_) {
            if (dim < 0) throw std::invalid_argument("Negative dimension in NDArray shape");
            total_elements_ *= static_cast<size_t>(dim);
        }
    }
}

std::shared_ptr<NDArray> NDArray::create(const std::vector<int64_t>& shape,
                                         DataType dtype,
                                         DeviceType device,
                                         bool fortran_order) {
    size_t total = 1;
    if (!shape.empty()) {
        for (auto dim : shape) {
            if (dim < 0) throw std::invalid_argument("Negative dimension in NDArray shape");
            total *= static_cast<size_t>(dim);
        }
    }
    size_t itemsize = data_type_size(dtype);
    size_t total_bytes = total * itemsize;

    if (device == DeviceType::Auto) {
        device = DeviceDispatcher::instance().resolve_creation_device(total, dtype);
    }

    auto buf = Buffer::create(total_bytes, device);
    auto strides = fortran_order ? compute_f_strides(shape, itemsize)
                                 : compute_c_strides(shape, itemsize);

    return std::make_shared<NDArray>(shape, strides, dtype, std::move(buf), 0, nullptr);
}

std::shared_ptr<NDArray> NDArray::zeros(const std::vector<int64_t>& shape,
                                        DataType dtype,
                                        DeviceType device,
                                        bool fortran_order) {
    auto arr = create(shape, dtype, device, fortran_order);
    if (arr->raw_data() && arr->nbytes() > 0) {
        std::memset(arr->raw_data(), 0, arr->nbytes());
    }
    return arr;
}

std::shared_ptr<NDArray> NDArray::ones(const std::vector<int64_t>& shape,
                                       DataType dtype,
                                       DeviceType device,
                                       bool fortran_order) {
    auto arr = create(shape, dtype, device, fortran_order);
    size_t n = arr->size();
    void* ptr = arr->raw_data();
    if (!ptr || n == 0) return arr;

    switch (dtype) {
        case DataType::Float64: {
            double* p = static_cast<double*>(ptr);
            std::fill_n(p, n, 1.0);
            break;
        }
        case DataType::Float32: {
            float* p = static_cast<float*>(ptr);
            std::fill_n(p, n, 1.0f);
            break;
        }
        case DataType::Float16: {
#if OPENKL_HAS_NATIVE_FP16
            fp16_t* p = static_cast<fp16_t*>(ptr);
            std::fill_n(p, n, static_cast<fp16_t>(1.0f));
#else
            uint16_t* p = static_cast<uint16_t*>(ptr);
            std::fill_n(p, n, uint16_t(0x3C00));
#endif
            break;
        }
        case DataType::BFloat16: {
            bf16_t* p = static_cast<bf16_t*>(ptr);
            std::fill_n(p, n, bf16_t(1.0f));
            break;
        }
        case DataType::FP8_E4M3: {
            fp8_e4m3_t* p = static_cast<fp8_e4m3_t*>(ptr);
            std::fill_n(p, n, fp8_e4m3_t(1.0f));
            break;
        }
        case DataType::FP8_E5M2: {
            fp8_e5m2_t* p = static_cast<fp8_e5m2_t*>(ptr);
            std::fill_n(p, n, fp8_e5m2_t(1.0f));
            break;
        }
        case DataType::Int64: {
            int64_t* p = static_cast<int64_t*>(ptr);
            std::fill_n(p, n, int64_t(1));
            break;
        }
        case DataType::Int32: {
            int32_t* p = static_cast<int32_t*>(ptr);
            std::fill_n(p, n, int32_t(1));
            break;
        }
        case DataType::Int16: {
            int16_t* p = static_cast<int16_t*>(ptr);
            std::fill_n(p, n, int16_t(1));
            break;
        }
        case DataType::Int8: {
            int8_t* p = static_cast<int8_t*>(ptr);
            std::fill_n(p, n, int8_t(1));
            break;
        }
        case DataType::UInt64: {
            uint64_t* p = static_cast<uint64_t*>(ptr);
            std::fill_n(p, n, uint64_t(1));
            break;
        }
        case DataType::UInt32: {
            uint32_t* p = static_cast<uint32_t*>(ptr);
            std::fill_n(p, n, uint32_t(1));
            break;
        }
        case DataType::UInt16: {
            uint16_t* p = static_cast<uint16_t*>(ptr);
            std::fill_n(p, n, uint16_t(1));
            break;
        }
        case DataType::UInt8:
        case DataType::Bool: {
            uint8_t* p = static_cast<uint8_t*>(ptr);
            std::fill_n(p, n, uint8_t(1));
            break;
        }
        default:
            std::memset(ptr, 0, arr->nbytes());
            break;
    }
    return arr;
}

std::shared_ptr<NDArray> NDArray::from_raw_data(const void* src,
                                                const std::vector<int64_t>& shape,
                                                DataType dtype,
                                                DeviceType device,
                                                bool copy) {
    size_t total = 1;
    for (auto dim : shape) {
        if (dim < 0) throw std::invalid_argument("Negative dimension");
        total *= static_cast<size_t>(dim);
    }
    size_t itemsize = data_type_size(dtype);
    size_t total_bytes = total * itemsize;

    std::shared_ptr<Buffer> buf;
    if (copy) {
        buf = Buffer::from_data(src, total_bytes, device);
    } else {
        buf = Buffer::from_unowned(const_cast<void*>(src), total_bytes, device, nullptr);
    }
    auto strides = compute_c_strides(shape, itemsize);
    return std::make_shared<NDArray>(shape, strides, dtype, std::move(buf), 0, nullptr);
}

std::shared_ptr<NDArray> NDArray::from_buffer(std::shared_ptr<Buffer> buffer,
                                              const std::vector<int64_t>& shape,
                                              const std::vector<int64_t>& strides,
                                              size_t offset_bytes,
                                              DataType dtype,
                                              std::shared_ptr<NDArray> base) {
    return std::make_shared<NDArray>(shape, strides, dtype, std::move(buffer), offset_bytes, std::move(base));
}

bool NDArray::is_c_contiguous() const noexcept {
    if (shape_.empty() || total_elements_ <= 1) return true;
    int64_t expected_stride = static_cast<int64_t>(itemsize());
    for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
        if (shape_[i] == 1) continue;
        if (strides_[i] != expected_stride) return false;
        expected_stride *= shape_[i];
    }
    return true;
}

bool NDArray::is_f_contiguous() const noexcept {
    if (shape_.empty() || total_elements_ <= 1) return true;
    int64_t expected_stride = static_cast<int64_t>(itemsize());
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (shape_[i] == 1) continue;
        if (strides_[i] != expected_stride) return false;
        expected_stride *= shape_[i];
    }
    return true;
}

bool NDArray::is_aligned(size_t alignment) const {
    if (!raw_data()) return true;
    return (reinterpret_cast<uintptr_t>(raw_data()) % alignment) == 0;
}

std::shared_ptr<NDArray> NDArray::reshape(const std::vector<int64_t>& new_shape) const {
    size_t new_total = 1;
    int auto_idx = -1;
    for (size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            if (auto_idx != -1) throw std::invalid_argument("Can only specify one unknown dimension (-1)");
            auto_idx = static_cast<int>(i);
        } else if (new_shape[i] < 0) {
            throw std::invalid_argument("Negative dimension");
        } else {
            new_total *= static_cast<size_t>(new_shape[i]);
        }
    }

    std::vector<int64_t> resolved_shape = new_shape;
    if (auto_idx != -1) {
        if (new_total == 0 || (total_elements_ % new_total) != 0) {
            throw std::invalid_argument("Cannot infer dimension for reshape");
        }
        resolved_shape[auto_idx] = static_cast<int64_t>(total_elements_ / new_total);
    } else {
        if (new_total != total_elements_) {
            throw std::invalid_argument("Cannot reshape array: total element count mismatch");
        }
    }

    // If C-contiguous, reshape is zero-copy!
    if (is_c_contiguous()) {
        auto new_strides = compute_c_strides(resolved_shape, itemsize());
        auto self_base = base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this());
        return std::make_shared<NDArray>(resolved_shape, new_strides, dtype_, buffer_, offset_bytes_, self_base);
    }

    // Otherwise, copy to contiguous buffer first
    auto contig = ascontiguousarray();
    auto new_strides = compute_c_strides(resolved_shape, itemsize());
    return std::make_shared<NDArray>(resolved_shape, new_strides, dtype_, contig->buffer(), 0, contig);
}

std::shared_ptr<NDArray> NDArray::transpose(const std::vector<int64_t>& axes) const {
    size_t n = ndim();
    std::vector<int64_t> perm;
    if (axes.empty()) {
        // Reverse all axes
        perm.resize(n);
        for (size_t i = 0; i < n; ++i) {
            perm[i] = static_cast<int64_t>(n - 1 - i);
        }
    } else {
        if (axes.size() != n) throw std::invalid_argument("Axes size mismatch for transpose");
        perm = axes;
    }

    std::vector<int64_t> new_shape(n);
    std::vector<int64_t> new_strides(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t ax = perm[i];
        if (ax < 0) ax += n;
        if (ax < 0 || static_cast<size_t>(ax) >= n) {
            throw std::invalid_argument("Invalid axis in transpose");
        }
        new_shape[i] = shape_[ax];
        new_strides[i] = strides_[ax];
    }

    auto self_base = base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this());
    return std::make_shared<NDArray>(new_shape, new_strides, dtype_, buffer_, offset_bytes_, self_base);
}

std::shared_ptr<NDArray> NDArray::ascontiguousarray() const {
    if (is_c_contiguous()) {
        return std::const_pointer_cast<NDArray>(shared_from_this());
    }

    auto out = create(shape_, dtype_, device(), false);
    size_t isize = itemsize();
    char* dst = static_cast<char*>(out->raw_data());
    const char* src_base = static_cast<const char*>(raw_data());

    // Multi-dimensional traversal
    size_t n = ndim();
    std::vector<int64_t> indices(n, 0);

    for (size_t idx = 0; idx < total_elements_; ++idx) {
        int64_t src_offset = 0;
        for (size_t dim = 0; dim < n; ++dim) {
            src_offset += indices[dim] * strides_[dim];
        }
        std::memcpy(dst + idx * isize, src_base + src_offset, isize);

        // Advance indices
        for (int dim = static_cast<int>(n) - 1; dim >= 0; --dim) {
            indices[dim]++;
            if (indices[dim] < shape_[dim]) {
                break;
            }
            indices[dim] = 0;
        }
    }
    return out;
}

// Phase 102: Strided Slicing (Sub-microsecond, Zero-Copy View)
std::shared_ptr<NDArray> NDArray::slice(const std::vector<Slice>& slices) const {
    size_t n = ndim();
    std::vector<int64_t> new_shape;
    std::vector<int64_t> new_strides;
    new_shape.reserve(n);
    new_strides.reserve(n);

    int64_t offset_delta = 0;

    for (size_t i = 0; i < n; ++i) {
        int64_t dim_size = shape_[i];
        int64_t dim_stride = strides_[i];

        Slice s;
        if (i < slices.size()) {
            s = slices[i];
        } else {
            // Full slice
            s.start = 0;
            s.stop = dim_size;
            s.step = 1;
            s.is_index = false;
        }

        if (s.is_index) {
            // Scalar index: drops this dimension
            int64_t idx = s.start;
            if (idx < 0) idx += dim_size;
            if (idx < 0 || idx >= dim_size) {
                throw std::out_of_range("Index out of bounds in NDArray slice");
            }
            offset_delta += idx * dim_stride;
        } else {
            // Range slice: retains this dimension
            int64_t step = (s.step == 0) ? 1 : s.step;
            int64_t start = s.start;
            int64_t stop = s.stop;

            if (step > 0) {
                if (start < 0) start += dim_size;
                if (start < 0) start = 0;
                if (start > dim_size) start = dim_size;

                if (stop < 0) stop += dim_size;
                if (stop < 0) stop = 0;
                if (stop > dim_size) stop = dim_size;

                int64_t len = 0;
                if (start < stop) {
                    len = (stop - start + step - 1) / step;
                }
                new_shape.push_back(len);
                new_strides.push_back(step * dim_stride);
                offset_delta += start * dim_stride;
            } else {
                // Negative step (reversing)
                if (start < 0) start += dim_size;
                if (start < 0) start = -1;
                if (start >= dim_size) start = dim_size - 1;

                if (stop < -1) stop += dim_size;
                if (stop < -1) stop = -1;
                if (stop >= dim_size) stop = dim_size - 1;

                int64_t len = 0;
                if (start > stop) {
                    len = (start - stop - step - 1) / (-step);
                }
                new_shape.push_back(len);
                new_strides.push_back(step * dim_stride);
                offset_delta += start * dim_stride;
            }
        }
    }

    size_t new_offset = static_cast<size_t>(static_cast<int64_t>(offset_bytes_) + offset_delta);
    auto self_base = base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this());

    return std::make_shared<NDArray>(std::move(new_shape), std::move(new_strides),
                                     dtype_, buffer_, new_offset, std::move(self_base));
}

std::string NDArray::format_descriptor() const {
    switch (dtype_) {
        case DataType::Float64:  return "d";
        case DataType::Float32:  return "f";
        case DataType::Float16:  return "e";
        case DataType::BFloat16: return "H";
        case DataType::FP8_E4M3: return "B";
        case DataType::FP8_E5M2: return "B";
        case DataType::Int64:    return "q";
        case DataType::Int32:    return "i";
        case DataType::Int16:    return "h";
        case DataType::Int8:     return "b";
        case DataType::UInt64:   return "Q";
        case DataType::UInt32:   return "I";
        case DataType::UInt16:   return "H";
        case DataType::UInt8:    return "B";
        case DataType::Int4:     return "B";
        case DataType::Bool:     return "?";
        default:                 return "B";
    }
}

std::string NDArray::typestr() const {
    std::string endian = "<"; // Little-endian
    switch (dtype_) {
        case DataType::Float64:  return endian + "f8";
        case DataType::Float32:  return endian + "f4";
        case DataType::Float16:  return endian + "f2";
        case DataType::BFloat16: return endian + "b2";
        case DataType::FP8_E4M3: return "|u1";
        case DataType::FP8_E5M2: return "|u1";
        case DataType::Int64:    return endian + "i8";
        case DataType::Int32:    return endian + "i4";
        case DataType::Int16:    return endian + "i2";
        case DataType::Int8:     return "|i1";
        case DataType::UInt64:   return endian + "u8";
        case DataType::UInt32:   return endian + "u4";
        case DataType::UInt16:   return endian + "u2";
        case DataType::UInt8:    return "|u1";
        case DataType::Int4:     return "|u1";
        case DataType::Bool:     return "|b1";
        default:                 return "|u1";
    }
}

std::string NDArray::to_string(size_t max_elements) const {
    (void)max_elements;
    std::ostringstream ss;
    ss << "openkl.ndarray(shape=[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        ss << shape_[i] << (i + 1 < shape_.size() ? ", " : "");
    }
    ss << "], dtype=" << data_type_name(dtype_) << ", device=" << device_type_name(device());
    if (base_) ss << ", view=True";
    ss << ")";
    return ss.str();
}

// Phase 104 & 105: Unified Memory Architecture (UMA) Apple Metal Pinning & CUDA UVA
std::shared_ptr<NDArray> NDArray::to_device(DeviceType dev) const {
    if (dev == device()) {
        return std::const_pointer_cast<NDArray>(shared_from_this());
    }

#ifdef OPENKL_ENABLE_METAL
    // On Apple Silicon, Metal and CPU share the exact physical DRAM (Unified Memory)
    // Direct zero-copy view sharing with < 50 ns transition latency
    if (metal::is_available()) {
        auto self_base = base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this());
        auto new_buf = Buffer::from_unowned(buffer_->data(), buffer_->size(), dev, [buf = buffer_]() {});
        return std::make_shared<NDArray>(shape_, strides_, dtype_, new_buf, offset_bytes_, self_base);
    }
#endif

    auto new_buf = Buffer::create(buffer_->size(), dev);
    if (new_buf->data() && buffer_->data()) {
        std::memcpy(new_buf->data(), buffer_->data(), buffer_->size());
    }
    auto self_base = base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this());
    return std::make_shared<NDArray>(shape_, strides_, dtype_, new_buf, offset_bytes_, self_base);
}

// Phase 106: Type Promotion & Automatic Casting Rules
DataType NDArray::promote_types(DataType t1, DataType t2) {
    if (t1 == t2) return t1;

    // Bool promotions
    if (t1 == DataType::Bool) return t2;
    if (t2 == DataType::Bool) return t1;

    // Float64 dominates all
    if (t1 == DataType::Float64 || t2 == DataType::Float64) return DataType::Float64;

    // Float32 promotions
    if (t1 == DataType::Float32 || t2 == DataType::Float32) {
        DataType other = (t1 == DataType::Float32) ? t2 : t1;
        if (other == DataType::Float16 || other == DataType::BFloat16 ||
            other == DataType::FP8_E4M3 || other == DataType::FP8_E5M2) return DataType::Float32;
        // Float32 + any int promotes to Float64 in NumPy standard rules
        return DataType::Float64;
    }

    // BFloat16 promotions
    if (t1 == DataType::BFloat16 && t2 == DataType::BFloat16) {
        return DataType::BFloat16;
    }
    if (t1 == DataType::BFloat16 || t2 == DataType::BFloat16) {
        DataType other = (t1 == DataType::BFloat16) ? t2 : t1;
        if (other == DataType::Float64) return DataType::Float64;
        return DataType::Float32;
    }

    if (t1 == DataType::Float16 && t2 == DataType::Float16) {
        return DataType::Float16;
    }
    if (t1 == DataType::Float16 || t2 == DataType::Float16) {
        return DataType::Float32;
    }

    if ((t1 == DataType::FP8_E4M3 || t1 == DataType::FP8_E5M2) &&
        (t2 == DataType::FP8_E4M3 || t2 == DataType::FP8_E5M2)) {
        if (t1 == t2) return t1;
        return DataType::Float16;
    }
    if (t1 == DataType::FP8_E4M3 || t2 == DataType::FP8_E4M3 ||
        t1 == DataType::FP8_E5M2 || t2 == DataType::FP8_E5M2) {
        DataType other = (t1 == DataType::FP8_E4M3 || t1 == DataType::FP8_E5M2) ? t2 : t1;
        if (other == DataType::Float64) return DataType::Float64;
        if (other == DataType::Float32) return DataType::Float32;
        return DataType::Float16;
    }

    // Integer category resolution
    auto is_signed = [](DataType dt) {
        return dt == DataType::Int8 || dt == DataType::Int16 || dt == DataType::Int32 || dt == DataType::Int64;
    };
    auto is_unsigned = [](DataType dt) {
        return dt == DataType::UInt8 || dt == DataType::UInt16 || dt == DataType::UInt32 || dt == DataType::UInt64;
    };
    auto int_bytes = [](DataType dt) {
        return data_type_size(dt);
    };

    if (is_signed(t1) && is_signed(t2)) {
        return (int_bytes(t1) >= int_bytes(t2)) ? t1 : t2;
    }

    if (is_unsigned(t1) && is_unsigned(t2)) {
        return (int_bytes(t1) >= int_bytes(t2)) ? t1 : t2;
    }

    // Mixed Signed and Unsigned integers
    DataType s_type = is_signed(t1) ? t1 : t2;
    DataType u_type = is_unsigned(t1) ? t1 : t2;

    size_t s_b = int_bytes(s_type);
    size_t u_b = int_bytes(u_type);

    if (s_b > u_b) return s_type;
    if (u_b == 1 && s_b == 1) return DataType::Int16;
    if (u_b == 2 && s_b <= 2) return DataType::Int32;
    if (u_b == 4 && s_b <= 4) return DataType::Int64;
    // 64-bit unsigned + signed promotes to Float64
    return DataType::Float64;
}

bool NDArray::can_cast(DataType from, DataType to, const std::string& casting) {
    if (casting == "unsafe") return true;
    if (from == to) return true;

    if (casting == "same_kind") {
        auto is_float = [](DataType dt) {
            return dt == DataType::Float16 || dt == DataType::BFloat16 ||
                   dt == DataType::FP8_E4M3 || dt == DataType::FP8_E5M2 ||
                   dt == DataType::Float32 || dt == DataType::Float64;
        };
        auto is_integral = [](DataType dt) {
            return dt == DataType::Int8 || dt == DataType::Int16 || dt == DataType::Int32 || dt == DataType::Int64 ||
                   dt == DataType::UInt8 || dt == DataType::UInt16 || dt == DataType::UInt32 || dt == DataType::UInt64 ||
                   dt == DataType::Int4;
        };
        if (is_float(from) && is_float(to)) return true;
        if (is_integral(from) && is_integral(to)) return true;
        if (from == DataType::Bool && (is_integral(to) || is_float(to))) return true;
        return false;
    }

    if (casting == "safe") {
        return promote_types(from, to) == to;
    }

    if (casting == "no" || casting == "equiv") {
        return from == to;
    }

    return false;
}

template<typename FromT, typename ToT>
static void cast_buffer_elements(const void* src, void* dst, size_t count) {
    const FromT* s = static_cast<const FromT*>(src);
    ToT* d = static_cast<ToT*>(dst);
    for (size_t i = 0; i < count; ++i) {
        if constexpr (std::is_same_v<FromT, ToT>) {
            d[i] = s[i];
        } else if constexpr (std::is_same_v<ToT, bf16_t> || std::is_same_v<ToT, fp8_e4m3_t> || std::is_same_v<ToT, fp8_e5m2_t>) {
            d[i] = ToT(static_cast<float>(s[i]));
        } else if constexpr (std::is_same_v<FromT, bf16_t> || std::is_same_v<FromT, fp8_e4m3_t> || std::is_same_v<FromT, fp8_e5m2_t>) {
            d[i] = static_cast<ToT>(static_cast<float>(s[i]));
        } else {
            d[i] = static_cast<ToT>(s[i]);
        }
    }
}

template<typename FromT>
static void dispatch_to_type(const void* src, void* dst, DataType to, size_t count) {
    switch (to) {
#if OPENKL_HAS_NATIVE_FP16
        case DataType::Float16:  cast_buffer_elements<FromT, fp16_t>(src, dst, count); break;
#endif
        case DataType::BFloat16: cast_buffer_elements<FromT, bf16_t>(src, dst, count); break;
        case DataType::FP8_E4M3: cast_buffer_elements<FromT, fp8_e4m3_t>(src, dst, count); break;
        case DataType::FP8_E5M2: cast_buffer_elements<FromT, fp8_e5m2_t>(src, dst, count); break;
        case DataType::Float64:  cast_buffer_elements<FromT, double>(src, dst, count); break;
        case DataType::Float32:  cast_buffer_elements<FromT, float>(src, dst, count); break;
        case DataType::Int64:    cast_buffer_elements<FromT, int64_t>(src, dst, count); break;
        case DataType::Int32:    cast_buffer_elements<FromT, int32_t>(src, dst, count); break;
        case DataType::Int16:    cast_buffer_elements<FromT, int16_t>(src, dst, count); break;
        case DataType::Int8:     cast_buffer_elements<FromT, int8_t>(src, dst, count); break;
        case DataType::UInt64:   cast_buffer_elements<FromT, uint64_t>(src, dst, count); break;
        case DataType::UInt32:   cast_buffer_elements<FromT, uint32_t>(src, dst, count); break;
        case DataType::UInt16:   cast_buffer_elements<FromT, uint16_t>(src, dst, count); break;
        case DataType::UInt8:    cast_buffer_elements<FromT, uint8_t>(src, dst, count); break;
        case DataType::Int4:     cast_buffer_elements<FromT, uint8_t>(src, dst, count); break;
        case DataType::Bool:     cast_buffer_elements<FromT, uint8_t>(src, dst, count); break;
        default:                 cast_buffer_elements<FromT, double>(src, dst, count); break;
    }
}

std::shared_ptr<NDArray> NDArray::astype(DataType new_dtype, bool copy, const std::string& casting) const {
    if (!can_cast(dtype_, new_dtype, casting)) {
        throw std::invalid_argument("Cannot cast array from " + data_type_name(dtype_) +
                                    " to " + data_type_name(new_dtype) + " according to the rule '" + casting + "'");
    }

    if (new_dtype == dtype_ && !copy && is_c_contiguous()) {
        return std::const_pointer_cast<NDArray>(shared_from_this());
    }

    auto out = create(shape_, new_dtype, device(), false);
    if (total_elements_ == 0 || !raw_data() || !out->raw_data()) {
        return out;
    }

    // If source is contiguous, fast sequential cast
    if (is_c_contiguous()) {
        const void* s_ptr = raw_data();
        void* d_ptr = out->raw_data();
        size_t n = total_elements_;

        switch (dtype_) {
#if OPENKL_HAS_NATIVE_FP16
            case DataType::Float16:  dispatch_to_type<fp16_t>(s_ptr, d_ptr, new_dtype, n); break;
#endif
            case DataType::BFloat16: dispatch_to_type<bf16_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::FP8_E4M3: dispatch_to_type<fp8_e4m3_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::FP8_E5M2: dispatch_to_type<fp8_e5m2_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::Float64:  dispatch_to_type<double>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::Float32:  dispatch_to_type<float>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::Int64:    dispatch_to_type<int64_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::Int32:    dispatch_to_type<int32_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::Int16:    dispatch_to_type<int16_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::Int8:     dispatch_to_type<int8_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::UInt64:   dispatch_to_type<uint64_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::UInt32:   dispatch_to_type<uint32_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::UInt16:   dispatch_to_type<uint16_t>(s_ptr, d_ptr, new_dtype, n); break;
            case DataType::UInt8:
            case DataType::Int4:
            case DataType::Bool:     dispatch_to_type<uint8_t>(s_ptr, d_ptr, new_dtype, n); break;
            default:                 dispatch_to_type<double>(s_ptr, d_ptr, new_dtype, n); break;
        }
        return out;
    }

    // Non-contiguous source: first pack to contiguous then cast
    auto contig = ascontiguousarray();
    return contig->astype(new_dtype, copy, casting);
}

// Phase 107: Memory Order Transformations
std::shared_ptr<NDArray> NDArray::swapaxes(int64_t axis1, int64_t axis2) const {
    size_t n = ndim();
    if (axis1 < 0) axis1 += n;
    if (axis2 < 0) axis2 += n;
    if (axis1 < 0 || static_cast<size_t>(axis1) >= n || axis2 < 0 || static_cast<size_t>(axis2) >= n) {
        throw std::out_of_range("Axis out of range in swapaxes");
    }
    std::vector<int64_t> axes(n);
    for (size_t i = 0; i < n; ++i) axes[i] = static_cast<int64_t>(i);
    std::swap(axes[axis1], axes[axis2]);
    return transpose(axes);
}

std::shared_ptr<NDArray> NDArray::asfortranarray() const {
    if (is_f_contiguous()) {
        return std::const_pointer_cast<NDArray>(shared_from_this());
    }

    auto out = create(shape_, dtype_, device(), true);
    size_t isize = itemsize();
    char* dst = static_cast<char*>(out->raw_data());
    const char* src_base = static_cast<const char*>(raw_data());

    size_t n = ndim();
    std::vector<int64_t> indices(n, 0);

    for (size_t idx = 0; idx < total_elements_; ++idx) {
        int64_t src_offset = 0;
        int64_t dst_offset = 0;
        for (size_t dim = 0; dim < n; ++dim) {
            src_offset += indices[dim] * strides_[dim];
            dst_offset += indices[dim] * out->strides()[dim];
        }
        std::memcpy(dst + dst_offset, src_base + src_offset, isize);

        for (int dim = static_cast<int>(n) - 1; dim >= 0; --dim) {
            indices[dim]++;
            if (indices[dim] < shape_[dim]) break;
            indices[dim] = 0;
        }
    }
    return out;
}

// Phase 109: OpenKL Column <-> NDArray Interop
std::shared_ptr<NDArray> NDArray::from_column(const std::shared_ptr<Buffer>& buffer,
                                            size_t length,
                                            DataType dtype,
                                            DeviceType device) {
    size_t isize = data_type_size(dtype);
    std::vector<int64_t> shape = {static_cast<int64_t>(length)};
    std::vector<int64_t> strides = {static_cast<int64_t>(isize)};
    if (!buffer) {
        return create(shape, dtype, device, false);
    }
    return std::make_shared<NDArray>(shape, strides, dtype, buffer, 0, nullptr);
}

// Phase 108: Array Serialization & Fast Binary I/O (.npy)
void NDArray::save_npy(const std::string& filepath, const NDArray& arr) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open file for writing: " + filepath);
    }

    out.write("\x93NUMPY", 6);
    char ver[2] = {1, 0};
    out.write(ver, 2);

    std::string header = "{'descr': '" + arr.typestr() + "', 'fortran_order': " +
                         (arr.is_f_contiguous() && !arr.is_c_contiguous() ? "True" : "False") +
                         ", 'shape': (";
    for (size_t i = 0; i < arr.ndim(); ++i) {
        header += std::to_string(arr.shape()[i]) + (arr.ndim() == 1 ? "," : ", ");
    }
    header += "), }";

    size_t unpadded = 10 + header.size() + 1;
    size_t target_len = ((unpadded + 63) / 64) * 64;
    size_t pad_spaces = target_len - unpadded;
    header.append(pad_spaces, ' ');
    header += "\n";

    uint16_t hlen = static_cast<uint16_t>(header.size());
    out.write(reinterpret_cast<const char*>(&hlen), 2);
    out.write(header.data(), header.size());

    if (arr.is_c_contiguous()) {
        out.write(static_cast<const char*>(arr.raw_data()), arr.nbytes());
    } else {
        auto contig = arr.ascontiguousarray();
        out.write(static_cast<const char*>(contig->raw_data()), contig->nbytes());
    }
}

std::shared_ptr<NDArray> NDArray::load_npy(const std::string& filepath, bool use_mmap) {
    int fd = open(filepath.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open .npy file: " + filepath);
    }
    struct stat st;
    if (fstat(fd, &st) < 0) {
        close(fd);
        throw std::runtime_error("Failed to stat .npy file: " + filepath);
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 16) {
        close(fd);
        throw std::runtime_error("Corrupted .npy file: " + filepath);
    }

    void* mapped = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed for .npy file: " + filepath);
    }

    const uint8_t* ptr = static_cast<const uint8_t*>(mapped);
    if (std::memcmp(ptr, "\x93NUMPY", 6) != 0) {
        munmap(mapped, file_size);
        close(fd);
        throw std::runtime_error("Invalid .npy magic header: " + filepath);
    }

    uint8_t major = ptr[6];
    size_t header_len = 0;
    size_t data_offset = 0;
    if (major == 1) {
        header_len = ptr[8] | (ptr[9] << 8);
        data_offset = 10 + header_len;
    } else if (major == 2) {
        header_len = ptr[8] | (ptr[9] << 8) | (ptr[10] << 16) | (ptr[11] << 24);
        data_offset = 12 + header_len;
    } else {
        munmap(mapped, file_size);
        close(fd);
        throw std::runtime_error("Unsupported .npy version: " + std::to_string(major));
    }

    std::string header(reinterpret_cast<const char*>(ptr + (major == 1 ? 10 : 12)), header_len);

    DataType dt = DataType::Float64;
    auto descr_pos = header.find("'descr'");
    if (descr_pos != std::string::npos) {
        auto q1 = header.find("'", descr_pos + 7);
        auto q2 = header.find("'", q1 + 1);
        if (q1 != std::string::npos && q2 != std::string::npos) {
            std::string d = header.substr(q1 + 1, q2 - q1 - 1);
            if (d == "<f8" || d == "f8") dt = DataType::Float64;
            else if (d == "<f4" || d == "f4") dt = DataType::Float32;
            else if (d == "<i8" || d == "i8") dt = DataType::Int64;
            else if (d == "<i4" || d == "i4") dt = DataType::Int32;
            else if (d == "<i2" || d == "i2") dt = DataType::Int16;
            else if (d == "|i1" || d == "i1") dt = DataType::Int8;
            else if (d == "<u8" || d == "u8") dt = DataType::UInt64;
            else if (d == "<u4" || d == "u4") dt = DataType::UInt32;
            else if (d == "<u2" || d == "u2") dt = DataType::UInt16;
            else if (d == "|u1" || d == "u1") dt = DataType::UInt8;
            else if (d == "|b1" || d == "b1") dt = DataType::Bool;
        }
    }

    bool fortran_order = (header.find("'fortran_order': True") != std::string::npos);

    std::vector<int64_t> shape;
    auto shape_pos = header.find("'shape'");
    if (shape_pos != std::string::npos) {
        auto p1 = header.find("(", shape_pos);
        auto p2 = header.find(")", p1);
        if (p1 != std::string::npos && p2 != std::string::npos) {
            std::string s_str = header.substr(p1 + 1, p2 - p1 - 1);
            std::stringstream ss(s_str);
            std::string item;
            while (std::getline(ss, item, ',')) {
                item.erase(0, item.find_first_not_of(" \t\r\n"));
                item.erase(item.find_last_not_of(" \t\r\n") + 1);
                if (!item.empty()) {
                    shape.push_back(std::stoll(item));
                }
            }
        }
    }

    if (use_mmap) {
        auto deleter = [mapped, file_size, fd]() {
            munmap(mapped, file_size);
            close(fd);
        };
        size_t data_bytes = file_size - data_offset;
        void* data_ptr = const_cast<void*>(static_cast<const void*>(ptr + data_offset));
        auto buf = Buffer::from_unowned(data_ptr, data_bytes, DeviceType::CPU, deleter);
        size_t isize = data_type_size(dt);
        auto strides = fortran_order ? compute_f_strides(shape, isize) : compute_c_strides(shape, isize);
        return NDArray::from_buffer(buf, shape, strides, 0, dt, nullptr);
    } else {
        size_t data_bytes = file_size - data_offset;
        auto buf = Buffer::create(data_bytes, DeviceType::CPU);
        std::memcpy(buf->data(), ptr + data_offset, data_bytes);
        munmap(mapped, file_size);
        close(fd);
        size_t isize = data_type_size(dt);
        auto strides = fortran_order ? compute_f_strides(shape, isize) : compute_c_strides(shape, isize);
        return NDArray::from_buffer(buf, shape, strides, 0, dt, nullptr);
    }
}

// Phase 111: Generalized N-Dimensional Broadcasting Iterator
std::vector<int64_t> NDArray::broadcast_shapes(const std::vector<int64_t>& s1, const std::vector<int64_t>& s2) {
    size_t n1 = s1.size();
    size_t n2 = s2.size();
    size_t n_out = std::max(n1, n2);
    std::vector<int64_t> out(n_out);

    for (size_t i = 0; i < n_out; ++i) {
        int64_t d1 = (i < n_out - n1) ? 1 : s1[i - (n_out - n1)];
        int64_t d2 = (i < n_out - n2) ? 1 : s2[i - (n_out - n2)];
        if (d1 == d2) {
            out[i] = d1;
        } else if (d1 == 1) {
            out[i] = d2;
        } else if (d2 == 1) {
            out[i] = d1;
        } else {
            throw std::invalid_argument("operands could not be broadcast together");
        }
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::broadcast_to(const std::vector<int64_t>& target_shape) const {
    if (shape_ == target_shape) {
        return std::const_pointer_cast<NDArray>(shared_from_this());
    }
    size_t n_src = shape_.size();
    size_t n_tgt = target_shape.size();
    if (n_src > n_tgt) {
        throw std::invalid_argument("Cannot broadcast to a shape of lower dimensionality");
    }

    std::vector<int64_t> new_strides(n_tgt, 0);
    size_t offset_dim = n_tgt - n_src;

    for (size_t i = 0; i < n_tgt; ++i) {
        if (i < offset_dim) {
            new_strides[i] = 0;
        } else {
            size_t src_i = i - offset_dim;
            int64_t s_dim = shape_[src_i];
            int64_t t_dim = target_shape[i];
            if (s_dim == t_dim) {
                new_strides[i] = strides_[src_i];
            } else if (s_dim == 1) {
                new_strides[i] = 0;
            } else {
                throw std::invalid_argument("Cannot broadcast dimension " + std::to_string(s_dim) + " to " + std::to_string(t_dim));
            }
        }
    }

    auto self_base = base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this());
    return std::make_shared<NDArray>(target_shape, new_strides, dtype_, buffer_, offset_bytes_, self_base);
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> NDArray::broadcast_arrays(const NDArray& a, const NDArray& b) {
    auto common_shape = broadcast_shapes(a.shape(), b.shape());
    return {a.broadcast_to(common_shape), b.broadcast_to(common_shape)};
}

// Phase 112–114: Arithmetic Operations and Kernels
namespace {

template<typename T>
struct is_fp : std::integral_constant<bool, std::is_floating_point_v<T>
#if OPENKL_HAS_NATIVE_FP16
    || std::is_same_v<T, fp16_t>
#endif
    || std::is_same_v<T, bf16_t>
    || std::is_same_v<T, fp8_e4m3_t>
    || std::is_same_v<T, fp8_e5m2_t>
> {};

template<typename T>
inline constexpr bool is_fp_v = is_fp<T>::value;

struct OpAdd {
    template<typename T> T operator()(T a, T b) const { return a + b; }
};
struct OpSub {
    template<typename T> T operator()(T a, T b) const { return a - b; }
};
struct OpMul {
    template<typename T> T operator()(T a, T b) const { return a * b; }
};
struct OpDiv {
    template<typename T> T operator()(T a, T b) const {
        if constexpr (is_fp_v<T>) {
            return a / b;
        } else {
            return b == 0 ? 0 : a / b;
        }
    }
};
struct OpFloorDiv {
    template<typename T> T operator()(T a, T b) const {
        if constexpr (is_fp_v<T>) {
            double da = static_cast<double>(a);
            double db = static_cast<double>(b);
            return T(static_cast<float>(std::floor(da / db)));
        } else {
            return b == 0 ? 0 : static_cast<T>(std::floor(static_cast<double>(a) / static_cast<double>(b)));
        }
    }
};
struct OpMod {
    template<typename T> T operator()(T a, T b) const {
        if constexpr (is_fp_v<T>) {
            double da = static_cast<double>(a);
            double db = static_cast<double>(b);
            double rem = std::fmod(da, db);
            if ((rem < 0.0 && db > 0.0) || (rem > 0.0 && db < 0.0)) rem += db;
            return T(static_cast<float>(rem));
        } else {
            if (b == 0) return 0;
            T rem = a % b;
            if ((rem < 0 && b > 0) || (rem > 0 && b < 0)) rem += b;
            return rem;
        }
    }
};
struct OpPow {
    template<typename T> T operator()(T a, T b) const {
        if constexpr (is_fp_v<T>) {
            double da = static_cast<double>(a);
            double db = static_cast<double>(b);
            return T(static_cast<float>(std::pow(da, db)));
        } else {
            return static_cast<T>(std::pow(static_cast<double>(a), static_cast<double>(b)));
        }
    }
};

template<typename T, typename Op>
static void execute_binary_strided(const char* a_base, const std::vector<int64_t>& a_strides,
                                   const char* b_base, const std::vector<int64_t>& b_strides,
                                   T* out, const std::vector<int64_t>& shape,
                                   size_t total_elements, Op op) {
    size_t ndim = shape.size();
    if (ndim == 1) {
        int64_t sa = a_strides[0];
        int64_t sb = b_strides[0];
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < total_elements; ++i) {
            const T* pa = reinterpret_cast<const T*>(a_base + i * sa);
            const T* pb = reinterpret_cast<const T*>(b_base + i * sb);
            out[i] = op(*pa, *pb);
        }
        return;
    }

    if (ndim == 2) {
        int64_t sa0 = a_strides[0], sa1 = a_strides[1];
        int64_t sb0 = b_strides[0], sb1 = b_strides[1];
        int64_t rows = shape[0], cols = shape[1];
        size_t idx = 0;
        for (int64_t r = 0; r < rows; ++r) {
            const char* a_row = a_base + r * sa0;
            const char* b_row = b_base + r * sb0;
            #pragma clang loop vectorize(enable)
            for (int64_t c = 0; c < cols; ++c) {
                const T* pa = reinterpret_cast<const T*>(a_row + c * sa1);
                const T* pb = reinterpret_cast<const T*>(b_row + c * sb1);
                out[idx++] = op(*pa, *pb);
            }
        }
        return;
    }

    std::vector<int64_t> coords(ndim, 0);
    int64_t a_offset = 0;
    int64_t b_offset = 0;

    for (size_t i = 0; i < total_elements; ++i) {
        const T* pa = reinterpret_cast<const T*>(a_base + a_offset);
        const T* pb = reinterpret_cast<const T*>(b_base + b_offset);
        out[i] = op(*pa, *pb);

        for (int d = static_cast<int>(ndim) - 1; d >= 0; --d) {
            coords[d]++;
            a_offset += a_strides[d];
            b_offset += b_strides[d];
            if (coords[d] < shape[d]) {
                break;
            }
            a_offset -= coords[d] * a_strides[d];
            b_offset -= coords[d] * b_strides[d];
            coords[d] = 0;
        }
    }
}

template<typename T, typename Op>
static void run_binary_dispatch(const NDArray& a, const NDArray& b, NDArray& out, Op op) {
    size_t n = out.size();
    const char* a_raw = static_cast<const char*>(a.raw_data());
    const char* b_raw = static_cast<const char*>(b.raw_data());
    char* out_raw = static_cast<char*>(out.raw_data());

    bool a_contig = a.is_c_contiguous();
    bool b_contig = b.is_c_contiguous();

    if (a_contig && b_contig && a.shape() == out.shape() && b.shape() == out.shape()) {
        const T* a_ptr = reinterpret_cast<const T*>(a_raw);
        const T* b_ptr = reinterpret_cast<const T*>(b_raw);
        T* o_ptr = reinterpret_cast<T*>(out_raw);

        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) {
            o_ptr[i] = op(a_ptr[i], b_ptr[i]);
        }
        return;
    }

    execute_binary_strided<T>(a_raw, a.strides(), b_raw, b.strides(),
                              reinterpret_cast<T*>(out_raw), out.shape(), n, op);
}

template<typename Op>
static std::shared_ptr<NDArray> apply_binary_op(const NDArray& a_in, const NDArray& b_in, Op op, DataType force_type = DataType::Float64, bool use_forced = false) {
    auto [a_bc, b_bc] = NDArray::broadcast_arrays(a_in, b_in);
    DataType target_dtype = use_forced ? force_type : NDArray::promote_types(a_bc->dtype(), b_bc->dtype());

    DeviceType dev = DeviceCoExecutionManager::promote_device(a_in.device(), b_in.device());
    const char* operation = "binary";
    if constexpr (std::is_same_v<Op, OpAdd>) operation = "add";
    else if constexpr (std::is_same_v<Op, OpSub>) operation = "subtract";
    else if constexpr (std::is_same_v<Op, OpMul>) operation = "multiply";
    else if constexpr (std::is_same_v<Op, OpDiv>) operation = "divide";
    ScopedOperationProfile profile(operation, target_dtype, DeviceType::CPU, a_bc->shape());
    profile.event.requested_device = DeviceContextManager::get_thread_device();

    if (DeviceContextManager::get_thread_device() == DeviceType::Auto) {
        DispatchRequest request;
        request.gpu = DeviceDispatcher::instance().primary_gpu_device();
        request.dtype = target_dtype;
        request.gpu_supported = target_dtype == DataType::Float32 &&
            (std::is_same_v<Op, OpAdd> || std::is_same_v<Op, OpSub> ||
             std::is_same_v<Op, OpMul> || std::is_same_v<Op, OpDiv>);
        request.contiguous = a_bc->is_c_contiguous() && b_bc->is_c_contiguous();
        request.operands = {{a_in.device(), a_in.nbytes(), a_in.device() == DeviceType::Metal},
                            {b_in.device(), b_in.nbytes(), b_in.device() == DeviceType::Metal}};
        request.flops = a_bc->size();
        request.output_bytes = a_bc->size() * data_type_size(target_dtype);
#ifdef OPENKL_ENABLE_METAL
        if (request.gpu == DeviceType::Metal) request.available_gpu_bytes = metal::free_memory_bytes();
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (request.gpu == DeviceType::CUDA) request.available_gpu_bytes = cuda::free_memory_bytes();
#endif
#ifdef OPENKL_ENABLE_HIP
        if (request.gpu == DeviceType::HIP) request.available_gpu_bytes = hip::free_memory_bytes();
#endif

        auto decision = DeviceDispatcher::choose(request, DeviceDispatcher::instance().cost_model(request.gpu));
        dev = decision.device;
        profile.event.dispatch_reason = decision.reason;
        profile.event.estimated_transfer_bytes = decision.transfer_bytes;
    }

    auto [a_aligned, b_aligned] = DeviceCoExecutionManager::instance().prepare_operands(*a_bc, *b_bc, dev);

    auto a_cast = (a_aligned->dtype() == target_dtype) ? a_aligned : a_aligned->astype(target_dtype, false);
    auto b_cast = (b_aligned->dtype() == target_dtype) ? b_aligned : b_aligned->astype(target_dtype, false);

    if (DeviceContextManager::get_thread_device() == DeviceType::HeterogeneousSplit || a_in.device() == DeviceType::HeterogeneousSplit || b_in.device() == DeviceType::HeterogeneousSplit) {
        std::string op_str = "add";
        if constexpr (std::is_same_v<Op, OpSub>) op_str = "sub";
        else if constexpr (std::is_same_v<Op, OpMul>) op_str = "mul";
        else if constexpr (std::is_same_v<Op, OpDiv>) op_str = "div";
        return openkl::engine::HeterogeneousSplitter::instance().elementwise_binary_split(*a_cast, *b_cast, op_str);
    }

    auto out = NDArray::create(a_cast->shape(), target_dtype, dev, false);
#ifdef OPENKL_ENABLE_CUDA
    if (dev == DeviceType::CUDA && target_dtype == DataType::Float32 &&
        a_cast->is_c_contiguous() && b_cast->is_c_contiguous() &&
        !a_cast->offset_bytes() && !b_cast->offset_bytes() &&
        cuda::enqueue_binary(operation, a_cast->buffer(), b_cast->buffer(), out->buffer(), out->size())) {
        profile.event.device = DeviceType::CUDA;
        profile.event.timing_source = "host_enqueue";
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_HIP
    if (dev == DeviceType::HIP && target_dtype == DataType::Float32 &&
        a_cast->is_c_contiguous() && b_cast->is_c_contiguous() &&
        !a_cast->offset_bytes() && !b_cast->offset_bytes() &&
        hip::enqueue_binary(operation, a_cast->buffer(), b_cast->buffer(), out->buffer(), out->size())) {
        profile.event.device = DeviceType::HIP;
        profile.event.timing_source = "host_enqueue";
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_METAL
    if (dev == DeviceType::Metal && target_dtype == DataType::Float32 &&
        a_cast->is_c_contiguous() && b_cast->is_c_contiguous() &&
        !a_cast->offset_bytes() && !b_cast->offset_bytes() &&
        metal::enqueue_binary(operation, a_cast->buffer(), b_cast->buffer(), out->buffer(), out->size())) {
        profile.event.device = DeviceType::Metal;
        profile.event.timing_source = "host_enqueue";
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_METAL
    auto native_handle = [](const std::shared_ptr<NDArray>& array) -> void* {
        return array->buffer() && array->raw_data() == array->buffer()->data()
            ? array->buffer()->native_handle() : nullptr;
    };
#endif


#ifdef OPENKL_ENABLE_METAL
    if (dev == DeviceType::Metal && metal::is_available() && a_cast->is_c_contiguous() && b_cast->is_c_contiguous() && target_dtype == DataType::Float32) {
        if constexpr (std::is_same_v<Op, OpAdd>) {
            metal::add_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size(),
                native_handle(a_cast), native_handle(b_cast), native_handle(out));
            profile.event.device = dev;
            return out;
        } else if constexpr (std::is_same_v<Op, OpSub>) {
            metal::subtract_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size(),
                native_handle(a_cast), native_handle(b_cast), native_handle(out));
            profile.event.device = dev;
            return out;
        } else if constexpr (std::is_same_v<Op, OpMul>) {
            metal::multiply_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size(),
                native_handle(a_cast), native_handle(b_cast), native_handle(out));
            profile.event.device = dev;
            return out;
        } else if constexpr (std::is_same_v<Op, OpDiv>) {
            metal::divide_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size(),
                native_handle(a_cast), native_handle(b_cast), native_handle(out));
            profile.event.device = dev;
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (dev == DeviceType::CUDA && cuda::is_available() && a_cast->is_c_contiguous() &&
        b_cast->is_c_contiguous() && target_dtype == DataType::Float32) {
        if constexpr (std::is_same_v<Op, OpAdd>) {
            cuda::add_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
        else if constexpr (std::is_same_v<Op, OpSub>) {
            cuda::subtract_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
        else if constexpr (std::is_same_v<Op, OpMul>) {
            cuda::multiply_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
        else if constexpr (std::is_same_v<Op, OpDiv>) {
            cuda::divide_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (dev == DeviceType::HIP && hip::is_available() && a_cast->is_c_contiguous() &&
        b_cast->is_c_contiguous() && target_dtype == DataType::Float32) {
        if constexpr (std::is_same_v<Op, OpAdd>) {
            hip::add_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
        else if constexpr (std::is_same_v<Op, OpSub>) {
            hip::subtract_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
        else if constexpr (std::is_same_v<Op, OpMul>) {
            hip::multiply_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
        else if constexpr (std::is_same_v<Op, OpDiv>) {
            hip::divide_float(a_cast->raw_data(), b_cast->raw_data(), out->raw_data(), out->size());
            profile.event.device = dev;
            return out;
        }
    }
#endif

    if (dev != DeviceType::CPU) profile.event.fallback_reason = "no native kernel for operation, dtype, or layout";
    switch (target_dtype) {
#if OPENKL_HAS_NATIVE_FP16
        case DataType::Float16:  run_binary_dispatch<fp16_t>(*a_cast, *b_cast, *out, op); break;
#endif
        case DataType::BFloat16: run_binary_dispatch<bf16_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::FP8_E4M3: run_binary_dispatch<fp8_e4m3_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::FP8_E5M2: run_binary_dispatch<fp8_e5m2_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::Float64:  run_binary_dispatch<double>(*a_cast, *b_cast, *out, op); break;
        case DataType::Float32:  run_binary_dispatch<float>(*a_cast, *b_cast, *out, op); break;
        case DataType::Int64:    run_binary_dispatch<int64_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::Int32:    run_binary_dispatch<int32_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::Int16:    run_binary_dispatch<int16_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::Int8:     run_binary_dispatch<int8_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::UInt64:   run_binary_dispatch<uint64_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::UInt32:   run_binary_dispatch<uint32_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::UInt16:   run_binary_dispatch<uint16_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::UInt8:    run_binary_dispatch<uint8_t>(*a_cast, *b_cast, *out, op); break;
        case DataType::Bool:     run_binary_dispatch<uint8_t>(*a_cast, *b_cast, *out, op); break;
        default:                 run_binary_dispatch<double>(*a_cast, *b_cast, *out, op); break;
    }
    return out;
}

} // anonymous namespace

std::shared_ptr<NDArray> NDArray::add(const NDArray& other) const {
    return apply_binary_op(*this, other, OpAdd{});
}

std::shared_ptr<NDArray> NDArray::subtract(const NDArray& other) const {
    return apply_binary_op(*this, other, OpSub{});
}

std::shared_ptr<NDArray> NDArray::multiply(const NDArray& other) const {
    return apply_binary_op(*this, other, OpMul{});
}

std::shared_ptr<NDArray> NDArray::divide(const NDArray& other) const {
    DataType dt1 = dtype();
    DataType dt2 = other.dtype();
    if (dt1 == DataType::Float16 && dt2 == DataType::Float16) {
        return apply_binary_op(*this, other, OpDiv{}, DataType::Float16, true);
    }
    if (dt1 == DataType::BFloat16 && dt2 == DataType::BFloat16) {
        return apply_binary_op(*this, other, OpDiv{}, DataType::BFloat16, true);
    }
    if (dt1 == DataType::FP8_E4M3 && dt2 == DataType::FP8_E4M3) {
        return apply_binary_op(*this, other, OpDiv{}, DataType::FP8_E4M3, true);
    }
    if (dt1 == DataType::FP8_E5M2 && dt2 == DataType::FP8_E5M2) {
        return apply_binary_op(*this, other, OpDiv{}, DataType::FP8_E5M2, true);
    }
    bool is_float = (dt1 == DataType::Float32 && dt2 == DataType::Float32);
    DataType out_type = is_float ? DataType::Float32 : DataType::Float64;
    return apply_binary_op(*this, other, OpDiv{}, out_type, true);
}

std::shared_ptr<NDArray> NDArray::floor_divide(const NDArray& other) const {
    return apply_binary_op(*this, other, OpFloorDiv{});
}

std::shared_ptr<NDArray> NDArray::remainder(const NDArray& other) const {
    return apply_binary_op(*this, other, OpMod{});
}

std::shared_ptr<NDArray> NDArray::power(const NDArray& other) const {
    return apply_binary_op(*this, other, OpPow{});
}

std::shared_ptr<NDArray> NDArray::negative() const {
    auto zero = zeros(shape_, dtype_, device());
    return zero->subtract(*this);
}

std::shared_ptr<NDArray> NDArray::abs() const {
    auto out = create(shape_, dtype_, device(), false);
    size_t n = size();
    if (is_c_contiguous()) {
        if (dtype_ == DataType::Float64) {
            const double* src = data<double>();
            double* dst = out->data<double>();
            for (size_t i = 0; i < n; ++i) dst[i] = std::abs(src[i]);
            return out;
        } else if (dtype_ == DataType::Float32) {
            const float* src = data<float>();
            float* dst = out->data<float>();
            for (size_t i = 0; i < n; ++i) dst[i] = std::abs(src[i]);
            return out;
        }
    }
    auto contig = ascontiguousarray();
    return contig->abs();
}

static DataType scalar_compatible_dtype(DataType dt) {
    if (dt == DataType::Float32) return DataType::Float32;
    if (dt == DataType::Float16) return DataType::Float16;
    if (dt == DataType::BFloat16) return DataType::BFloat16;
    return DataType::Float64;
}

static std::shared_ptr<NDArray> make_scalar_array(double scalar, DataType dt, DeviceType dev) {
    DataType sc_dt = scalar_compatible_dtype(dt);
    auto sc_arr = NDArray::create({1}, sc_dt, dev, false);
    if (sc_dt == DataType::Float32) {
        sc_arr->data<float>()[0] = static_cast<float>(scalar);
    }
#if OPENKL_HAS_NATIVE_FP16
    else if (sc_dt == DataType::Float16) {
        sc_arr->data<fp16_t>()[0] = static_cast<fp16_t>(scalar);
    }
#endif
    else if (sc_dt == DataType::BFloat16) {
        sc_arr->data<bf16_t>()[0] = bf16_t(static_cast<float>(scalar));
    } else {
        sc_arr->data<double>()[0] = scalar;
    }
    return sc_arr;
}

std::shared_ptr<NDArray> NDArray::add_scalar(double scalar) const {
    auto sc_arr = make_scalar_array(scalar, dtype_, device());
    return add(*sc_arr);
}

std::shared_ptr<NDArray> NDArray::subtract_scalar(double scalar) const {
    auto sc_arr = make_scalar_array(scalar, dtype_, device());
    return subtract(*sc_arr);
}

std::shared_ptr<NDArray> NDArray::rsubtract_scalar(double scalar) const {
    auto sc_arr = make_scalar_array(scalar, dtype_, device());
    return sc_arr->subtract(*this);
}

std::shared_ptr<NDArray> NDArray::multiply_scalar(double scalar) const {
    auto sc_arr = make_scalar_array(scalar, dtype_, device());
    return multiply(*sc_arr);
}

std::shared_ptr<NDArray> NDArray::divide_scalar(double scalar) const {
    auto sc_arr = make_scalar_array(scalar, dtype_, device());
    return divide(*sc_arr);
}

std::shared_ptr<NDArray> NDArray::rdivide_scalar(double scalar) const {
    auto sc_arr = make_scalar_array(scalar, dtype_, device());
    return sc_arr->divide(*this);
}

std::shared_ptr<NDArray> NDArray::power_scalar(double scalar) const {
    auto sc_arr = create({1}, DataType::Float64, device(), false);
    sc_arr->data<double>()[0] = scalar;
    return power(*sc_arr);
}

std::shared_ptr<NDArray> NDArray::rpower_scalar(double scalar) const {
    auto sc_arr = create({1}, DataType::Float64, device(), false);
    sc_arr->data<double>()[0] = scalar;
    return sc_arr->power(*this);
}

// Phase 115: Transcendental & Special Mathematical Functions
namespace {

template<typename Op>
static std::shared_ptr<NDArray> apply_unary_math(const NDArray& arr, Op op) {
    DataType dt = arr.dtype();
    DataType out_type = (dt == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto casted = (dt == out_type) ? std::const_pointer_cast<NDArray>(arr.shared_from_this()) : arr.astype(out_type, false);
    auto out = NDArray::create(casted->shape(), out_type, casted->device(), false);

    size_t n = out->size();
    if (casted->is_c_contiguous()) {
        if (out_type == DataType::Float32) {
            const float* src = casted->data<float>();
            float* dst = out->data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(op(src[i]));
        } else {
            const double* src = casted->data<double>();
            double* dst = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) dst[i] = op(src[i]);
        }
        return out;
    }

    auto contig = casted->ascontiguousarray();
    return apply_unary_math(*contig, op);
}

} // anonymous namespace

std::shared_ptr<NDArray> NDArray::sin() const {
    return apply_unary_math(*this, [](auto x) { return std::sin(x); });
}

std::shared_ptr<NDArray> NDArray::cos() const {
    return apply_unary_math(*this, [](auto x) { return std::cos(x); });
}

std::shared_ptr<NDArray> NDArray::tan() const {
    return apply_unary_math(*this, [](auto x) { return std::tan(x); });
}

std::shared_ptr<NDArray> NDArray::arcsin() const {
    return apply_unary_math(*this, [](auto x) { return std::asin(x); });
}

std::shared_ptr<NDArray> NDArray::arccos() const {
    return apply_unary_math(*this, [](auto x) { return std::acos(x); });
}

std::shared_ptr<NDArray> NDArray::arctan() const {
    return apply_unary_math(*this, [](auto x) { return std::atan(x); });
}

std::shared_ptr<NDArray> NDArray::exp() const {
    return apply_unary_math(*this, [](auto x) { return std::exp(x); });
}

std::shared_ptr<NDArray> NDArray::log() const {
    return apply_unary_math(*this, [](auto x) { return std::log(x); });
}

std::shared_ptr<NDArray> NDArray::log2() const {
    return apply_unary_math(*this, [](auto x) { return std::log2(x); });
}

std::shared_ptr<NDArray> NDArray::log10() const {
    return apply_unary_math(*this, [](auto x) { return std::log10(x); });
}

std::shared_ptr<NDArray> NDArray::sqrt() const {
    return apply_unary_math(*this, [](auto x) { return std::sqrt(x); });
}

std::shared_ptr<NDArray> NDArray::sinh() const {
    return apply_unary_math(*this, [](auto x) { return std::sinh(x); });
}

std::shared_ptr<NDArray> NDArray::cosh() const {
    return apply_unary_math(*this, [](auto x) { return std::cosh(x); });
}

std::shared_ptr<NDArray> NDArray::tanh() const {
    return apply_unary_math(*this, [](auto x) { return std::tanh(x); });
}

// Phase 116: Bitwise, Logical & Comparison Operators
namespace {

template<typename Op>
static std::shared_ptr<NDArray> apply_comparison_op(const NDArray& a_in, const NDArray& b_in, Op op) {
    auto [a_bc, b_bc] = NDArray::broadcast_arrays(a_in, b_in);
    DataType common_type = NDArray::promote_types(a_bc->dtype(), b_bc->dtype());

    DeviceType dev = DeviceCoExecutionManager::promote_device(a_in.device(), b_in.device());
    auto [a_aligned, b_aligned] = DeviceCoExecutionManager::instance().prepare_operands(*a_bc, *b_bc, dev);

    auto a_cast = (a_aligned->dtype() == common_type) ? a_aligned : a_aligned->astype(common_type, false);
    auto b_cast = (b_aligned->dtype() == common_type) ? b_aligned : b_aligned->astype(common_type, false);

    auto out = NDArray::create(a_cast->shape(), DataType::Bool, dev, false);
    uint8_t* out_ptr = out->data<uint8_t>();
    size_t n = out->size();

    auto run_cmp = [&](auto dummy) {
        using T = decltype(dummy);
        if (a_cast->is_c_contiguous() && b_cast->is_c_contiguous()) {
            const T* pa = a_cast->data<T>();
            const T* pb = b_cast->data<T>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                out_ptr[i] = op(pa[i], pb[i]) ? 1 : 0;
            }
        } else {
            auto ca = a_cast->ascontiguousarray();
            auto cb = b_cast->ascontiguousarray();
            const T* pa = ca->data<T>();
            const T* pb = cb->data<T>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                out_ptr[i] = op(pa[i], pb[i]) ? 1 : 0;
            }
        }
    };

    switch (common_type) {
        case DataType::Float64: run_cmp(double{}); break;
        case DataType::Float32: run_cmp(float{}); break;
        case DataType::Int64:   run_cmp(int64_t{}); break;
        case DataType::Int32:   run_cmp(int32_t{}); break;
        case DataType::Int16:   run_cmp(int16_t{}); break;
        case DataType::Int8:    run_cmp(int8_t{}); break;
        case DataType::UInt64:  run_cmp(uint64_t{}); break;
        case DataType::UInt32:  run_cmp(uint32_t{}); break;
        case DataType::UInt16:  run_cmp(uint16_t{}); break;
        case DataType::UInt8:
        case DataType::Bool:    run_cmp(uint8_t{}); break;
        default:                run_cmp(double{}); break;
    }
    return out;
}

} // anonymous namespace

std::shared_ptr<NDArray> NDArray::equal(const NDArray& other) const {
    return apply_comparison_op(*this, other, [](auto a, auto b) { return a == b; });
}

std::shared_ptr<NDArray> NDArray::not_equal(const NDArray& other) const {
    return apply_comparison_op(*this, other, [](auto a, auto b) { return a != b; });
}

std::shared_ptr<NDArray> NDArray::less(const NDArray& other) const {
    return apply_comparison_op(*this, other, [](auto a, auto b) { return a < b; });
}

std::shared_ptr<NDArray> NDArray::less_equal(const NDArray& other) const {
    return apply_comparison_op(*this, other, [](auto a, auto b) { return a <= b; });
}

std::shared_ptr<NDArray> NDArray::greater(const NDArray& other) const {
    return apply_comparison_op(*this, other, [](auto a, auto b) { return a > b; });
}

std::shared_ptr<NDArray> NDArray::greater_equal(const NDArray& other) const {
    return apply_comparison_op(*this, other, [](auto a, auto b) { return a >= b; });
}

std::shared_ptr<NDArray> NDArray::equal_scalar(double scalar) const {
    auto sc = create({1}, DataType::Float64, device(), false);
    sc->data<double>()[0] = scalar;
    return equal(*sc);
}

std::shared_ptr<NDArray> NDArray::not_equal_scalar(double scalar) const {
    auto sc = create({1}, DataType::Float64, device(), false);
    sc->data<double>()[0] = scalar;
    return not_equal(*sc);
}

std::shared_ptr<NDArray> NDArray::less_scalar(double scalar) const {
    auto sc = create({1}, DataType::Float64, device(), false);
    sc->data<double>()[0] = scalar;
    return less(*sc);
}

std::shared_ptr<NDArray> NDArray::less_equal_scalar(double scalar) const {
    auto sc = create({1}, DataType::Float64, device(), false);
    sc->data<double>()[0] = scalar;
    return less_equal(*sc);
}

std::shared_ptr<NDArray> NDArray::greater_scalar(double scalar) const {
    auto sc = create({1}, DataType::Float64, device(), false);
    sc->data<double>()[0] = scalar;
    return greater(*sc);
}

std::shared_ptr<NDArray> NDArray::greater_equal_scalar(double scalar) const {
    auto sc = create({1}, DataType::Float64, device(), false);
    sc->data<double>()[0] = scalar;
    return greater_equal(*sc);
}

std::shared_ptr<NDArray> NDArray::bitwise_and(const NDArray& other) const {
    auto [a_bc, b_bc] = broadcast_arrays(*this, other);
    auto ca = a_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto cb = b_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto out = create(ca->shape(), DataType::Int64, device(), false);
    size_t n = out->size();
    const int64_t* pa = ca->data<int64_t>();
    const int64_t* pb = cb->data<int64_t>();
    int64_t* po = out->data<int64_t>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] & pb[i];
    return out->astype(promote_types(dtype_, other.dtype()), false);
}

std::shared_ptr<NDArray> NDArray::bitwise_or(const NDArray& other) const {
    auto [a_bc, b_bc] = broadcast_arrays(*this, other);
    auto ca = a_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto cb = b_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto out = create(ca->shape(), DataType::Int64, device(), false);
    size_t n = out->size();
    const int64_t* pa = ca->data<int64_t>();
    const int64_t* pb = cb->data<int64_t>();
    int64_t* po = out->data<int64_t>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] | pb[i];
    return out->astype(promote_types(dtype_, other.dtype()), false);
}

std::shared_ptr<NDArray> NDArray::bitwise_xor(const NDArray& other) const {
    auto [a_bc, b_bc] = broadcast_arrays(*this, other);
    auto ca = a_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto cb = b_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto out = create(ca->shape(), DataType::Int64, device(), false);
    size_t n = out->size();
    const int64_t* pa = ca->data<int64_t>();
    const int64_t* pb = cb->data<int64_t>();
    int64_t* po = out->data<int64_t>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] ^ pb[i];
    return out->astype(promote_types(dtype_, other.dtype()), false);
}

std::shared_ptr<NDArray> NDArray::bitwise_not() const {
    auto contig = astype(DataType::Int64, false)->ascontiguousarray();
    auto out = create(shape_, DataType::Int64, device(), false);
    size_t n = out->size();
    const int64_t* p = contig->data<int64_t>();
    int64_t* po = out->data<int64_t>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = ~p[i];
    return out->astype(dtype_, false);
}

std::shared_ptr<NDArray> NDArray::left_shift(const NDArray& other) const {
    auto [a_bc, b_bc] = broadcast_arrays(*this, other);
    auto ca = a_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto cb = b_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto out = create(ca->shape(), DataType::Int64, device(), false);
    size_t n = out->size();
    const int64_t* pa = ca->data<int64_t>();
    const int64_t* pb = cb->data<int64_t>();
    int64_t* po = out->data<int64_t>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] << pb[i];
    return out;
}

std::shared_ptr<NDArray> NDArray::right_shift(const NDArray& other) const {
    auto [a_bc, b_bc] = broadcast_arrays(*this, other);
    auto ca = a_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto cb = b_bc->astype(DataType::Int64, false)->ascontiguousarray();
    auto out = create(ca->shape(), DataType::Int64, device(), false);
    size_t n = out->size();
    const int64_t* pa = ca->data<int64_t>();
    const int64_t* pb = cb->data<int64_t>();
    int64_t* po = out->data<int64_t>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] >> pb[i];
    return out;
}

std::shared_ptr<NDArray> NDArray::where(const NDArray& condition, const NDArray& x, const NDArray& y) {
    auto common_shape = broadcast_shapes(condition.shape(), broadcast_shapes(x.shape(), y.shape()));
    auto c_bc = condition.broadcast_to(common_shape)->ascontiguousarray();
    auto c_bool = (c_bc->dtype() == DataType::Bool) ? c_bc : c_bc->astype(DataType::Bool, false);

    DataType out_type = promote_types(x.dtype(), y.dtype());
    auto x_cast = x.broadcast_to(common_shape)->astype(out_type, false)->ascontiguousarray();
    auto y_cast = y.broadcast_to(common_shape)->astype(out_type, false)->ascontiguousarray();

    auto out = create(common_shape, out_type, x.device(), false);
    size_t n = out->size();
    const uint8_t* m = c_bool->data<uint8_t>();
    size_t isize = data_type_size(out_type);
    const char* px = static_cast<const char*>(x_cast->raw_data());
    const char* py = static_cast<const char*>(y_cast->raw_data());
    char* po = static_cast<char*>(out->raw_data());

    for (size_t i = 0; i < n; ++i) {
        const char* src = m[i] ? (px + i * isize) : (py + i * isize);
        std::memcpy(po + i * isize, src, isize);
    }
    return out;
}

// Phase 118: Floating-Point Rounding & Clipping Kernels
std::shared_ptr<NDArray> NDArray::floor() const {
    return apply_unary_math(*this, [](auto x) { return std::floor(x); });
}

std::shared_ptr<NDArray> NDArray::ceil() const {
    return apply_unary_math(*this, [](auto x) { return std::ceil(x); });
}

std::shared_ptr<NDArray> NDArray::trunc() const {
    return apply_unary_math(*this, [](auto x) { return std::trunc(x); });
}

std::shared_ptr<NDArray> NDArray::round() const {
    return apply_unary_math(*this, [](auto x) { return std::round(x); });
}

std::shared_ptr<NDArray> NDArray::clip(double a_min, double a_max) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, dtype_, device(), false);
    size_t n = size();
    if (dtype_ == DataType::Float64) {
        const double* s = contig->data<double>();
        double* d = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) d[i] = std::clamp(s[i], a_min, a_max);
    } else if (dtype_ == DataType::Float32) {
        const float* s = contig->data<float>();
        float* d = out->data<float>();
        float fmin = static_cast<float>(a_min);
        float fmax = static_cast<float>(a_max);
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) d[i] = std::clamp(s[i], fmin, fmax);
    } else {
        auto f_cast = contig->astype(DataType::Float64, false);
        return f_cast->clip(a_min, a_max)->astype(dtype_, false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::copysign(const NDArray& other) const {
    auto [a_bc, b_bc] = broadcast_arrays(*this, other);
    auto ca = a_bc->astype(DataType::Float64, false)->ascontiguousarray();
    auto cb = b_bc->astype(DataType::Float64, false)->ascontiguousarray();
    auto out = create(ca->shape(), DataType::Float64, device(), false);
    size_t n = out->size();
    const double* pa = ca->data<double>();
    const double* pb = cb->data<double>();
    double* po = out->data<double>();
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) po[i] = std::copysign(pa[i], pb[i]);
    return out;
}

// Phase 119: In-Place Arithmetic & Aliasing Detection
bool NDArray::shares_memory_with(const NDArray& other) const {
    if (!buffer_ || !other.buffer_) return false;
    if (buffer_->data() == other.buffer_->data()) return true;
    uintptr_t a_start = reinterpret_cast<uintptr_t>(raw_data());
    uintptr_t a_end = a_start + nbytes();
    uintptr_t b_start = reinterpret_cast<uintptr_t>(other.raw_data());
    uintptr_t b_end = b_start + other.nbytes();
    return (a_start < b_end && b_start < a_end);
}

void NDArray::add_inplace(const NDArray& other) {
    if (is_c_contiguous() && other.is_c_contiguous() && shape_ == other.shape() && dtype_ == other.dtype()) {
        size_t n = total_elements_;
        if (dtype_ == DataType::Float64) {
            double* d = data<double>();
            const double* s = other.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] += s[i];
            return;
        } else if (dtype_ == DataType::Float32) {
            float* d = data<float>();
            const float* s = other.data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] += s[i];
            return;
        } else if (dtype_ == DataType::Int64) {
            int64_t* d = data<int64_t>();
            const int64_t* s = other.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] += s[i];
            return;
        } else if (dtype_ == DataType::Int32) {
            int32_t* d = data<int32_t>();
            const int32_t* s = other.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] += s[i];
            return;
        }
    }
    auto res = add(other);
    if (res->dtype() != dtype_) res = res->astype(dtype_, false);
    auto contig = res->is_c_contiguous() ? res : res->ascontiguousarray();
    std::memcpy(raw_data(), contig->raw_data(), nbytes());
}

void NDArray::subtract_inplace(const NDArray& other) {
    if (is_c_contiguous() && other.is_c_contiguous() && shape_ == other.shape() && dtype_ == other.dtype()) {
        size_t n = total_elements_;
        if (dtype_ == DataType::Float64) {
            double* d = data<double>();
            const double* s = other.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] -= s[i];
            return;
        } else if (dtype_ == DataType::Float32) {
            float* d = data<float>();
            const float* s = other.data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] -= s[i];
            return;
        } else if (dtype_ == DataType::Int64) {
            int64_t* d = data<int64_t>();
            const int64_t* s = other.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] -= s[i];
            return;
        } else if (dtype_ == DataType::Int32) {
            int32_t* d = data<int32_t>();
            const int32_t* s = other.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] -= s[i];
            return;
        }
    }
    auto res = subtract(other);
    if (res->dtype() != dtype_) res = res->astype(dtype_, false);
    auto contig = res->is_c_contiguous() ? res : res->ascontiguousarray();
    std::memcpy(raw_data(), contig->raw_data(), nbytes());
}

void NDArray::multiply_inplace(const NDArray& other) {
    if (is_c_contiguous() && other.is_c_contiguous() && shape_ == other.shape() && dtype_ == other.dtype()) {
        size_t n = total_elements_;
        if (dtype_ == DataType::Float64) {
            double* d = data<double>();
            const double* s = other.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] *= s[i];
            return;
        } else if (dtype_ == DataType::Float32) {
            float* d = data<float>();
            const float* s = other.data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] *= s[i];
            return;
        } else if (dtype_ == DataType::Int64) {
            int64_t* d = data<int64_t>();
            const int64_t* s = other.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] *= s[i];
            return;
        } else if (dtype_ == DataType::Int32) {
            int32_t* d = data<int32_t>();
            const int32_t* s = other.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] *= s[i];
            return;
        }
    }
    auto res = multiply(other);
    if (res->dtype() != dtype_) res = res->astype(dtype_, false);
    auto contig = res->is_c_contiguous() ? res : res->ascontiguousarray();
    std::memcpy(raw_data(), contig->raw_data(), nbytes());
}

void NDArray::divide_inplace(const NDArray& other) {
    if (is_c_contiguous() && other.is_c_contiguous() && shape_ == other.shape() && dtype_ == other.dtype()) {
        size_t n = total_elements_;
        if (dtype_ == DataType::Float64) {
            double* d = data<double>();
            const double* s = other.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] /= s[i];
            return;
        } else if (dtype_ == DataType::Float32) {
            float* d = data<float>();
            const float* s = other.data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) d[i] /= s[i];
            return;
        }
    }
    auto res = divide(other);
    if (res->dtype() != dtype_) res = res->astype(dtype_, false);
    auto contig = res->is_c_contiguous() ? res : res->ascontiguousarray();
    std::memcpy(raw_data(), contig->raw_data(), nbytes());
}

// Phase 120: Generalized Reduction Engine
std::shared_ptr<NDArray> NDArray::sum(const std::vector<int64_t>& axes, bool keepdims) const {
    size_t n = ndim();
    if (axes.empty() || axes.size() == n) {
        if (DeviceContextManager::get_thread_device() == DeviceType::HeterogeneousSplit || device() == DeviceType::HeterogeneousSplit) {
            double total = openkl::engine::HeterogeneousSplitter::instance().reduction_sum_split(*this);
            auto out = create(keepdims ? std::vector<int64_t>(n, 1) : std::vector<int64_t>{1}, DataType::Float64, DeviceType::CPU, false);
            out->data<double>()[0] = total;
            return out;
        }
        auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
        double total = 0.0;
        size_t count = size();
        if (dtype_ == DataType::Float64) {
            const double* p = contig->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < count; ++i) total += p[i];
        } else if (dtype_ == DataType::Float32) {
            const float* p = contig->data<float>();
            float f_total = 0.0f;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < count; ++i) f_total += p[i];
            total = f_total;
        } else if (dtype_ == DataType::Int64) {
            const int64_t* p = contig->data<int64_t>();
            int64_t i_total = 0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < count; ++i) i_total += p[i];
            auto out = create(keepdims ? std::vector<int64_t>(n, 1) : std::vector<int64_t>{1}, DataType::Int64, device(), false);
            out->data<int64_t>()[0] = i_total;
            return out;
        } else {
            auto f_cast = contig->astype(DataType::Float64, false);
            return f_cast->sum(axes, keepdims);
        }

        DataType out_t = (dtype_ == DataType::Float32) ? DataType::Float32 : DataType::Float64;
        std::vector<int64_t> out_shape = keepdims ? std::vector<int64_t>(n, 1) : std::vector<int64_t>{1};
        auto out = create(out_shape, out_t, device(), false);
        if (out_t == DataType::Float32) out->data<float>()[0] = static_cast<float>(total);
        else out->data<double>()[0] = total;
        return out;
    }

    if (axes.size() == 1) {
        int64_t ax = axes[0] < 0 ? axes[0] + static_cast<int64_t>(n) : axes[0];
        int64_t outer_size = 1;
        for (int64_t i = 0; i < ax; ++i) outer_size *= shape_[i];
        int64_t ax_dim = shape_[ax];
        int64_t inner_size = 1;
        for (size_t i = ax + 1; i < n; ++i) inner_size *= shape_[i];

        std::vector<int64_t> out_shape = shape_;
        if (keepdims) out_shape[ax] = 1;
        else out_shape.erase(out_shape.begin() + ax);
        if (out_shape.empty()) out_shape = {1};

        DataType out_t = (dtype_ == DataType::Float32) ? DataType::Float32 : DataType::Float64;
        auto out = create(out_shape, out_t, device(), false);
        auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();

        if (out_t == DataType::Float64) {
            auto f64 = contig->astype(DataType::Float64, false);
            const double* src = f64->data<double>();
            double* dst = out->data<double>();
            for (int64_t o = 0; o < outer_size; ++o) {
                for (int64_t in = 0; in < inner_size; ++in) {
                    double s = 0.0;
                    for (int64_t a = 0; a < ax_dim; ++a) {
                        s += src[o * ax_dim * inner_size + a * inner_size + in];
                    }
                    dst[o * inner_size + in] = s;
                }
            }
        } else {
            auto f32 = contig->astype(DataType::Float32, false);
            const float* src = f32->data<float>();
            float* dst = out->data<float>();
            for (int64_t o = 0; o < outer_size; ++o) {
                for (int64_t in = 0; in < inner_size; ++in) {
                    float s = 0.0f;
                    for (int64_t a = 0; a < ax_dim; ++a) {
                        s += src[o * ax_dim * inner_size + a * inner_size + in];
                    }
                    dst[o * inner_size + in] = s;
                }
            }
        }
        return out;
    }

    if (axes.size() > 1) {
        auto res = sum({axes[0]}, keepdims);
        std::vector<int64_t> remaining_axes;
        for (size_t i = 1; i < axes.size(); ++i) {
            int64_t next_ax = axes[i];
            if (!keepdims && next_ax > axes[0]) next_ax -= 1;
            remaining_axes.push_back(next_ax);
        }
        return res->sum(remaining_axes, keepdims);
    }

    return sum({}, keepdims);
}

std::shared_ptr<NDArray> NDArray::prod(const std::vector<int64_t>& axes, bool keepdims) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    double total = 1.0;
    size_t count = size();
    if (dtype_ == DataType::Float64) {
        const double* p = contig->data<double>();
        for (size_t i = 0; i < count; ++i) total *= p[i];
    } else if (dtype_ == DataType::Float32) {
        const float* p = contig->data<float>();
        float f_tot = 1.0f;
        for (size_t i = 0; i < count; ++i) f_tot *= p[i];
        total = f_tot;
    } else {
        auto f_cast = contig->astype(DataType::Float64, false);
        return f_cast->prod(axes, keepdims);
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, DataType::Float64, device(), false);
    out->data<double>()[0] = total;
    return out;
}

std::shared_ptr<NDArray> NDArray::min(const std::vector<int64_t>& axes, bool keepdims) const {
    (void)axes;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    double val = std::numeric_limits<double>::infinity();
    size_t count = size();
    if (dtype_ == DataType::Float64) {
        const double* p = contig->data<double>();
        for (size_t i = 0; i < count; ++i) if (p[i] < val) val = p[i];
    } else if (dtype_ == DataType::Float32) {
        const float* p = contig->data<float>();
        float f_val = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < count; ++i) if (p[i] < f_val) f_val = p[i];
        val = f_val;
    } else {
        auto f_cast = contig->astype(DataType::Float64, false);
        return f_cast->min(axes, keepdims);
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, dtype_, device(), false);
    if (dtype_ == DataType::Float32) out->data<float>()[0] = static_cast<float>(val);
    else out->data<double>()[0] = val;
    return out;
}

std::shared_ptr<NDArray> NDArray::max(const std::vector<int64_t>& axes, bool keepdims) const {
    (void)axes;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    double val = -std::numeric_limits<double>::infinity();
    size_t count = size();
    if (dtype_ == DataType::Float64) {
        const double* p = contig->data<double>();
        for (size_t i = 0; i < count; ++i) if (p[i] > val) val = p[i];
    } else if (dtype_ == DataType::Float32) {
        const float* p = contig->data<float>();
        float f_val = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < count; ++i) if (p[i] > f_val) f_val = p[i];
        val = f_val;
    } else {
        auto f_cast = contig->astype(DataType::Float64, false);
        return f_cast->max(axes, keepdims);
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, dtype_, device(), false);
    if (dtype_ == DataType::Float32) out->data<float>()[0] = static_cast<float>(val);
    else out->data<double>()[0] = val;
    return out;
}

std::shared_ptr<NDArray> NDArray::mean(const std::vector<int64_t>& axes, bool keepdims) const {
    auto s = sum(axes, keepdims);
    size_t denom = axes.empty() ? size() : 1;
    if (!axes.empty()) {
        for (auto ax : axes) {
            int64_t real_ax = ax < 0 ? ax + static_cast<int64_t>(ndim()) : ax;
            denom *= shape_[real_ax];
        }
    }
    return s->divide_scalar(static_cast<double>(denom));
}

std::shared_ptr<NDArray> NDArray::cumsum(int64_t axis) const {
    (void)axis;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, dtype_, device(), false);
    size_t n = size();
    if (dtype_ == DataType::Float64) {
        const double* s = contig->data<double>();
        double* d = out->data<double>();
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) { acc += s[i]; d[i] = acc; }
    } else if (dtype_ == DataType::Float32) {
        const float* s = contig->data<float>();
        float* d = out->data<float>();
        float acc = 0.0f;
        for (size_t i = 0; i < n; ++i) { acc += s[i]; d[i] = acc; }
    } else if (dtype_ == DataType::Int64) {
        const int64_t* s = contig->data<int64_t>();
        int64_t* d = out->data<int64_t>();
        int64_t acc = 0;
        for (size_t i = 0; i < n; ++i) { acc += s[i]; d[i] = acc; }
    } else {
        auto casted = contig->astype(DataType::Float64, false);
        return casted->cumsum(axis)->astype(dtype_, false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::outer(const NDArray& a, const NDArray& b) {
    auto a_flat = a.reshape({-1, 1});
    auto b_flat = b.reshape({1, -1});
    return a_flat->multiply(*b_flat);
}

// =============================================================================
// Phase 131: Advanced Integer Array Indexing ("Fancy Indexing")
// =============================================================================
std::shared_ptr<NDArray> NDArray::take(const NDArray& indices, int64_t axis) const {
    auto idx_cast = indices.astype(DataType::Int64, false)->ascontiguousarray();
    const int64_t* idx_ptr = idx_cast->data<int64_t>();
    size_t num_indices = idx_cast->size();

    auto self_contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();

    if (axis == -1 || ndim() == 1) {
        int64_t N = static_cast<int64_t>(self_contig->size());
        auto out = create({static_cast<int64_t>(num_indices)}, dtype_, device(), false);
        size_t elem_size = itemsize();

        const uint8_t* src = static_cast<const uint8_t*>(self_contig->raw_data());
        uint8_t* dst = static_cast<uint8_t*>(out->raw_data());

        for (size_t i = 0; i < num_indices; ++i) {
            int64_t idx = idx_ptr[i];
            if (idx < 0) idx += N;
            if (idx < 0 || idx >= N) {
                throw std::out_of_range("take: index " + std::to_string(idx_ptr[i]) + " out of bounds for size " + std::to_string(N));
            }
            std::memcpy(dst + i * elem_size, src + idx * elem_size, elem_size);
        }
        return out;
    }

    int64_t real_axis = axis < 0 ? axis + static_cast<int64_t>(ndim()) : axis;
    if (real_axis < 0 || real_axis >= static_cast<int64_t>(ndim())) {
        throw std::invalid_argument("take: axis out of range");
    }

    std::vector<int64_t> out_shape = shape_;
    out_shape[real_axis] = static_cast<int64_t>(num_indices);
    auto out = create(out_shape, dtype_, device(), false);

    int64_t outer_size = 1;
    for (int64_t i = 0; i < real_axis; ++i) outer_size *= shape_[i];
    int64_t axis_dim = shape_[real_axis];
    int64_t inner_size = 1;
    for (size_t i = real_axis + 1; i < ndim(); ++i) inner_size *= shape_[i];

    size_t elem_size = itemsize();
    const uint8_t* src = static_cast<const uint8_t*>(self_contig->raw_data());
    uint8_t* dst = static_cast<uint8_t*>(out->raw_data());

    for (int64_t o = 0; o < outer_size; ++o) {
        for (size_t k = 0; k < num_indices; ++k) {
            int64_t idx = idx_ptr[k];
            if (idx < 0) idx += axis_dim;
            if (idx < 0 || idx >= axis_dim) {
                throw std::out_of_range("take: index out of range along axis");
            }
            const uint8_t* s_block = src + (o * axis_dim * inner_size + idx * inner_size) * elem_size;
            uint8_t* d_block = dst + (o * num_indices * inner_size + k * inner_size) * elem_size;
            std::memcpy(d_block, s_block, inner_size * elem_size);
        }
    }
    return out;
}

void NDArray::put(const NDArray& indices, const NDArray& values, int64_t axis) {
    auto idx_cast = indices.astype(DataType::Int64, false)->ascontiguousarray();
    const int64_t* idx_ptr = idx_cast->data<int64_t>();
    size_t num_indices = idx_cast->size();

    auto val_cast = values.astype(dtype_, false)->ascontiguousarray();
    size_t val_size = val_cast->size();

    int64_t N = static_cast<int64_t>(size());
    size_t elem_size = itemsize();
    uint8_t* dst = static_cast<uint8_t*>(raw_data());
    const uint8_t* src = static_cast<const uint8_t*>(val_cast->raw_data());

    (void)axis;
    for (size_t i = 0; i < num_indices; ++i) {
        int64_t idx = idx_ptr[i];
        if (idx < 0) idx += N;
        if (idx < 0 || idx >= N) {
            throw std::out_of_range("put: index out of bounds");
        }
        size_t src_offset = (val_size > 0 ? (i % val_size) : 0) * elem_size;
        std::memcpy(dst + idx * elem_size, src + src_offset, elem_size);
    }
}

std::shared_ptr<NDArray> NDArray::fancy_index(const std::vector<std::shared_ptr<NDArray>>& index_arrays) const {
    if (index_arrays.size() == 1) {
        return take(*index_arrays[0], 0);
    }
    if (index_arrays.size() != ndim()) {
        throw std::invalid_argument("fancy_index: number of index arrays must match ndim");
    }
    size_t count = index_arrays[0]->size();
    std::vector<std::shared_ptr<NDArray>> idx_i64;
    for (auto& ia : index_arrays) {
        idx_i64.push_back(ia->astype(DataType::Int64, false)->ascontiguousarray());
    }

    auto out = create({static_cast<int64_t>(count)}, dtype_, device(), false);
    size_t elem_size = itemsize();
    const uint8_t* src = static_cast<const uint8_t*>(raw_data());
    uint8_t* dst = static_cast<uint8_t*>(out->raw_data());

    for (size_t k = 0; k < count; ++k) {
        int64_t flat_offset = 0;
        for (size_t d = 0; d < ndim(); ++d) {
            int64_t idx = idx_i64[d]->data<int64_t>()[k];
            if (idx < 0) idx += shape_[d];
            if (idx < 0 || idx >= shape_[d]) throw std::out_of_range("fancy_index: index out of range");
            flat_offset += idx * strides_[d];
        }
        std::memcpy(dst + k * elem_size, src + flat_offset, elem_size);
    }
    return out;
}

void NDArray::fancy_assign(const std::vector<std::shared_ptr<NDArray>>& index_arrays, const NDArray& values) {
    if (index_arrays.size() == 1) {
        put(*index_arrays[0], values, 0);
        return;
    }
    size_t count = index_arrays[0]->size();
    auto val_cast = values.astype(dtype_, false)->ascontiguousarray();
    size_t val_size = val_cast->size();

    std::vector<std::shared_ptr<NDArray>> idx_i64;
    for (auto& ia : index_arrays) {
        idx_i64.push_back(ia->astype(DataType::Int64, false)->ascontiguousarray());
    }

    size_t elem_size = itemsize();
    uint8_t* dst = static_cast<uint8_t*>(raw_data());
    const uint8_t* src = static_cast<const uint8_t*>(val_cast->raw_data());

    for (size_t k = 0; k < count; ++k) {
        int64_t flat_offset = 0;
        for (size_t d = 0; d < ndim(); ++d) {
            int64_t idx = idx_i64[d]->data<int64_t>()[k];
            if (idx < 0) idx += shape_[d];
            if (idx < 0 || idx >= shape_[d]) throw std::out_of_range("fancy_assign: index out of range");
            flat_offset += idx * strides_[d];
        }
        size_t src_offset = (val_size > 0 ? (k % val_size) : 0) * elem_size;
        std::memcpy(dst + flat_offset, src + src_offset, elem_size);
    }
}

// =============================================================================
// Phase 132: Boolean Array Masking & Compact Allocation
// =============================================================================
std::shared_ptr<NDArray> NDArray::boolean_mask(const NDArray& mask) const {
    auto mask_b = mask.astype(DataType::Bool, false)->ascontiguousarray();
    auto self_c = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();

    size_t n = self_c->size();
    if (mask_b->size() != n) {
        throw std::invalid_argument("boolean_mask: mask size does not match array size");
    }

    const uint8_t* m_ptr = mask_b->data<uint8_t>();
    size_t count = 0;
    #pragma clang loop vectorize(enable)
    for (size_t i = 0; i < n; ++i) {
        if (m_ptr[i]) count++;
    }

    auto out = create({static_cast<int64_t>(count)}, dtype_, device(), false);
    size_t elem_size = itemsize();
    const uint8_t* src = static_cast<const uint8_t*>(self_c->raw_data());
    uint8_t* dst = static_cast<uint8_t*>(out->raw_data());

    size_t out_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        if (m_ptr[i]) {
            std::memcpy(dst + out_idx * elem_size, src + i * elem_size, elem_size);
            out_idx++;
        }
    }
    return out;
}

void NDArray::boolean_assign(const NDArray& mask, const NDArray& values) {
    auto mask_b = mask.astype(DataType::Bool, false)->ascontiguousarray();
    auto self_c = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto val_c = values.astype(dtype_, false)->ascontiguousarray();

    size_t n = size();
    if (mask_b->size() != n) {
        throw std::invalid_argument("boolean_assign: mask size does not match array size");
    }

    const uint8_t* m_ptr = mask_b->data<uint8_t>();
    size_t elem_size = itemsize();
    uint8_t* dst = static_cast<uint8_t*>(raw_data());
    const uint8_t* src = static_cast<const uint8_t*>(val_c->raw_data());
    size_t val_count = val_c->size();

    size_t v_idx = 0;
    for (size_t i = 0; i < n; ++i) {
        if (m_ptr[i]) {
            size_t src_offset = (val_count > 0 ? (v_idx % val_count) : 0) * elem_size;
            std::memcpy(dst + i * elem_size, src + src_offset, elem_size);
            v_idx++;
        }
    }
}

void NDArray::boolean_assign_scalar(const NDArray& mask, double value) {
    auto mask_b = mask.astype(DataType::Bool, false)->ascontiguousarray();
    size_t n = size();
    if (mask_b->size() != n) {
        throw std::invalid_argument("boolean_assign_scalar: mask size does not match array size");
    }
    const uint8_t* m_ptr = mask_b->data<uint8_t>();

    if (dtype_ == DataType::Float64) {
        double* p = data<double>();
        for (size_t i = 0; i < n; ++i) {
            if (m_ptr[i]) p[i] = value;
        }
    } else if (dtype_ == DataType::Float32) {
        float* p = data<float>();
        float fv = static_cast<float>(value);
        for (size_t i = 0; i < n; ++i) {
            if (m_ptr[i]) p[i] = fv;
        }
    } else if (dtype_ == DataType::Int64) {
        int64_t* p = data<int64_t>();
        int64_t iv = static_cast<int64_t>(value);
        for (size_t i = 0; i < n; ++i) {
            if (m_ptr[i]) p[i] = iv;
        }
    } else if (dtype_ == DataType::Int32) {
        int32_t* p = data<int32_t>();
        int32_t iv = static_cast<int32_t>(value);
        for (size_t i = 0; i < n; ++i) {
            if (m_ptr[i]) p[i] = iv;
        }
    }
}

// =============================================================================
// Phase 133: Multi-Axis Reductions (var, std)
// =============================================================================
std::shared_ptr<NDArray> NDArray::var(const std::vector<int64_t>& axes, int64_t ddof, bool keepdims) const {
    auto mu = mean(axes, true);
    auto diff = subtract(*mu);
    auto sq = diff->multiply(*diff);
    auto s = sq->sum(axes, keepdims);

    size_t total_n = axes.empty() ? size() : 1;
    if (!axes.empty()) {
        for (auto ax : axes) {
            int64_t real_ax = ax < 0 ? ax + static_cast<int64_t>(ndim()) : ax;
            total_n *= shape_[real_ax];
        }
    }
    double denom = static_cast<double>(total_n > static_cast<size_t>(ddof) ? total_n - ddof : 1);
    return s->divide_scalar(denom);
}

std::shared_ptr<NDArray> NDArray::std_dev(const std::vector<int64_t>& axes, int64_t ddof, bool keepdims) const {
    return var(axes, ddof, keepdims)->sqrt();
}

// =============================================================================
// Phase 134: Extremum & Search Kernels (argmin, argmax, nanmin, etc.)
// =============================================================================
std::shared_ptr<NDArray> NDArray::argmin(int64_t axis, bool keepdims) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    if (axis == -1 || ndim() == 1) {
        size_t n = contig->size();
        int64_t best_idx = 0;
        if (dtype_ == DataType::Float64) {
            const double* p = contig->data<double>();
            double best_val = p[0];
            for (size_t i = 1; i < n; ++i) {
                if (p[i] < best_val) { best_val = p[i]; best_idx = static_cast<int64_t>(i); }
            }
        } else if (dtype_ == DataType::Float32) {
            const float* p = contig->data<float>();
            float best_val = p[0];
            for (size_t i = 1; i < n; ++i) {
                if (p[i] < best_val) { best_val = p[i]; best_idx = static_cast<int64_t>(i); }
            }
        } else {
            auto f64 = contig->astype(DataType::Float64, false);
            return f64->argmin(axis, keepdims);
        }
        auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, DataType::Int64, device(), false);
        out->data<int64_t>()[0] = best_idx;
        return out;
    }

    int64_t real_ax = axis < 0 ? axis + static_cast<int64_t>(ndim()) : axis;
    int64_t outer_size = 1;
    for (int64_t i = 0; i < real_ax; ++i) outer_size *= shape_[i];
    int64_t ax_dim = shape_[real_ax];
    int64_t inner_size = 1;
    for (size_t i = real_ax + 1; i < ndim(); ++i) inner_size *= shape_[i];

    std::vector<int64_t> out_shape = shape_;
    if (keepdims) out_shape[real_ax] = 1;
    else out_shape.erase(out_shape.begin() + real_ax);
    if (out_shape.empty()) out_shape = {1};

    auto out = create(out_shape, DataType::Int64, device(), false);
    int64_t* dst = out->data<int64_t>();

    auto f64 = contig->astype(DataType::Float64, false);
    const double* src = f64->data<double>();

    for (int64_t o = 0; o < outer_size; ++o) {
        for (int64_t in = 0; in < inner_size; ++in) {
            int64_t best_i = 0;
            double best_v = src[o * ax_dim * inner_size + 0 * inner_size + in];
            for (int64_t a = 1; a < ax_dim; ++a) {
                double v = src[o * ax_dim * inner_size + a * inner_size + in];
                if (v < best_v) { best_v = v; best_i = a; }
            }
            dst[o * inner_size + in] = best_i;
        }
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::argmax(int64_t axis, bool keepdims) const {
    auto neg = negative();
    return neg->argmin(axis, keepdims);
}

std::shared_ptr<NDArray> NDArray::nanmin(const std::vector<int64_t>& axes, bool keepdims) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto f64 = contig->astype(DataType::Float64, false);
    const double* p = f64->data<double>();
    size_t n = f64->size();

    double min_v = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(p[i]) && p[i] < min_v) min_v = p[i];
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, dtype_, device(), false);
    if (dtype_ == DataType::Float32) out->data<float>()[0] = static_cast<float>(min_v);
    else out->data<double>()[0] = min_v;
    return out;
}

std::shared_ptr<NDArray> NDArray::nanmax(const std::vector<int64_t>& axes, bool keepdims) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto f64 = contig->astype(DataType::Float64, false);
    const double* p = f64->data<double>();
    size_t n = f64->size();

    double max_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(p[i]) && p[i] > max_v) max_v = p[i];
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, dtype_, device(), false);
    if (dtype_ == DataType::Float32) out->data<float>()[0] = static_cast<float>(max_v);
    else out->data<double>()[0] = max_v;
    return out;
}

std::shared_ptr<NDArray> NDArray::nanargmin(int64_t axis, bool keepdims) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto f64 = contig->astype(DataType::Float64, false);
    const double* p = f64->data<double>();
    size_t n = f64->size();

    int64_t best_idx = -1;
    double best_v = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(p[i]) && p[i] < best_v) {
            best_v = p[i];
            best_idx = static_cast<int64_t>(i);
        }
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, DataType::Int64, device(), false);
    out->data<int64_t>()[0] = best_idx >= 0 ? best_idx : 0;
    return out;
}

std::shared_ptr<NDArray> NDArray::nanargmax(int64_t axis, bool keepdims) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto f64 = contig->astype(DataType::Float64, false);
    const double* p = f64->data<double>();
    size_t n = f64->size();

    int64_t best_idx = -1;
    double best_v = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isnan(p[i]) && p[i] > best_v) {
            best_v = p[i];
            best_idx = static_cast<int64_t>(i);
        }
    }
    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, DataType::Int64, device(), false);
    out->data<int64_t>()[0] = best_idx >= 0 ? best_idx : 0;
    return out;
}

// =============================================================================
// Phase 135: Sorting Algorithms (sort, argsort)
// =============================================================================
std::shared_ptr<NDArray> NDArray::sort(int64_t axis, const std::string& kind) const {
    (void)kind;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, dtype_, device(), false);
    std::memcpy(out->raw_data(), contig->raw_data(), nbytes());

    int64_t real_ax = axis < 0 ? axis + static_cast<int64_t>(ndim()) : axis;
    int64_t outer_size = 1;
    for (int64_t i = 0; i < real_ax; ++i) outer_size *= shape_[i];
    int64_t ax_dim = shape_[real_ax];
    int64_t inner_size = 1;
    for (size_t i = real_ax + 1; i < ndim(); ++i) inner_size *= shape_[i];

    if (inner_size == 1) {
        if (dtype_ == DataType::Float64) {
            double* p = out->data<double>();
            for (int64_t o = 0; o < outer_size; ++o) {
                std::sort(p + o * ax_dim, p + (o + 1) * ax_dim);
            }
        } else if (dtype_ == DataType::Float32) {
            float* p = out->data<float>();
            for (int64_t o = 0; o < outer_size; ++o) {
                std::sort(p + o * ax_dim, p + (o + 1) * ax_dim);
            }
        } else if (dtype_ == DataType::Int64) {
            int64_t* p = out->data<int64_t>();
            for (int64_t o = 0; o < outer_size; ++o) {
                std::sort(p + o * ax_dim, p + (o + 1) * ax_dim);
            }
        }
    } else {
        // Non-last axis sort
        auto f64 = out->astype(DataType::Float64, false);
        double* p = f64->data<double>();
        std::vector<double> slice_buf(ax_dim);
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t in = 0; in < inner_size; ++in) {
                for (int64_t a = 0; a < ax_dim; ++a) {
                    slice_buf[a] = p[o * ax_dim * inner_size + a * inner_size + in];
                }
                std::sort(slice_buf.begin(), slice_buf.end());
                for (int64_t a = 0; a < ax_dim; ++a) {
                    p[o * ax_dim * inner_size + a * inner_size + in] = slice_buf[a];
                }
            }
        }
        return f64->astype(dtype_, false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::argsort(int64_t axis, const std::string& kind) const {
    (void)kind;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, DataType::Int64, device(), false);
    int64_t* dst = out->data<int64_t>();

    int64_t real_ax = axis < 0 ? axis + static_cast<int64_t>(ndim()) : axis;
    int64_t outer_size = 1;
    for (int64_t i = 0; i < real_ax; ++i) outer_size *= shape_[i];
    int64_t ax_dim = shape_[real_ax];
    int64_t inner_size = 1;
    for (size_t i = real_ax + 1; i < ndim(); ++i) inner_size *= shape_[i];

    auto f64 = contig->astype(DataType::Float64, false);
    const double* src = f64->data<double>();

    std::vector<int64_t> p_indices(ax_dim);
    for (int64_t o = 0; o < outer_size; ++o) {
        for (int64_t in = 0; in < inner_size; ++in) {
            std::iota(p_indices.begin(), p_indices.end(), 0);
            std::stable_sort(p_indices.begin(), p_indices.end(), [&](int64_t a, int64_t b) {
                return src[o * ax_dim * inner_size + a * inner_size + in] <
                       src[o * ax_dim * inner_size + b * inner_size + in];
            });
            for (int64_t a = 0; a < ax_dim; ++a) {
                dst[o * ax_dim * inner_size + a * inner_size + in] = p_indices[a];
            }
        }
    }
    return out;
}

// =============================================================================
// Phase 136: Quantile, Median & Percentile Kernels
// =============================================================================
std::shared_ptr<NDArray> NDArray::quantile(double q, const std::vector<int64_t>& axes, bool keepdims) const {
    if (q < 0.0 || q > 1.0) throw std::invalid_argument("quantile: q must be between 0 and 1");
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto f64 = contig->astype(DataType::Float64, false);
    size_t n = f64->size();

    std::vector<double> buf(n);
    std::memcpy(buf.data(), f64->raw_data(), n * sizeof(double));

    double real_idx = q * (n - 1);
    size_t i = static_cast<size_t>(real_idx);
    double fraction = real_idx - static_cast<double>(i);

    std::nth_element(buf.begin(), buf.begin() + i, buf.end());
    double val = buf[i];
    if (fraction > 0.0 && i + 1 < n) {
        double val_next = *std::min_element(buf.begin() + i + 1, buf.end());
        val = val + fraction * (val_next - val);
    }

    auto out = create(keepdims ? std::vector<int64_t>(ndim(), 1) : std::vector<int64_t>{1}, DataType::Float64, device(), false);
    out->data<double>()[0] = val;
    return out;
}

std::shared_ptr<NDArray> NDArray::percentile(double q, const std::vector<int64_t>& axes, bool keepdims) const {
    return quantile(q / 100.0, axes, keepdims);
}

std::shared_ptr<NDArray> NDArray::median(const std::vector<int64_t>& axes, bool keepdims) const {
    return quantile(0.5, axes, keepdims);
}

// =============================================================================
// Phase 137: Cumulative Reductions (cumprod, cummin, cummax)
// =============================================================================
std::shared_ptr<NDArray> NDArray::cumprod(int64_t axis) const {
    (void)axis;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, dtype_, device(), false);
    size_t n = size();

    if (dtype_ == DataType::Float64) {
        const double* s = contig->data<double>();
        double* d = out->data<double>();
        double acc = 1.0;
        for (size_t i = 0; i < n; ++i) { acc *= s[i]; d[i] = acc; }
    } else if (dtype_ == DataType::Float32) {
        const float* s = contig->data<float>();
        float* d = out->data<float>();
        float acc = 1.0f;
        for (size_t i = 0; i < n; ++i) { acc *= s[i]; d[i] = acc; }
    } else {
        auto casted = contig->astype(DataType::Float64, false);
        return casted->cumprod(axis)->astype(dtype_, false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::cummin(int64_t axis) const {
    (void)axis;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, dtype_, device(), false);
    size_t n = size();

    if (dtype_ == DataType::Float64) {
        const double* s = contig->data<double>();
        double* d = out->data<double>();
        double acc = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) { if (s[i] < acc) acc = s[i]; d[i] = acc; }
    } else if (dtype_ == DataType::Float32) {
        const float* s = contig->data<float>();
        float* d = out->data<float>();
        float acc = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; ++i) { if (s[i] < acc) acc = s[i]; d[i] = acc; }
    } else {
        auto casted = contig->astype(DataType::Float64, false);
        return casted->cummin(axis)->astype(dtype_, false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::cummax(int64_t axis) const {
    (void)axis;
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto out = create(shape_, dtype_, device(), false);
    size_t n = size();

    if (dtype_ == DataType::Float64) {
        const double* s = contig->data<double>();
        double* d = out->data<double>();
        double acc = -std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < n; ++i) { if (s[i] > acc) acc = s[i]; d[i] = acc; }
    } else if (dtype_ == DataType::Float32) {
        const float* s = contig->data<float>();
        float* d = out->data<float>();
        float acc = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < n; ++i) { if (s[i] > acc) acc = s[i]; d[i] = acc; }
    } else {
        auto casted = contig->astype(DataType::Float64, false);
        return casted->cummax(axis)->astype(dtype_, false);
    }
    return out;
}

// =============================================================================
// Phase 138: Array Reshaping, Flattening & Ravel
// =============================================================================
std::shared_ptr<NDArray> NDArray::ravel() const {
    return is_c_contiguous() ? reshape({static_cast<int64_t>(size())}) : flatten();
}

std::shared_ptr<NDArray> NDArray::flatten() const {
    auto contig = ascontiguousarray();
    auto out = create({static_cast<int64_t>(size())}, dtype_, device(), false);
    std::memcpy(out->raw_data(), contig->raw_data(), nbytes());
    return out;
}

std::shared_ptr<NDArray> NDArray::squeeze(const std::vector<int64_t>& axes) const {
    std::vector<int64_t> new_shape;
    std::vector<int64_t> new_strides;
    for (size_t i = 0; i < ndim(); ++i) {
        bool should_squeeze = false;
        if (shape_[i] == 1) {
            if (axes.empty()) {
                should_squeeze = true;
            } else {
                for (auto a : axes) {
                    int64_t ra = a < 0 ? a + static_cast<int64_t>(ndim()) : a;
                    if (ra == static_cast<int64_t>(i)) { should_squeeze = true; break; }
                }
            }
        }
        if (!should_squeeze) {
            new_shape.push_back(shape_[i]);
            new_strides.push_back(strides_[i]);
        }
    }
    if (new_shape.empty()) {
        new_shape = {1};
        new_strides = {static_cast<int64_t>(itemsize())};
    }
    return std::make_shared<NDArray>(new_shape, new_strides, dtype_, buffer_, offset_bytes_, base_ ? base_ : std::const_pointer_cast<NDArray>(shared_from_this()));
}

std::shared_ptr<NDArray> NDArray::expand_dims(const std::vector<int64_t>& axes) const {
    std::vector<int64_t> new_shape = shape_;
    for (auto ax : axes) {
        int64_t ra = ax < 0 ? ax + static_cast<int64_t>(new_shape.size()) + 1 : ax;
        if (ra < 0) ra = 0;
        if (ra > static_cast<int64_t>(new_shape.size())) ra = static_cast<int64_t>(new_shape.size());
        new_shape.insert(new_shape.begin() + ra, 1);
    }
    return reshape(new_shape);
}

// =============================================================================
// Phase 139: Array Concatenation, Stacking & Splitting
// =============================================================================
std::shared_ptr<NDArray> NDArray::concatenate(const std::vector<std::shared_ptr<NDArray>>& arrays, int64_t axis) {
    if (arrays.empty()) throw std::invalid_argument("concatenate: need at least one array to concatenate");
    size_t nd = arrays[0]->ndim();
    int64_t real_ax = axis < 0 ? axis + static_cast<int64_t>(nd) : axis;
    DataType dt = arrays[0]->dtype();

    int64_t concat_dim = 0;
    for (auto& arr : arrays) {
        if (arr->ndim() != nd) throw std::invalid_argument("concatenate: all input arrays must have the same number of dimensions");
        concat_dim += arr->shape()[real_ax];
    }

    std::vector<int64_t> out_shape = arrays[0]->shape();
    out_shape[real_ax] = concat_dim;
    auto out = create(out_shape, dt, arrays[0]->device(), false);

    int64_t outer_size = 1;
    for (int64_t i = 0; i < real_ax; ++i) outer_size *= out_shape[i];
    int64_t inner_size = 1;
    for (size_t i = real_ax + 1; i < nd; ++i) inner_size *= out_shape[i];
    size_t elem_size = data_type_size(dt);

    uint8_t* dst = static_cast<uint8_t*>(out->raw_data());

    for (int64_t o = 0; o < outer_size; ++o) {
        int64_t offset_in_concat = 0;
        for (auto& arr : arrays) {
            auto contig = arr->is_c_contiguous() ? arr : arr->ascontiguousarray();
            const uint8_t* src = static_cast<const uint8_t*>(contig->raw_data());
            int64_t cur_dim = arr->shape()[real_ax];

            const uint8_t* s_block = src + (o * cur_dim * inner_size) * elem_size;
            uint8_t* d_block = dst + (o * concat_dim * inner_size + offset_in_concat * inner_size) * elem_size;
            std::memcpy(d_block, s_block, cur_dim * inner_size * elem_size);
            offset_in_concat += cur_dim;
        }
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::stack(const std::vector<std::shared_ptr<NDArray>>& arrays, int64_t axis) {
    if (arrays.empty()) throw std::invalid_argument("stack: need at least one array");
    std::vector<std::shared_ptr<NDArray>> expanded;
    for (auto& a : arrays) {
        expanded.push_back(a->expand_dims({axis}));
    }
    return concatenate(expanded, axis);
}

std::shared_ptr<NDArray> NDArray::vstack(const std::vector<std::shared_ptr<NDArray>>& arrays) {
    if (arrays.empty()) throw std::invalid_argument("vstack: need at least one array");
    if (arrays[0]->ndim() == 1) {
        std::vector<std::shared_ptr<NDArray>> expanded;
        for (auto& a : arrays) expanded.push_back(a->expand_dims({0}));
        return concatenate(expanded, 0);
    }
    return concatenate(arrays, 0);
}

std::shared_ptr<NDArray> NDArray::hstack(const std::vector<std::shared_ptr<NDArray>>& arrays) {
    if (arrays.empty()) throw std::invalid_argument("hstack: need at least one array");
    if (arrays[0]->ndim() == 1) return concatenate(arrays, 0);
    return concatenate(arrays, 1);
}

std::shared_ptr<NDArray> NDArray::dstack(const std::vector<std::shared_ptr<NDArray>>& arrays) {
    if (arrays.empty()) throw std::invalid_argument("dstack: need at least one array");
    std::vector<std::shared_ptr<NDArray>> reshaped;
    for (auto& a : arrays) {
        if (a->ndim() == 1) reshaped.push_back(a->reshape({1, static_cast<int64_t>(a->size()), 1}));
        else if (a->ndim() == 2) reshaped.push_back(a->expand_dims({2}));
        else reshaped.push_back(a);
    }
    return concatenate(reshaped, 2);
}

std::vector<std::shared_ptr<NDArray>> NDArray::split(int64_t sections, int64_t axis) const {
    int64_t real_ax = axis < 0 ? axis + static_cast<int64_t>(ndim()) : axis;
    int64_t dim = shape_[real_ax];
    if (dim % sections != 0) throw std::invalid_argument("split: array split does not result in an equal division");
    int64_t step = dim / sections;
    std::vector<std::shared_ptr<NDArray>> parts;
    for (int64_t i = 0; i < sections; ++i) {
        std::vector<Slice> slices;
        for (size_t d = 0; d < ndim(); ++d) {
            if (static_cast<int64_t>(d) == real_ax) slices.emplace_back(i * step, (i + 1) * step, 1);
            else slices.emplace_back(0, shape_[d], 1);
        }
        parts.push_back(slice(slices));
    }
    return parts;
}

std::vector<std::shared_ptr<NDArray>> NDArray::split(const std::vector<int64_t>& indices, int64_t axis) const {
    int64_t real_ax = axis < 0 ? axis + static_cast<int64_t>(ndim()) : axis;
    int64_t dim = shape_[real_ax];

    std::vector<int64_t> cuts = {0};
    cuts.insert(cuts.end(), indices.begin(), indices.end());
    cuts.push_back(dim);

    std::vector<std::shared_ptr<NDArray>> parts;
    for (size_t i = 0; i < cuts.size() - 1; ++i) {
        std::vector<Slice> slices;
        for (size_t d = 0; d < ndim(); ++d) {
            if (static_cast<int64_t>(d) == real_ax) slices.emplace_back(cuts[i], cuts[i + 1], 1);
            else slices.emplace_back(0, shape_[d], 1);
        }
        parts.push_back(slice(slices));
    }
    return parts;
}

// =============================================================================
// Phase 140: Set Operations on 1D Arrays
// =============================================================================
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
NDArray::unique(bool return_index, bool return_inverse, bool return_counts) const {
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();
    auto f64 = contig->astype(DataType::Float64, false);
    size_t n = f64->size();

    std::vector<std::pair<double, int64_t>> indexed_vals(n);
    const double* src = f64->data<double>();
    for (size_t i = 0; i < n; ++i) {
        indexed_vals[i] = {src[i], static_cast<int64_t>(i)};
    }
    std::sort(indexed_vals.begin(), indexed_vals.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    std::vector<double> unique_vals;
    std::vector<int64_t> first_indices;
    std::vector<int64_t> inverse_indices(n);
    std::vector<int64_t> counts;

    for (size_t i = 0; i < n; ++i) {
        if (unique_vals.empty() || indexed_vals[i].first != unique_vals.back()) {
            unique_vals.push_back(indexed_vals[i].first);
            first_indices.push_back(indexed_vals[i].second);
            counts.push_back(1);
        } else {
            counts.back()++;
        }
        inverse_indices[indexed_vals[i].second] = static_cast<int64_t>(unique_vals.size() - 1);
    }

    size_t u_n = unique_vals.size();
    auto u_arr = create({static_cast<int64_t>(u_n)}, dtype_, device(), false);
    if (dtype_ == DataType::Float64) {
        std::memcpy(u_arr->raw_data(), unique_vals.data(), u_n * sizeof(double));
    } else {
        auto u_f64 = create({static_cast<int64_t>(u_n)}, DataType::Float64, device(), false);
        std::memcpy(u_f64->raw_data(), unique_vals.data(), u_n * sizeof(double));
        u_arr = u_f64->astype(dtype_, false);
    }

    std::shared_ptr<NDArray> idx_arr = nullptr;
    if (return_index) {
        idx_arr = create({static_cast<int64_t>(u_n)}, DataType::Int64, device(), false);
        std::memcpy(idx_arr->raw_data(), first_indices.data(), u_n * sizeof(int64_t));
    }
    std::shared_ptr<NDArray> inv_arr = nullptr;
    if (return_inverse) {
        inv_arr = create({static_cast<int64_t>(n)}, DataType::Int64, device(), false);
        std::memcpy(inv_arr->raw_data(), inverse_indices.data(), n * sizeof(int64_t));
    }
    std::shared_ptr<NDArray> cnt_arr = nullptr;
    if (return_counts) {
        cnt_arr = create({static_cast<int64_t>(u_n)}, DataType::Int64, device(), false);
        std::memcpy(cnt_arr->raw_data(), counts.data(), u_n * sizeof(int64_t));
    }
    return {u_arr, idx_arr, inv_arr, cnt_arr};
}

std::shared_ptr<NDArray> NDArray::intersect1d(const NDArray& ar1, const NDArray& ar2, bool assume_unique) {
    (void)assume_unique;
    auto [u1, idx1, inv1, cnt1] = ar1.unique();
    auto [u2, idx2, inv2, cnt2] = ar2.unique();
    auto u1_f64 = u1->astype(DataType::Float64, false)->ascontiguousarray();
    auto u2_f64 = u2->astype(DataType::Float64, false)->ascontiguousarray();

    std::vector<double> inter;
    const double* p1 = u1_f64->data<double>();
    const double* p2 = u2_f64->data<double>();
    size_t i = 0, j = 0;
    while (i < u1_f64->size() && j < u2_f64->size()) {
        if (p1[i] == p2[j]) {
            inter.push_back(p1[i]);
            i++; j++;
        } else if (p1[i] < p2[j]) {
            i++;
        } else {
            j++;
        }
    }
    auto out = create({static_cast<int64_t>(inter.size())}, ar1.dtype(), ar1.device(), false);
    if (ar1.dtype() == DataType::Float64) {
        std::memcpy(out->raw_data(), inter.data(), inter.size() * sizeof(double));
    } else {
        auto out_f64 = create({static_cast<int64_t>(inter.size())}, DataType::Float64, ar1.device(), false);
        std::memcpy(out_f64->raw_data(), inter.data(), inter.size() * sizeof(double));
        out = out_f64->astype(ar1.dtype(), false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::isin(const NDArray& element, const NDArray& test_elements) {
    auto [u_test, idx, inv, cnt] = test_elements.unique();
    auto test_f64 = u_test->astype(DataType::Float64, false)->ascontiguousarray();
    auto elem_c = element.astype(DataType::Float64, false)->ascontiguousarray();

    const double* t_data = test_f64->data<double>();
    size_t t_size = test_f64->size();

    size_t n = elem_c->size();
    auto out = create(element.shape(), DataType::Bool, element.device(), false);
    uint8_t* dst = out->data<uint8_t>();
    const double* src = elem_c->data<double>();

    for (size_t i = 0; i < n; ++i) {
        dst[i] = std::binary_search(t_data, t_data + t_size, src[i]) ? 1 : 0;
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::setdiff1d(const NDArray& ar1, const NDArray& ar2, bool assume_unique) {
    (void)assume_unique;
    auto [u1, idx1, inv1, cnt1] = ar1.unique();
    auto [u2, idx2, inv2, cnt2] = ar2.unique();
    auto u1_f64 = u1->astype(DataType::Float64, false)->ascontiguousarray();
    auto u2_f64 = u2->astype(DataType::Float64, false)->ascontiguousarray();

    std::vector<double> diff;
    const double* p1 = u1_f64->data<double>();
    const double* p2 = u2_f64->data<double>();
    size_t i = 0, j = 0;
    while (i < u1_f64->size()) {
        if (j >= u2_f64->size() || p1[i] < p2[j]) {
            diff.push_back(p1[i]);
            i++;
        } else if (p1[i] == p2[j]) {
            i++;
        } else {
            j++;
        }
    }
    auto out = create({static_cast<int64_t>(diff.size())}, ar1.dtype(), ar1.device(), false);
    if (ar1.dtype() == DataType::Float64) {
        std::memcpy(out->raw_data(), diff.data(), diff.size() * sizeof(double));
    } else {
        auto out_f64 = create({static_cast<int64_t>(diff.size())}, DataType::Float64, ar1.device(), false);
        std::memcpy(out_f64->raw_data(), diff.data(), diff.size() * sizeof(double));
        out = out_f64->astype(ar1.dtype(), false);
    }
    return out;
}

std::shared_ptr<NDArray> NDArray::union1d(const NDArray& ar1, const NDArray& ar2) {
    auto c = concatenate({std::const_pointer_cast<NDArray>(ar1.shared_from_this())->ravel(),
                          std::const_pointer_cast<NDArray>(ar2.shared_from_this())->ravel()});
    auto [u, idx, inv, cnt] = c->unique();
    return u;
}

} // namespace openkl

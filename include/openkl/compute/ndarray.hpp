#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/buffer.hpp"
#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <sstream>

namespace openkl {

struct Slice {
    int64_t start = 0;
    int64_t stop = 0;
    int64_t step = 1;
    bool is_index = false; // true if scalar integer index, false if range slice

    Slice() = default;
    Slice(int64_t st, int64_t sp, int64_t sk = 1, bool idx = false)
        : start(st), stop(sp), step(sk), is_index(idx) {}
};

class NDArray : public std::enable_shared_from_this<NDArray> {
public:
    NDArray(const std::vector<int64_t>& shape,
            const std::vector<int64_t>& strides,
            DataType dtype,
            std::shared_ptr<Buffer> buffer,
            size_t offset_bytes = 0,
            std::shared_ptr<NDArray> base = nullptr);

    NDArray(std::vector<int64_t>&& shape,
            std::vector<int64_t>&& strides,
            DataType dtype,
            std::shared_ptr<Buffer> buffer,
            size_t offset_bytes = 0,
            std::shared_ptr<NDArray> base = nullptr);

    ~NDArray() = default;

    // Factory methods
    static std::shared_ptr<NDArray> create(const std::vector<int64_t>& shape,
                                           DataType dtype = DataType::Float64,
                                           DeviceType device = DeviceType::CPU,
                                           bool fortran_order = false);

    static std::shared_ptr<NDArray> zeros(const std::vector<int64_t>& shape,
                                          DataType dtype = DataType::Float64,
                                          DeviceType device = DeviceType::CPU,
                                          bool fortran_order = false);

    static std::shared_ptr<NDArray> ones(const std::vector<int64_t>& shape,
                                         DataType dtype = DataType::Float64,
                                         DeviceType device = DeviceType::CPU,
                                         bool fortran_order = false);

    static std::shared_ptr<NDArray> from_raw_data(const void* src,
                                                  const std::vector<int64_t>& shape,
                                                  DataType dtype,
                                                  DeviceType device = DeviceType::CPU,
                                                  bool copy = true);

    static std::shared_ptr<NDArray> from_buffer(std::shared_ptr<Buffer> buffer,
                                                const std::vector<int64_t>& shape,
                                                const std::vector<int64_t>& strides,
                                                size_t offset_bytes,
                                                DataType dtype,
                                                std::shared_ptr<NDArray> base = nullptr);

    // Properties
    size_t ndim() const noexcept { return shape_.size(); }
    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    const std::vector<int64_t>& strides() const noexcept { return strides_; }
    DataType dtype() const noexcept { return dtype_; }
    size_t itemsize() const noexcept { return data_type_size(dtype_); }
    size_t size() const noexcept { return total_elements_; }
    size_t nbytes() const noexcept { return total_elements_ * itemsize(); }
    size_t offset_bytes() const noexcept { return offset_bytes_; }
    DeviceType device() const noexcept { return buffer_ ? buffer_->device() : DeviceType::CPU; }
    std::shared_ptr<Buffer> buffer() const noexcept { return buffer_; }
    std::shared_ptr<NDArray> base() const noexcept { return base_; }

    void* raw_data() {
        auto* data = buffer_ ? static_cast<char*>(buffer_->data()) : nullptr;
        return data ? data + offset_bytes_ : nullptr;
    }
    const void* raw_data() const {
        auto* data = buffer_ ? static_cast<const char*>(buffer_->data()) : nullptr;
        return data ? data + offset_bytes_ : nullptr;
    }

    template<typename T>
    T* data() {
        return reinterpret_cast<T*>(raw_data());
    }

    template<typename T>
    const T* data() const {
        return reinterpret_cast<const T*>(raw_data());
    }

    // Alignment and Contiguity
    bool is_c_contiguous() const noexcept;
    bool is_f_contiguous() const noexcept;
    bool is_aligned(size_t alignment = 64) const;

    // Reshape & Transpose (zero-copy views when layout allows)
    std::shared_ptr<NDArray> reshape(const std::vector<int64_t>& new_shape) const;
    std::shared_ptr<NDArray> transpose(const std::vector<int64_t>& axes = {}) const;
    std::shared_ptr<NDArray> ascontiguousarray() const;

    // Phase 102: Strided Slicing (Sub-microsecond, Zero-Copy)
    std::shared_ptr<NDArray> slice(const std::vector<Slice>& slices) const;

    // Phase 104 & 105: Unified Memory Architecture (UMA) Apple Metal Pinning & CUDA UVA
    std::shared_ptr<NDArray> to_device(DeviceType dev) const;

    // Phase 106: Type Promotion & Automatic Casting
    std::shared_ptr<NDArray> astype(DataType new_dtype, bool copy = true, const std::string& casting = "unsafe") const;
    static DataType promote_types(DataType t1, DataType t2);
    static bool can_cast(DataType from, DataType to, const std::string& casting = "safe");

    // Phase 107: Memory Order Transformations
    std::shared_ptr<NDArray> swapaxes(int64_t axis1, int64_t axis2) const;
    std::shared_ptr<NDArray> asfortranarray() const;

    // Phase 108: Array Serialization & Fast Binary I/O (.npy)
    static void save_npy(const std::string& filepath, const NDArray& arr);
    static std::shared_ptr<NDArray> load_npy(const std::string& filepath, bool use_mmap = true);

    // Phase 109: OpenKL Column <-> NDArray Interop
    static std::shared_ptr<NDArray> from_column(const std::shared_ptr<Buffer>& buffer,
                                                size_t length,
                                                DataType dtype,
                                                DeviceType device);

    // Phase 111: Generalized N-Dimensional Broadcasting Iterator
    std::shared_ptr<NDArray> broadcast_to(const std::vector<int64_t>& target_shape) const;
    static std::vector<int64_t> broadcast_shapes(const std::vector<int64_t>& s1, const std::vector<int64_t>& s2);
    static std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> broadcast_arrays(const NDArray& a, const NDArray& b);

    // Phase 112–114: Vectorized & GPU Arithmetic Kernels
    std::shared_ptr<NDArray> add(const NDArray& other) const;
    std::shared_ptr<NDArray> subtract(const NDArray& other) const;
    std::shared_ptr<NDArray> multiply(const NDArray& other) const;
    std::shared_ptr<NDArray> divide(const NDArray& other) const;
    std::shared_ptr<NDArray> floor_divide(const NDArray& other) const;
    std::shared_ptr<NDArray> remainder(const NDArray& other) const;
    std::shared_ptr<NDArray> power(const NDArray& other) const;
    std::shared_ptr<NDArray> negative() const;
    std::shared_ptr<NDArray> abs() const;

    // Scalar arithmetic
    std::shared_ptr<NDArray> add_scalar(double scalar) const;
    std::shared_ptr<NDArray> subtract_scalar(double scalar) const;
    std::shared_ptr<NDArray> rsubtract_scalar(double scalar) const;
    std::shared_ptr<NDArray> multiply_scalar(double scalar) const;
    std::shared_ptr<NDArray> divide_scalar(double scalar) const;
    std::shared_ptr<NDArray> rdivide_scalar(double scalar) const;
    std::shared_ptr<NDArray> power_scalar(double scalar) const;
    std::shared_ptr<NDArray> rpower_scalar(double scalar) const;

    // Phase 115: Transcendental & Special Mathematical Functions
    std::shared_ptr<NDArray> sin() const;
    std::shared_ptr<NDArray> cos() const;
    std::shared_ptr<NDArray> tan() const;
    std::shared_ptr<NDArray> arcsin() const;
    std::shared_ptr<NDArray> arccos() const;
    std::shared_ptr<NDArray> arctan() const;
    std::shared_ptr<NDArray> exp() const;
    std::shared_ptr<NDArray> log() const;
    std::shared_ptr<NDArray> log2() const;
    std::shared_ptr<NDArray> log10() const;
    std::shared_ptr<NDArray> sqrt() const;
    std::shared_ptr<NDArray> sinh() const;
    std::shared_ptr<NDArray> cosh() const;
    std::shared_ptr<NDArray> tanh() const;

    // Phase 116: Bitwise, Logical & Comparison Operators
    std::shared_ptr<NDArray> equal(const NDArray& other) const;
    std::shared_ptr<NDArray> not_equal(const NDArray& other) const;
    std::shared_ptr<NDArray> less(const NDArray& other) const;
    std::shared_ptr<NDArray> less_equal(const NDArray& other) const;
    std::shared_ptr<NDArray> greater(const NDArray& other) const;
    std::shared_ptr<NDArray> greater_equal(const NDArray& other) const;

    std::shared_ptr<NDArray> equal_scalar(double scalar) const;
    std::shared_ptr<NDArray> not_equal_scalar(double scalar) const;
    std::shared_ptr<NDArray> less_scalar(double scalar) const;
    std::shared_ptr<NDArray> less_equal_scalar(double scalar) const;
    std::shared_ptr<NDArray> greater_scalar(double scalar) const;
    std::shared_ptr<NDArray> greater_equal_scalar(double scalar) const;

    std::shared_ptr<NDArray> bitwise_and(const NDArray& other) const;
    std::shared_ptr<NDArray> bitwise_or(const NDArray& other) const;
    std::shared_ptr<NDArray> bitwise_xor(const NDArray& other) const;
    std::shared_ptr<NDArray> bitwise_not() const;
    std::shared_ptr<NDArray> left_shift(const NDArray& other) const;
    std::shared_ptr<NDArray> right_shift(const NDArray& other) const;

    static std::shared_ptr<NDArray> where(const NDArray& condition, const NDArray& x, const NDArray& y);

    // Phase 118: Floating-Point Rounding & Clipping Kernels
    std::shared_ptr<NDArray> floor() const;
    std::shared_ptr<NDArray> ceil() const;
    std::shared_ptr<NDArray> trunc() const;
    std::shared_ptr<NDArray> round() const;
    std::shared_ptr<NDArray> clip(double a_min, double a_max) const;
    std::shared_ptr<NDArray> copysign(const NDArray& other) const;

    // Phase 119: In-Place Arithmetic & Aliasing Detection
    bool shares_memory_with(const NDArray& other) const;
    void add_inplace(const NDArray& other);
    void subtract_inplace(const NDArray& other);
    void multiply_inplace(const NDArray& other);
    void divide_inplace(const NDArray& other);

    // Phase 120: Generalized Reduction Engine
    std::shared_ptr<NDArray> sum(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> prod(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> min(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> max(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> mean(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> cumsum(int64_t axis = -1) const;
    static std::shared_ptr<NDArray> outer(const NDArray& a, const NDArray& b);
    // Phase 121–122: Matrix Multiplication & Contractions
    std::shared_ptr<NDArray> matmul(const NDArray& other) const;
    std::shared_ptr<NDArray> dot(const NDArray& other) const;
    std::shared_ptr<NDArray> trace(int64_t offset = 0, int64_t axis1 = 0, int64_t axis2 = 1) const;

    // Track B: Hardware Tensor Cores & Co-Processing (Phases 171–180)
    std::shared_ptr<NDArray> fma_gemm(const NDArray& other) const;
    std::shared_ptr<NDArray> morton_gemm(const NDArray& other, int64_t leaf_threshold = 64) const;
    std::shared_ptr<NDArray> tensordot(const NDArray& other, const std::vector<int64_t>& axes_a, const std::vector<int64_t>& axes_b) const;
    std::shared_ptr<NDArray> tensordot(const NDArray& other, int64_t axes = 2) const;
    std::shared_ptr<NDArray> matmul_act(const NDArray& other, const std::shared_ptr<NDArray>& bias = nullptr, const std::string& activation = "identity", float alpha = 0.01f) const;

    // Phase 131: Advanced Integer Array Indexing ("Fancy Indexing")
    std::shared_ptr<NDArray> take(const NDArray& indices, int64_t axis = -1) const;
    void put(const NDArray& indices, const NDArray& values, int64_t axis = -1);
    std::shared_ptr<NDArray> fancy_index(const std::vector<std::shared_ptr<NDArray>>& index_arrays) const;
    void fancy_assign(const std::vector<std::shared_ptr<NDArray>>& index_arrays, const NDArray& values);

    // Phase 132: Boolean Array Masking & Compact Allocation
    std::shared_ptr<NDArray> boolean_mask(const NDArray& mask) const;
    void boolean_assign(const NDArray& mask, const NDArray& values);
    void boolean_assign_scalar(const NDArray& mask, double value);

    // Phase 133: Multi-Axis Reductions
    std::shared_ptr<NDArray> var(const std::vector<int64_t>& axes = {}, int64_t ddof = 0, bool keepdims = false) const;
    std::shared_ptr<NDArray> std_dev(const std::vector<int64_t>& axes = {}, int64_t ddof = 0, bool keepdims = false) const;

    // Phase 134: Extremum & Search Kernels
    std::shared_ptr<NDArray> argmin(int64_t axis = -1, bool keepdims = false) const;
    std::shared_ptr<NDArray> argmax(int64_t axis = -1, bool keepdims = false) const;
    std::shared_ptr<NDArray> nanmin(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> nanmax(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> nanargmin(int64_t axis = -1, bool keepdims = false) const;
    std::shared_ptr<NDArray> nanargmax(int64_t axis = -1, bool keepdims = false) const;

    // Phase 135: Sorting Algorithms (Radix Sort, Quicksort)
    std::shared_ptr<NDArray> sort(int64_t axis = -1, const std::string& kind = "quicksort") const;
    std::shared_ptr<NDArray> argsort(int64_t axis = -1, const std::string& kind = "quicksort") const;

    // Phase 136: Quantile, Median & Percentile Kernels
    std::shared_ptr<NDArray> median(const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> percentile(double q, const std::vector<int64_t>& axes = {}, bool keepdims = false) const;
    std::shared_ptr<NDArray> quantile(double q, const std::vector<int64_t>& axes = {}, bool keepdims = false) const;

    // Phase 137: Cumulative Reductions
    std::shared_ptr<NDArray> cumprod(int64_t axis = -1) const;
    std::shared_ptr<NDArray> cummin(int64_t axis = -1) const;
    std::shared_ptr<NDArray> cummax(int64_t axis = -1) const;

    // Phase 138: Array Reshaping, Flattening & Ravel
    std::shared_ptr<NDArray> ravel() const;
    std::shared_ptr<NDArray> flatten() const;
    std::shared_ptr<NDArray> squeeze(const std::vector<int64_t>& axes = {}) const;
    std::shared_ptr<NDArray> expand_dims(const std::vector<int64_t>& axes) const;

    // Phase 139: Array Concatenation, Stacking & Splitting
    static std::shared_ptr<NDArray> concatenate(const std::vector<std::shared_ptr<NDArray>>& arrays, int64_t axis = 0);
    static std::shared_ptr<NDArray> stack(const std::vector<std::shared_ptr<NDArray>>& arrays, int64_t axis = 0);
    static std::shared_ptr<NDArray> vstack(const std::vector<std::shared_ptr<NDArray>>& arrays);
    static std::shared_ptr<NDArray> hstack(const std::vector<std::shared_ptr<NDArray>>& arrays);
    static std::shared_ptr<NDArray> dstack(const std::vector<std::shared_ptr<NDArray>>& arrays);
    std::vector<std::shared_ptr<NDArray>> split(int64_t sections, int64_t axis = 0) const;
    std::vector<std::shared_ptr<NDArray>> split(const std::vector<int64_t>& indices, int64_t axis = 0) const;

    // Phase 140: Set Operations on 1D Arrays
    std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> unique(bool return_index = false, bool return_inverse = false, bool return_counts = false) const;
    static std::shared_ptr<NDArray> intersect1d(const NDArray& ar1, const NDArray& ar2, bool assume_unique = false);
    static std::shared_ptr<NDArray> isin(const NDArray& element, const NDArray& test_elements);
    static std::shared_ptr<NDArray> setdiff1d(const NDArray& ar1, const NDArray& ar2, bool assume_unique = false);
    static std::shared_ptr<NDArray> union1d(const NDArray& ar1, const NDArray& ar2);

    // Format & typestr for Python Buffer Protocol & __array_interface__
    std::string format_descriptor() const;
    std::string typestr() const;

    // String repr
    std::string to_string(size_t max_elements = 20) const;

private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_; // byte strides
    DataType dtype_;
    std::shared_ptr<Buffer> buffer_;
    size_t offset_bytes_ = 0;
    std::shared_ptr<NDArray> base_ = nullptr;
    size_t total_elements_ = 0;
};

} // namespace openkl

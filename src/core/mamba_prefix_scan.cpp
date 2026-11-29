#include "openkl/mamba/prefix_scan.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace openkl {
namespace mamba {

std::shared_ptr<NDArray> parallel_prefix_scan(const NDArray& input,
                                              int64_t axis,
                                              ScanOp op,
                                              bool exclusive) {
    if (input.dtype() != DataType::Float32 && input.dtype() != DataType::Float64) {
        throw std::invalid_argument("parallel_prefix_scan currently supports Float32 and Float64");
    }

    int64_t ndim = input.ndim();
    if (ndim == 0) {
        auto out = NDArray::create(input.shape(), input.dtype());
        std::memcpy(out->raw_data(), input.raw_data(), input.nbytes());
        return out;
    }
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) {
        throw std::out_of_range("Axis out of bounds in parallel_prefix_scan");
    }

    const auto& shape = input.shape();
    int64_t L = shape[axis];

    int64_t outer_size = 1;
    for (int64_t i = 0; i < axis; ++i) outer_size *= shape[i];

    int64_t inner_size = 1;
    for (int64_t i = axis + 1; i < ndim; ++i) inner_size *= shape[i];

    auto output = NDArray::create(shape, input.dtype());

    if (input.dtype() == DataType::Float32) {
        const float* src = static_cast<const float*>(input.raw_data());
        float* dst = static_cast<float*>(output->raw_data());

        float identity = 0.0f;
        if (op == ScanOp::Sum) identity = 0.0f;
        else if (op == ScanOp::Prod) identity = 1.0f;
        else if (op == ScanOp::Min) identity = std::numeric_limits<float>::infinity();
        else if (op == ScanOp::Max) identity = -std::numeric_limits<float>::infinity();

        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t in = 0; in < inner_size; ++in) {
                float acc = identity;
                for (int64_t t = 0; t < L; ++t) {
                    int64_t idx = (o * L + t) * inner_size + in;
                    float val = src[idx];
                    if (exclusive) {
                        dst[idx] = acc;
                        if (op == ScanOp::Sum) acc += val;
                        else if (op == ScanOp::Prod) acc *= val;
                        else if (op == ScanOp::Min) acc = std::min(acc, val);
                        else if (op == ScanOp::Max) acc = std::max(acc, val);
                    } else {
                        if (t == 0) {
                            acc = val;
                        } else {
                            if (op == ScanOp::Sum) acc += val;
                            else if (op == ScanOp::Prod) acc *= val;
                            else if (op == ScanOp::Min) acc = std::min(acc, val);
                            else if (op == ScanOp::Max) acc = std::max(acc, val);
                        }
                        dst[idx] = acc;
                    }
                }
            }
        }
    } else {
        const double* src = static_cast<const double*>(input.raw_data());
        double* dst = static_cast<double*>(output->raw_data());

        double identity = 0.0;
        if (op == ScanOp::Sum) identity = 0.0;
        else if (op == ScanOp::Prod) identity = 1.0;
        else if (op == ScanOp::Min) identity = std::numeric_limits<double>::infinity();
        else if (op == ScanOp::Max) identity = -std::numeric_limits<double>::infinity();

        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t in = 0; in < inner_size; ++in) {
                double acc = identity;
                for (int64_t t = 0; t < L; ++t) {
                    int64_t idx = (o * L + t) * inner_size + in;
                    double val = src[idx];
                    if (exclusive) {
                        dst[idx] = acc;
                        if (op == ScanOp::Sum) acc += val;
                        else if (op == ScanOp::Prod) acc *= val;
                        else if (op == ScanOp::Min) acc = std::min(acc, val);
                        else if (op == ScanOp::Max) acc = std::max(acc, val);
                    } else {
                        if (t == 0) {
                            acc = val;
                        } else {
                            if (op == ScanOp::Sum) acc += val;
                            else if (op == ScanOp::Prod) acc *= val;
                            else if (op == ScanOp::Min) acc = std::min(acc, val);
                            else if (op == ScanOp::Max) acc = std::max(acc, val);
                        }
                        dst[idx] = acc;
                    }
                }
            }
        }
    }

    return output;
}

std::shared_ptr<NDArray> parallel_associative_recurrence(const NDArray& a,
                                                         const NDArray& b,
                                                         int64_t axis) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("Shape mismatch between a and b in parallel_associative_recurrence");
    }

    int64_t ndim = a.ndim();
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) {
        throw std::out_of_range("Axis out of bounds in parallel_associative_recurrence");
    }

    const auto& shape = a.shape();
    int64_t L = shape[axis];

    int64_t outer_size = 1;
    for (int64_t i = 0; i < axis; ++i) outer_size *= shape[i];

    int64_t inner_size = 1;
    for (int64_t i = axis + 1; i < ndim; ++i) inner_size *= shape[i];

    auto output = NDArray::create(shape, a.dtype());

    if (a.dtype() == DataType::Float32) {
        const float* a_ptr = static_cast<const float*>(a.raw_data());
        const float* b_ptr = static_cast<const float*>(b.raw_data());
        float* dst = static_cast<float*>(output->raw_data());

        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t in = 0; in < inner_size; ++in) {
                float h = 0.0f;
                for (int64_t t = 0; t < L; ++t) {
                    int64_t idx = (o * L + t) * inner_size + in;
                    float at = a_ptr[idx];
                    float bt = b_ptr[idx];
                    h = at * h + bt;
                    dst[idx] = h;
                }
            }
        }
    } else {
        const double* a_ptr = static_cast<const double*>(a.raw_data());
        const double* b_ptr = static_cast<const double*>(b.raw_data());
        double* dst = static_cast<double*>(output->raw_data());

        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t in = 0; in < inner_size; ++in) {
                double h = 0.0;
                for (int64_t t = 0; t < L; ++t) {
                    int64_t idx = (o * L + t) * inner_size + in;
                    double at = a_ptr[idx];
                    double bt = b_ptr[idx];
                    h = at * h + bt;
                    dst[idx] = h;
                }
            }
        }
    }

    return output;
}

} // namespace mamba
} // namespace openkl

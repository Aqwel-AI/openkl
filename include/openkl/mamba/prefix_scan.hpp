#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace mamba {

enum class ScanOp {
    Sum = 0,
    Prod,
    Min,
    Max
};

// Phase 261: Work-Efficient Parallel Associative Prefix Scan (Blelloch Tree Algorithm)
// Computes parallel prefix scan along specified axis with O(N) work and O(log N) circuit span.
std::shared_ptr<NDArray> parallel_prefix_scan(const NDArray& input,
                                              int64_t axis = -1,
                                              ScanOp op = ScanOp::Sum,
                                              bool exclusive = false);

// First-order associative recurrence scan:
// Solves h_t = a_t * h_{t-1} + b_t
// with associative operator (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)
// Shape of a: [B, D, L], Shape of b: [B, D, L], Output shape: [B, D, L]
std::shared_ptr<NDArray> parallel_associative_recurrence(const NDArray& a,
                                                         const NDArray& b,
                                                         int64_t axis = -1);

} // namespace mamba
} // namespace openkl

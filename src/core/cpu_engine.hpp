#pragma once

#include "openkl/core/column.hpp"
#include <memory>

namespace openkl {
namespace cpu {

// Reduction worker configuration (shared bounded pool; 1 forces serial execution).
void set_reduction_threads(size_t threads);
size_t get_reduction_threads();
void set_reduction_threshold(size_t elements);
size_t get_reduction_threshold();

// Reductions & Statistics
double sum(const Column& col);
double mean(const Column& col);
double min(const Column& col);
double max(const Column& col);
double var(const Column& col, size_t ddof = 1);
double std(const Column& col, size_t ddof = 1);

// Unary Math Functions
std::shared_ptr<Column> abs(const Column& col);
std::shared_ptr<Column> sqrt(const Column& col);
std::shared_ptr<Column> exp(const Column& col);
std::shared_ptr<Column> log(const Column& col);

// Cumulative Operations
std::shared_ptr<Column> cumsum(const Column& col);

// Binary Arithmetic
std::shared_ptr<Column> add(const Column& a, const Column& b);
std::shared_ptr<Column> subtract(const Column& a, const Column& b);
std::shared_ptr<Column> multiply(const Column& a, const Column& b);
std::shared_ptr<Column> divide(const Column& a, const Column& b);
std::shared_ptr<Column> modulo(const Column& a, const Column& b);
std::shared_ptr<Column> power(const Column& a, const Column& b);

// Scalar Arithmetic
std::shared_ptr<Column> add_scalar(const Column& col, double scalar);
std::shared_ptr<Column> subtract_scalar(const Column& col, double scalar);
std::shared_ptr<Column> rsubtract_scalar(const Column& col, double scalar);
std::shared_ptr<Column> multiply_scalar(const Column& col, double scalar);
std::shared_ptr<Column> divide_scalar(const Column& col, double scalar);
std::shared_ptr<Column> rdivide_scalar(const Column& col, double scalar);
std::shared_ptr<Column> modulo_scalar(const Column& col, double scalar);
std::shared_ptr<Column> power_scalar(const Column& col, double scalar);
std::shared_ptr<Column> rpower_scalar(const Column& col, double scalar);

// Comparisons
std::shared_ptr<Column> greater_than(const Column& col, double threshold);
std::shared_ptr<Column> greater_than(const Column& a, const Column& b);
std::shared_ptr<Column> greater_equal(const Column& col, double threshold);
std::shared_ptr<Column> greater_equal(const Column& a, const Column& b);
std::shared_ptr<Column> less_than(const Column& col, double threshold);
std::shared_ptr<Column> less_than(const Column& a, const Column& b);
std::shared_ptr<Column> less_equal(const Column& col, double threshold);
std::shared_ptr<Column> less_equal(const Column& a, const Column& b);
std::shared_ptr<Column> equal(const Column& col, double threshold);
std::shared_ptr<Column> equal(const Column& col, const std::string& value);
std::shared_ptr<Column> equal(const Column& a, const Column& b);
std::shared_ptr<Column> not_equal(const Column& col, double threshold);
std::shared_ptr<Column> not_equal(const Column& col, const std::string& value);
std::shared_ptr<Column> not_equal(const Column& a, const Column& b);

// Boolean & Bitwise
std::shared_ptr<Column> bitwise_and(const Column& a, const Column& b);
std::shared_ptr<Column> bitwise_or(const Column& a, const Column& b);
std::shared_ptr<Column> bitwise_xor(const Column& a, const Column& b);
std::shared_ptr<Column> bitwise_not(const Column& a);

// Filtering
std::vector<uint32_t> extract_matching_indices(const Column& mask);
std::shared_ptr<Column> filter_indices(const Column& col, const uint32_t* indices, size_t count);
std::shared_ptr<Column> filter(const Column& col, const Column& mask);

} // namespace cpu
} // namespace openkl

#pragma once

#include "openkl/column.hpp"
#include <memory>

namespace openkl {
namespace cpu {

double sum(const Column& col);
double mean(const Column& col);

std::shared_ptr<Column> add(const Column& a, const Column& b);
std::shared_ptr<Column> add_scalar(const Column& col, double scalar);

std::shared_ptr<Column> greater_than(const Column& col, double threshold);
std::shared_ptr<Column> filter(const Column& col, const Column& mask);

} // namespace cpu
} // namespace openkl

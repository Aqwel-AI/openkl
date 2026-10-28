#pragma once
#include <cstddef>
namespace openkl::cpu {
// Shared worker pool: 1 selects serial execution, maximum 8 tasks per reduction.
void set_reduction_threads(size_t threads);
size_t get_reduction_threads();
void set_reduction_threshold(size_t elements);
size_t get_reduction_threshold();
}

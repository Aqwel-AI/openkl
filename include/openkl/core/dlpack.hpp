#pragma once

#include "openkl/dlpack.h"
#include "openkl/ndarray.hpp"
#include <memory>
#include <utility>

namespace openkl {
namespace dlpack {

DLDataType to_dlpack_dtype(DataType dt);
DataType from_dlpack_dtype(DLDataType dt);

std::pair<int, int> get_dlpack_device(const std::shared_ptr<NDArray>& arr);

DLManagedTensor* export_ndarray_to_dlpack(const std::shared_ptr<NDArray>& arr);

std::shared_ptr<NDArray> import_ndarray_from_dlpack(DLManagedTensor* dlmt);

} // namespace dlpack
} // namespace openkl

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace openkl {
namespace cuda {
namespace gds {

bool is_gds_available();
bool open_gds_driver();
void close_gds_driver();

void* register_gds_file(int fd);
void deregister_gds_file(void* handle);

ssize_t gds_read(void* handle, void* dev_ptr, size_t size, int64_t file_offset);

} // namespace gds
} // namespace cuda
} // namespace openkl

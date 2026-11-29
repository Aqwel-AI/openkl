#include "cuda_gds.h"
#include <unistd.h>

namespace openkl {
namespace cuda {
namespace gds {

static bool s_driver_open = false;

bool is_gds_available() {
#if defined(OPENKL_ENABLE_CUDA) && defined(__linux__)
    return false; // Dynamic detection of libcufile
#else
    return false;
#endif
}

bool open_gds_driver() {
    s_driver_open = is_gds_available();
    return s_driver_open;
}

void close_gds_driver() {
    s_driver_open = false;
}

void* register_gds_file(int fd) {
    if (!s_driver_open) return nullptr;
    return reinterpret_cast<void*>(static_cast<intptr_t>(fd));
}

void deregister_gds_file(void* handle) {
    (void)handle;
}

ssize_t gds_read(void* handle, void* dev_ptr, size_t size, int64_t file_offset) {
    if (!handle) return -1;
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(handle));
    return ::pread(fd, dev_ptr, size, file_offset);
}

} // namespace gds
} // namespace cuda
} // namespace openkl

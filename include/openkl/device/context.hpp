#pragma once

#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <atomic>

namespace openkl {

class DeviceContextManager {
public:
    // Thread-local device state
    static DeviceType get_thread_device();
    static void set_thread_device(DeviceType dev);
    static void push_thread_device(DeviceType dev);
    static void pop_thread_device();
    static void reset_thread_device();
    static bool strict_device();
    static void set_strict_device(bool strict);
    static void require_execution_device(DeviceType actual, const char* operation);

    // Global default fallback
    static DeviceType get_global_default_device();
    static void set_global_default_device(DeviceType dev);

    // Helpers
    static DeviceType parse_device(const std::string& dev_str);
    static std::string device_to_string(DeviceType dev);
};

// RAII scoped device guard for C++
class DeviceGuard {
public:
    explicit DeviceGuard(DeviceType dev) {
        DeviceContextManager::push_thread_device(dev);
    }
    explicit DeviceGuard(const std::string& dev_str) {
        DeviceContextManager::push_thread_device(DeviceContextManager::parse_device(dev_str));
    }
    ~DeviceGuard() {
        DeviceContextManager::pop_thread_device();
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
};

} // namespace openkl

#include "openkl/device/context.hpp"
#include <stdexcept>
#include <algorithm>

namespace openkl {

static std::atomic<DeviceType> g_global_default_device{DeviceType::CPU};

static thread_local bool t_device_is_set = false;
static thread_local DeviceType t_current_device = DeviceType::CPU;
static thread_local std::vector<DeviceType> t_device_stack;
static thread_local bool t_strict_device = false;

bool DeviceContextManager::strict_device() { return t_strict_device; }
void DeviceContextManager::set_strict_device(bool strict) { t_strict_device = strict; }
void DeviceContextManager::require_execution_device(DeviceType actual, const char* operation) {
    if (!t_strict_device) return;
    auto requested = get_thread_device();
    if (actual != requested)
        throw std::runtime_error(std::string("Strict device execution: ") + operation +
            " requires " + device_to_string(requested) + ", but would execute on " +
            device_to_string(actual));
}

DeviceType DeviceContextManager::get_thread_device() {
    if (!t_device_is_set) {
        return g_global_default_device.load(std::memory_order_relaxed);
    }
    return t_current_device;
}

void DeviceContextManager::set_thread_device(DeviceType dev) {
    t_current_device = dev;
    t_device_is_set = true;
}

void DeviceContextManager::push_thread_device(DeviceType dev) {
    DeviceType prev = t_device_is_set ? t_current_device : g_global_default_device.load(std::memory_order_relaxed);
    t_device_stack.push_back(prev);
    t_current_device = dev;
    t_device_is_set = true;
}

void DeviceContextManager::pop_thread_device() {
    if (!t_device_stack.empty()) {
        t_current_device = t_device_stack.back();
        t_device_stack.pop_back();
        t_device_is_set = true;
    } else {
        t_device_is_set = false;
        t_current_device = g_global_default_device.load(std::memory_order_relaxed);
    }
}

void DeviceContextManager::reset_thread_device() {
    t_device_stack.clear();
    t_device_is_set = false;
    t_current_device = g_global_default_device.load(std::memory_order_relaxed);
}

DeviceType DeviceContextManager::get_global_default_device() {
    return g_global_default_device.load(std::memory_order_relaxed);
}

void DeviceContextManager::set_global_default_device(DeviceType dev) {
    g_global_default_device.store(dev, std::memory_order_relaxed);
}

DeviceType DeviceContextManager::parse_device(const std::string& dev_str) {
    std::string s = dev_str;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "cpu") return DeviceType::CPU;
    if (s == "metal") return DeviceType::Metal;
    if (s == "gpu") {
#ifdef OPENKL_ENABLE_METAL
        return DeviceType::Metal;
#elif defined(OPENKL_ENABLE_CUDA)
        return DeviceType::CUDA;
#elif defined(OPENKL_ENABLE_HIP)
        return DeviceType::HIP;
#else
        return DeviceType::CPU;
#endif
    }
    if (s == "cuda") return DeviceType::CUDA;
    if (s == "hip" || s == "rocm") return DeviceType::HIP;
    if (s == "auto") return DeviceType::Auto;
    if (s == "heterogeneous_split" || s == "hetero_split" || s == "split" || s == "heterogeneous") {
        return DeviceType::HeterogeneousSplit;
    }
    throw std::invalid_argument("Unknown device string: " + dev_str);
}

std::string DeviceContextManager::device_to_string(DeviceType dev) {
    switch (dev) {
        case DeviceType::CPU: return "cpu";
        case DeviceType::Metal: return "metal";
        case DeviceType::CUDA: return "cuda";
        case DeviceType::HIP: return "hip";
        case DeviceType::Auto: return "auto";
        case DeviceType::HeterogeneousSplit: return "heterogeneous_split";
        default: return "unknown";
    }
}

} // namespace openkl

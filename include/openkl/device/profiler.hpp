#pragma once

#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <atomic>
#include <optional>

namespace openkl {

struct ProfileEvent {
    std::string op_name;
    std::vector<int64_t> shape;
    DataType dtype;
    DeviceType device;
    uint64_t duration_ns;
    size_t flops;
    size_t bytes_transferred;
    DeviceType requested_device = DeviceType::Auto;
    int device_id = -1;
    std::string dispatch_reason;
    std::string fallback_reason;
    std::string timing_source = "host_wall";
    std::optional<uint64_t> device_duration_ns;
    std::optional<uint64_t> transfer_duration_ns;
    bool transfer_bytes_known = false;
    size_t estimated_transfer_bytes = 0;
    uint64_t batch_id = 0;
    size_t operation_count = 1;
    std::optional<uint64_t> device_start_ns, device_end_ns, host_enqueue_ns, synchronization_wait_ns;
    std::string device_clock;
    std::string transfer_direction;

};

struct HardwareRoofline {
    double peak_gflops;            // Peak compute throughput (GFLOPS)
    double peak_bandwidth_gbps;     // Peak memory bandwidth (GB/s)
    double machine_balance_knee;    // Knee point: Peak GFLOPS / Peak GB/s (FLOP/byte)
};

class DeviceProfiler {
public:
    static DeviceProfiler& instance();

    void start();
    void stop();
    bool is_active() const;
    void clear();

    void record_event(const std::string& op_name,
                      const std::vector<int64_t>& shape,
                      DataType dtype,
                      DeviceType device,
                      uint64_t duration_ns,
                      size_t flops = 0,
                      size_t bytes_transferred = 0);

    std::vector<ProfileEvent> events() const;
    void record_event(ProfileEvent event);
    uint64_t session_id() const { return generation_.load(); }
    void record_completed(ProfileEvent event, uint64_t session);
    void set_capacity(size_t capacity);
    size_t dropped_events() const;
    HardwareRoofline get_roofline_model(DeviceType device) const;

    std::string generate_summary_report() const;
    std::string export_ascii_roofline() const;

private:
    DeviceProfiler();
    std::atomic<bool> active_{false};
    std::atomic<uint64_t> generation_{1};
    mutable std::mutex mutex_;
    size_t capacity_ = 16384, dropped_ = 0;
    std::vector<ProfileEvent> events_;
};

// Best-effort instrumentation never changes an operation's exception behavior.
class ScopedOperationProfile {
    bool enabled_ = false;
    int errors_ = 0;
    uint64_t generation_ = 0;
    std::chrono::steady_clock::time_point start_;
public:
    ProfileEvent event{};
    ScopedOperationProfile(const char* name, DataType dtype, DeviceType actual,
                           const std::vector<int64_t>& shape = {}) noexcept;
    ScopedOperationProfile(const char* name, DataType dtype, DeviceType actual, size_t length) noexcept;
    ~ScopedOperationProfile() noexcept;
};

class ScopedProfileSession {
public:
    ScopedProfileSession() { DeviceProfiler::instance().start(); }
    ~ScopedProfileSession() { DeviceProfiler::instance().stop(); }
};

} // namespace openkl

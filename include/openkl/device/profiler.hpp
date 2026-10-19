#pragma once

#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <chrono>
#include <cstdint>
#include <memory>

namespace openkl {

struct ProfileEvent {
    std::string op_name;
    std::vector<int64_t> shape;
    DataType dtype;
    DeviceType device;
    uint64_t duration_ns;
    size_t flops;
    size_t bytes_transferred;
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

    const std::vector<ProfileEvent>& events() const { return events_; }
    HardwareRoofline get_roofline_model(DeviceType device) const;

    std::string generate_summary_report() const;
    std::string export_ascii_roofline() const;

private:
    DeviceProfiler();
    bool active_ = false;
    std::vector<ProfileEvent> events_;
};

class ScopedProfileSession {
public:
    ScopedProfileSession() { DeviceProfiler::instance().start(); }
    ~ScopedProfileSession() { DeviceProfiler::instance().stop(); }
};

} // namespace openkl

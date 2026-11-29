#include "openkl/device/profiler.hpp"
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <exception>

namespace openkl {

DeviceProfiler& DeviceProfiler::instance() {
    static DeviceProfiler inst;
    return inst;
}

DeviceProfiler::DeviceProfiler() : active_(false) {}

void DeviceProfiler::start() {
    active_ = true;
}

void DeviceProfiler::stop() {
    active_ = false;
}

bool DeviceProfiler::is_active() const {
    return active_;
}

void DeviceProfiler::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.clear();
    dropped_ = 0;
    generation_.fetch_add(1);
}

void DeviceProfiler::record_event(const std::string& op_name,
                                  const std::vector<int64_t>& shape,
                                  DataType dtype,
                                  DeviceType device,
                                  uint64_t duration_ns,
                                  size_t flops,
                                  size_t bytes_transferred) {
    if (!active_) return;
    ProfileEvent event{op_name, shape, dtype, device, duration_ns, flops, bytes_transferred};
    event.transfer_bytes_known = true;
    record_event(std::move(event));
}

void DeviceProfiler::record_event(ProfileEvent event) {
    if (!active_.load()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_.load()) return;
    if (events_.size() >= capacity_) { ++dropped_; return; }
    events_.push_back(std::move(event));
}
void DeviceProfiler::record_completed(ProfileEvent event, uint64_t session) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (session != generation_.load()) return;
    if (events_.size() >= capacity_) { ++dropped_; return; }
    events_.push_back(std::move(event));
}
std::vector<ProfileEvent> DeviceProfiler::events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return events_;
}
void DeviceProfiler::set_capacity(size_t capacity) {
    std::lock_guard<std::mutex> lock(mutex_);
    capacity_ = capacity;
    if (events_.size() > capacity_) {
        dropped_ += events_.size() - capacity_;
        events_.resize(capacity_);
    }
}
size_t DeviceProfiler::dropped_events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dropped_;
}
ScopedOperationProfile::ScopedOperationProfile(const char* name, DataType dtype,
                                               DeviceType actual, const std::vector<int64_t>& shape) noexcept {
    if (!DeviceProfiler::instance().is_active()) return;
    try {
        event.op_name = name;
        event.dtype = dtype;
        event.device = actual;
        event.shape = shape;
        errors_ = std::uncaught_exceptions();
        generation_ = DeviceProfiler::instance().session_id();
        start_ = std::chrono::steady_clock::now();
        enabled_ = true;
    } catch (...) {}
}
ScopedOperationProfile::ScopedOperationProfile(const char* name, DataType dtype,
                                               DeviceType actual, size_t length) noexcept
    : ScopedOperationProfile(name, dtype, actual) {
    if (enabled_) try { event.shape = {static_cast<int64_t>(length)}; } catch (...) { enabled_ = false; }
}
ScopedOperationProfile::~ScopedOperationProfile() noexcept {
    if (!enabled_) return;
    try {
        event.duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start_).count();
        if (std::uncaught_exceptions() > errors_) event.fallback_reason = "operation failed";
        DeviceProfiler::instance().record_completed(std::move(event), generation_);
    } catch (...) {}
}

HardwareRoofline DeviceProfiler::get_roofline_model(DeviceType device) const {
    HardwareRoofline r;
    switch (device) {
        case DeviceType::Metal:
            r.peak_gflops = 3500.0;       // Apple Silicon Metal GPU peak
            r.peak_bandwidth_gbps = 150.0;// Apple Silicon Unified Memory Bandwidth
            break;
        case DeviceType::CUDA:
            r.peak_gflops = 15000.0;      // Modern NVIDIA Tensor Core GPU
            r.peak_bandwidth_gbps = 600.0;// GDDR6/HBM Bandwidth
            break;
        case DeviceType::CPU:
        default:
            r.peak_gflops = 600.0;        // ARM NEON / AVX2 CPU Vector peak
            r.peak_bandwidth_gbps = 100.0;// DDR5 / LPDDR5 CPU Bandwidth
            break;
    }
    r.machine_balance_knee = r.peak_gflops / r.peak_bandwidth_gbps;
    return r;
}

static std::string format_shape(const std::vector<int64_t>& shape) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        ss << shape[i] << (i + 1 < shape.size() ? ", " : "");
    }
    ss << "]";
    return ss.str();
}

static std::string format_duration(uint64_t duration_ns) {
    std::ostringstream ss;
    if (duration_ns < 1000) {
        ss << duration_ns << " ns";
    } else if (duration_ns < 1000000) {
        ss << std::fixed << std::setprecision(2) << (duration_ns / 1000.0) << " us";
    } else {
        ss << std::fixed << std::setprecision(2) << (duration_ns / 1000000.0) << " ms";
    }
    return ss.str();
}

std::string DeviceProfiler::generate_summary_report() const {
    std::ostringstream ss;
    ss << "====================================================================================================\n";
    ss << "                          OpenKL Hardware Telemetry & Micro-Profiler Summary                        \n";
    ss << "====================================================================================================\n";
    ss << std::left << std::setw(14) << "Operation"
       << std::setw(10) << "Device"
       << std::setw(18) << "Shape"
       << std::setw(14) << "Duration"
       << std::setw(14) << "Throughput"
       << std::setw(14) << "Bandwidth"
       << "Placement Advisory\n";
    ss << "----------------------------------------------------------------------------------------------------\n";

    const auto snapshot = events();
    if (snapshot.empty()) {
        ss << "  (No events recorded during profiling session)\n";
    }

    for (const auto& ev : snapshot) {
        std::string dev_name = device_type_name(ev.device);

        double sec = (ev.duration_ns > 0) ? (ev.duration_ns * 1e-9) : 1e-9;
        double gflops = (ev.flops > 0) ? ((ev.flops * 1e-9) / sec) : 0.0;
        double gbps = (ev.bytes_transferred > 0) ? ((ev.bytes_transferred * 1e-9) / sec) : 0.0;

        std::string throughput_str = (ev.flops > 0) ? (std::to_string(static_cast<int>(gflops)) + " GFLOPS") : "-";
        std::string bw_str = (ev.bytes_transferred > 0) ? (std::to_string(static_cast<int>(gbps)) + " GB/s") : "-";

        // Placement advisory analysis
        std::string advisory;
        size_t total_elements = 1;
        for (auto s : ev.shape) total_elements *= (s > 0 ? s : 1);

        if (ev.device == DeviceType::CPU && total_elements >= 262144 && ev.flops > 0) {
            advisory = "Heuristic: benchmark GPU placement";
        } else if (ev.device != DeviceType::CPU && total_elements < 1024) {
            advisory = "Recommendation: Route to CPU (avoid kernel launch overhead)";
        } else {
            advisory = "Placement not independently calibrated";
        }

        if (!ev.dispatch_reason.empty()) advisory = ev.dispatch_reason;
        if (!ev.fallback_reason.empty()) advisory += "; " + ev.fallback_reason;
        ss << std::left << std::setw(14) << ev.op_name
           << std::setw(10) << dev_name
           << std::setw(18) << format_shape(ev.shape)
           << std::setw(14) << format_duration(ev.duration_ns)
           << std::setw(14) << throughput_str
           << std::setw(14) << bw_str
           << advisory << "\n";
    }

    ss << "====================================================================================================\n";
    return ss.str();
}

std::string DeviceProfiler::export_ascii_roofline() const {
    auto r_gpu = get_roofline_model(DeviceType::Metal);
    auto r_cpu = get_roofline_model(DeviceType::CPU);

    std::ostringstream ss;
    ss << "\n============================== OpenKL Roofline Model Analysis ==============================\n";
    ss << "Uncalibrated default hardware estimates (not measured peaks):\n";
    ss << "  - Accelerator (Metal/CUDA): Peak Compute = " << r_gpu.peak_gflops << " GFLOPS | Peak Bandwidth = " << r_gpu.peak_bandwidth_gbps << " GB/s\n";
    ss << "    Machine Balance Knee (I_knee): " << std::fixed << std::setprecision(1) << r_gpu.machine_balance_knee << " FLOP/byte\n";
    ss << "  - Host Vector (CPU SIMD):   Peak Compute = " << r_cpu.peak_gflops << " GFLOPS | Peak Bandwidth = " << r_cpu.peak_bandwidth_gbps << " GB/s\n";
    ss << "    Machine Balance Knee (I_knee): " << std::fixed << std::setprecision(1) << r_cpu.machine_balance_knee << " FLOP/byte\n\n";

    ss << "Compute (GFLOPS)\n";
    ss << "   ^\n";
    ss << "   |         Peak Compute ------------------------------------------ (Compute-Bound Ceiling)\n";
    ss << "   |                     /|\n";
    ss << "   |                    / |\n";
    ss << "   |                   /  |\n";
    ss << "   |                  /   |\n";
    ss << "   |                 /    |\n";
    ss << "   |                /     |\n";
    ss << "   |  Memory-Bound /      |   I_knee (Machine Balance Knee)\n";
    ss << "   +----------------------+----------------------------------------> Operational Intensity (FLOP/byte)\n";
    ss << "============================================================================================\n";
    return ss.str();
}

} // namespace openkl

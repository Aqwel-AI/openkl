#include "openkl/device/profiler.hpp"
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>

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
    events_.clear();
}

void DeviceProfiler::record_event(const std::string& op_name,
                                  const std::vector<int64_t>& shape,
                                  DataType dtype,
                                  DeviceType device,
                                  uint64_t duration_ns,
                                  size_t flops,
                                  size_t bytes_transferred) {
    if (!active_) return;
    events_.push_back({op_name, shape, dtype, device, duration_ns, flops, bytes_transferred});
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

    if (events_.empty()) {
        ss << "  (No events recorded during profiling session)\n";
    }

    for (const auto& ev : events_) {
        std::string dev_name = (ev.device == DeviceType::CPU) ? "CPU" :
                              (ev.device == DeviceType::Metal) ? "Metal" :
                              (ev.device == DeviceType::CUDA) ? "CUDA" : "Auto";
        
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
            advisory = "Recommendation: Route to GPU (>5x speedup expected)";
        } else if (ev.device != DeviceType::CPU && total_elements < 1024) {
            advisory = "Recommendation: Route to CPU (avoid kernel launch overhead)";
        } else {
            advisory = "Optimal placement confirmed";
        }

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
    ss << "Hardware Characteristics:\n";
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

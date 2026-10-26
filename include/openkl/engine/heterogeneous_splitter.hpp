#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include "openkl/device/stream.hpp"
#include <vector>
#include <memory>
#include <string>
#include <future>
#include <mutex>
#include <chrono>
#include <cmath>
#include <algorithm>

namespace openkl {
namespace engine {

struct SplitConfig {
    double alpha = 0.70;                        // Proportion allocated to GPU [0.0, 1.0] (default 70% GPU, 30% CPU)
    bool auto_calibrate = true;                 // Dynamically tune alpha based on runtime completion latencies
    size_t min_elements_for_split = 65536;      // Below this element threshold, splitting overhead exceeds benefit
    size_t min_gemm_m_for_split = 128;          // Minimum M dimension required to partition GEMM
};

struct SplitStats {
    uint64_t total_split_ops = 0;
    uint64_t gemm_split_ops = 0;
    uint64_t binary_split_ops = 0;
    uint64_t reduction_split_ops = 0;
    uint64_t total_elements_gpu = 0;
    uint64_t total_elements_cpu = 0;
    double last_alpha = 0.70;
    double last_cpu_duration_ms = 0.0;
    double last_gpu_duration_ms = 0.0;
    double speedup_ratio = 1.0;
};

struct IndexSplit1D {
    int64_t gpu_start = 0;
    int64_t gpu_count = 0;
    int64_t cpu_start = 0;
    int64_t cpu_count = 0;
    int64_t total = 0;
    double effective_alpha = 0.0;
};

struct IndexSplit2D {
    int64_t gpu_row_start = 0;
    int64_t gpu_row_count = 0;
    int64_t cpu_row_start = 0;
    int64_t cpu_row_count = 0;
    int64_t total_rows = 0;
    int64_t cols = 0;
    double effective_alpha = 0.0;
};

struct IndexSplit3D {
    int64_t gpu_batch_start = 0;
    int64_t gpu_batch_count = 0;
    int64_t cpu_batch_start = 0;
    int64_t cpu_batch_count = 0;
    int64_t total_batches = 0;
    int64_t rows = 0;
    int64_t cols = 0;
    double effective_alpha = 0.0;
};

// Asynchronous Fence Synchronization Barrier for Heterogeneous Co-Execution
class CoExecutionFence {
public:
    CoExecutionFence() = default;
    ~CoExecutionFence() { wait_all(); }

    void add_future(std::future<void> fut) {
        futures_.push_back(std::move(fut));
    }

    void wait_all() {
        for (auto& fut : futures_) {
            if (fut.valid()) {
                fut.wait();
            }
        }
        futures_.clear();
    }

    bool is_completed() const {
        for (const auto& fut : futures_) {
            if (fut.valid() && fut.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                return false;
            }
        }
        return true;
    }

private:
    std::vector<std::future<void>> futures_;
};

// Simultaneous Heterogeneous CPU + GPU Workload Splitter
class HeterogeneousSplitter {
public:
    static HeterogeneousSplitter& instance();

    // Configuration
    void set_split_ratio(double alpha);
    double get_split_ratio() const;

    void set_auto_calibrate(bool enable);
    bool is_auto_calibrate() const;

    void set_min_split_thresholds(size_t min_elements, size_t min_gemm_m);
    void reset();

    // Telemetry & Statistics
    SplitStats get_stats() const;
    void reset_stats();

    // Workload Partitioning
    IndexSplit1D split_1d(int64_t total_elements, double custom_alpha = -1.0) const;
    IndexSplit2D split_2d(int64_t rows, int64_t cols, double custom_alpha = -1.0) const;
    IndexSplit3D split_3d(int64_t batches, int64_t rows, int64_t cols, double custom_alpha = -1.0) const;

    // Runtime Dynamic Calibration
    void report_execution_times(double cpu_ms, double gpu_ms, int64_t cpu_elems, int64_t gpu_elems);
    double calibrate(size_t warmup_m = 1024, size_t warmup_k = 1024, size_t warmup_n = 1024);

    // Predicates
    bool should_split_gemm(int64_t M, int64_t K, int64_t N) const;
    bool should_split_elementwise(size_t total_elements) const;

    // High-Level Co-Execution Engines
    std::shared_ptr<NDArray> matmul_split(const NDArray& a, const NDArray& b, double custom_alpha = -1.0);
    std::shared_ptr<NDArray> elementwise_binary_split(const NDArray& a, const NDArray& b, const std::string& op, double custom_alpha = -1.0);
    std::shared_ptr<NDArray> elementwise_unary_split(const NDArray& a, const std::string& op, double custom_alpha = -1.0);
    double reduction_sum_split(const NDArray& a, double custom_alpha = -1.0);

private:
    HeterogeneousSplitter();
    mutable std::mutex mutex_;
    SplitConfig config_;
    SplitStats stats_;
};

} // namespace engine
} // namespace openkl

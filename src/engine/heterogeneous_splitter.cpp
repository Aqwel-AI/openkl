#include "openkl/engine/heterogeneous_splitter.hpp"
#include "openkl/device/context.hpp"

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif

#include <iostream>
#include <cstring>
#include <thread>

namespace openkl {
namespace engine {

HeterogeneousSplitter::HeterogeneousSplitter() {
    config_ = SplitConfig{};
    stats_ = SplitStats{};
}

HeterogeneousSplitter& HeterogeneousSplitter::instance() {
    static HeterogeneousSplitter s_instance;
    return s_instance;
}

void HeterogeneousSplitter::set_split_ratio(double alpha) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.alpha = std::clamp(alpha, 0.0, 1.0);
    stats_.last_alpha = config_.alpha;
}

double HeterogeneousSplitter::get_split_ratio() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.alpha;
}

void HeterogeneousSplitter::set_auto_calibrate(bool enable) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.auto_calibrate = enable;
}

bool HeterogeneousSplitter::is_auto_calibrate() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.auto_calibrate;
}

void HeterogeneousSplitter::set_min_split_thresholds(size_t min_elements, size_t min_gemm_m) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.min_elements_for_split = min_elements;
    config_.min_gemm_m_for_split = min_gemm_m;
}

void HeterogeneousSplitter::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = SplitConfig{};
    stats_ = SplitStats{};
}

SplitStats HeterogeneousSplitter::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void HeterogeneousSplitter::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_ = SplitStats{};
    stats_.last_alpha = config_.alpha;
}

IndexSplit1D HeterogeneousSplitter::split_1d(int64_t total_elements, double custom_alpha) const {
    IndexSplit1D res;
    res.total = total_elements;
    if (total_elements <= 0) {
        return res;
    }

    double a = (custom_alpha >= 0.0 && custom_alpha <= 1.0) ? custom_alpha : config_.alpha;
    res.effective_alpha = a;

    int64_t gpu_count = static_cast<int64_t>(std::round(static_cast<double>(total_elements) * a));
    gpu_count = std::clamp(gpu_count, static_cast<int64_t>(0), total_elements);

    res.gpu_start = 0;
    res.gpu_count = gpu_count;
    res.cpu_start = gpu_count;
    res.cpu_count = total_elements - gpu_count;
    return res;
}

IndexSplit2D HeterogeneousSplitter::split_2d(int64_t rows, int64_t cols, double custom_alpha) const {
    IndexSplit2D res;
    res.total_rows = rows;
    res.cols = cols;
    if (rows <= 0 || cols <= 0) {
        return res;
    }

    double a = (custom_alpha >= 0.0 && custom_alpha <= 1.0) ? custom_alpha : config_.alpha;
    res.effective_alpha = a;

    int64_t gpu_rows = static_cast<int64_t>(std::round(static_cast<double>(rows) * a));
    gpu_rows = std::clamp(gpu_rows, static_cast<int64_t>(0), rows);

    res.gpu_row_start = 0;
    res.gpu_row_count = gpu_rows;
    res.cpu_row_start = gpu_rows;
    res.cpu_row_count = rows - gpu_rows;
    return res;
}

IndexSplit3D HeterogeneousSplitter::split_3d(int64_t batches, int64_t rows, int64_t cols, double custom_alpha) const {
    IndexSplit3D res;
    res.total_batches = batches;
    res.rows = rows;
    res.cols = cols;
    if (batches <= 0 || rows <= 0 || cols <= 0) {
        return res;
    }

    double a = (custom_alpha >= 0.0 && custom_alpha <= 1.0) ? custom_alpha : config_.alpha;
    res.effective_alpha = a;

    int64_t gpu_batches = static_cast<int64_t>(std::round(static_cast<double>(batches) * a));
    gpu_batches = std::clamp(gpu_batches, static_cast<int64_t>(0), batches);

    res.gpu_batch_start = 0;
    res.gpu_batch_count = gpu_batches;
    res.cpu_batch_start = gpu_batches;
    res.cpu_batch_count = batches - gpu_batches;
    return res;
}

void HeterogeneousSplitter::report_execution_times(double cpu_ms, double gpu_ms, int64_t cpu_elems, int64_t gpu_elems) {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.total_split_ops++;
    stats_.total_elements_cpu += cpu_elems;
    stats_.total_elements_gpu += gpu_elems;
    stats_.last_cpu_duration_ms = cpu_ms;
    stats_.last_gpu_duration_ms = gpu_ms;

    double max_t = std::max(cpu_ms, gpu_ms);
    if (max_t > 0.0 && (cpu_ms > 0.0 && gpu_ms > 0.0)) {
        double est_single = cpu_ms + gpu_ms;
        double speedup = est_single / (max_t * 1.5);
        stats_.speedup_ratio = std::max(1.0, speedup);
    }

    if (!config_.auto_calibrate || cpu_ms <= 0.0 || gpu_ms <= 0.0) {
        return;
    }

    // Dynamic negative-feedback calibration:
    // If GPU took noticeably longer than CPU, shift workload toward CPU (reduce alpha)
    // If CPU took noticeably longer than GPU, shift workload toward GPU (increase alpha)
    double ratio = gpu_ms / (cpu_ms + 1e-6);
    if (ratio > 1.08) {
        double step = 0.02 * std::min(ratio - 1.0, 1.5);
        config_.alpha = std::max(0.10, config_.alpha - step);
    } else if (ratio < 0.92) {
        double step = 0.02 * std::min((1.0 / ratio) - 1.0, 1.5);
        config_.alpha = std::min(0.90, config_.alpha + step);
    }
    stats_.last_alpha = config_.alpha;
}

double HeterogeneousSplitter::calibrate(size_t warmup_m, size_t warmup_k, size_t warmup_n) {
    auto a = NDArray::ones({static_cast<int64_t>(warmup_m), static_cast<int64_t>(warmup_k)}, DataType::Float32, DeviceType::CPU);
    auto b = NDArray::ones({static_cast<int64_t>(warmup_k), static_cast<int64_t>(warmup_n)}, DataType::Float32, DeviceType::CPU);
    auto c_cpu = NDArray::zeros({static_cast<int64_t>(warmup_m), static_cast<int64_t>(warmup_n)}, DataType::Float32, DeviceType::CPU);
    auto c_gpu = NDArray::zeros({static_cast<int64_t>(warmup_m), static_cast<int64_t>(warmup_n)}, DataType::Float32, DeviceType::CPU);

    const float* a_ptr = a->data<float>();
    const float* b_ptr = b->data<float>();
    float* c_cpu_ptr = c_cpu->data<float>();
    float* c_gpu_ptr = c_gpu->data<float>();

    // 1. Warmup & measure CPU
    auto t0_cpu = std::chrono::high_resolution_clock::now();
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(warmup_m), static_cast<int>(warmup_n), static_cast<int>(warmup_k),
                1.0f, a_ptr, static_cast<int>(warmup_k),
                b_ptr, static_cast<int>(warmup_n),
                0.0f, c_cpu_ptr, static_cast<int>(warmup_n));
#else
    for (size_t i = 0; i < warmup_m; ++i) {
        for (size_t j = 0; j < warmup_n; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < warmup_k; ++k) {
                sum += a_ptr[i * warmup_k + k] * b_ptr[k * warmup_n + j];
            }
            c_cpu_ptr[i * warmup_n + j] = sum;
        }
    }
#endif
    auto t1_cpu = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1_cpu - t0_cpu).count();

    // 2. Warmup & measure GPU
    double gpu_ms = cpu_ms;
#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available()) {
        auto t0_gpu = std::chrono::high_resolution_clock::now();
        metal::matmul_float(a_ptr, b_ptr, c_gpu_ptr, warmup_m, warmup_k, warmup_n);
        auto t1_gpu = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(t1_gpu - t0_gpu).count();
    }
#endif

    // Compute optimal alpha:
    // Rate_GPU = Flops / GPU_ms, Rate_CPU = Flops / CPU_ms
    // alpha* = Rate_GPU / (Rate_GPU + Rate_CPU) = CPU_ms / (CPU_ms + GPU_ms)
    double optimal_alpha = 0.70;
    if (cpu_ms > 0.0 && gpu_ms > 0.0) {
        optimal_alpha = cpu_ms / (cpu_ms + gpu_ms);
        optimal_alpha = std::clamp(optimal_alpha, 0.15, 0.85);
    }

    set_split_ratio(optimal_alpha);
    return optimal_alpha;
}

bool HeterogeneousSplitter::should_split_gemm(int64_t M, int64_t K, int64_t N) const {
    (void)K; (void)N;
    return static_cast<size_t>(M) >= config_.min_gemm_m_for_split;
}

bool HeterogeneousSplitter::should_split_elementwise(size_t total_elements) const {
    return total_elements >= config_.min_elements_for_split;
}

std::shared_ptr<NDArray> HeterogeneousSplitter::matmul_split(const NDArray& a, const NDArray& b, double custom_alpha) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("matmul_split requires 2D matrices");
    }
    int64_t M = a.shape()[0];
    int64_t K_a = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];

    if (K_a != K_b) {
        throw std::invalid_argument("matmul_split: inner dimension mismatch");
    }
    int64_t K = K_a;

    DataType orig_dt = (a.dtype() == DataType::Float64 || b.dtype() == DataType::Float64) ?
                       DataType::Float64 : DataType::Float32;

    auto a_cast = (a.dtype() == DataType::Float32 && a.is_c_contiguous()) ?
                  std::const_pointer_cast<NDArray>(a.shared_from_this()) : a.astype(DataType::Float32, false);
    auto b_cast = (b.dtype() == DataType::Float32 && b.is_c_contiguous()) ?
                  std::const_pointer_cast<NDArray>(b.shared_from_this()) : b.astype(DataType::Float32, false);

    auto out = NDArray::create({M, N}, DataType::Float32, DeviceType::CPU, false);

    IndexSplit2D split = split_2d(M, N, custom_alpha);

    int64_t gpu_rows = split.gpu_row_count;
    int64_t cpu_rows = split.cpu_row_count;

    // Boundary conditions: if 100% CPU or 100% GPU
    if (gpu_rows == 0 || cpu_rows == 0) {
        if (gpu_rows == 0) {
            // Pure CPU
#ifdef __APPLE__
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                        1.0f, a_cast->data<float>(), static_cast<int>(K),
                        b_cast->data<float>(), static_cast<int>(N),
                        0.0f, out->data<float>(), static_cast<int>(N));
#else
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    float sum = 0.0f;
                    for (int64_t k = 0; k < K; ++k) sum += a_cast->data<float>()[r * K + k] * b_cast->data<float>()[k * N + c];
                    out->data<float>()[r * N + c] = sum;
                }
            }
#endif
            if (orig_dt == DataType::Float64) {
                return out->astype(DataType::Float64, false);
            }
            return out;
        } else {
#ifdef OPENKL_ENABLE_METAL
            if (metal::is_available()) {
                metal::matmul_float(a_cast->data<float>(), b_cast->data<float>(), out->data<float>(), M, K, N);
            }
#endif
            if (orig_dt == DataType::Float64) {
                return out->astype(DataType::Float64, false);
            }
            return out;
        }
    }

    const float* a_f32 = a_cast->data<float>();
    const float* b_f32 = b_cast->data<float>();
    float* out_f32 = out->data<float>();

    double cpu_ms = 0.0;
    double gpu_ms = 0.0;

    CoExecutionFence fence;

    // Asynchronous GPU worker
    auto fut_gpu = std::async(std::launch::async, [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
#ifdef OPENKL_ENABLE_METAL
        if (metal::is_available()) {
            metal::matmul_float(a_f32, b_f32, out_f32, gpu_rows, K, N);
        } else {
            // Simulated GPU thread
            for (int64_t r = 0; r < gpu_rows; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    float sum = 0.0f;
                    for (int64_t k = 0; k < K; ++k) sum += a_f32[r * K + k] * b_f32[k * N + c];
                    out_f32[r * N + c] = sum;
                }
            }
        }
#else
        for (int64_t r = 0; r < gpu_rows; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k) sum += a_f32[r * K + k] * b_f32[k * N + c];
                out_f32[r * N + c] = sum;
            }
        }
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_gpu));

    // Simultaneous CPU worker on disjoint sub-grid
    auto fut_cpu = std::async(std::launch::async, [&]() {
        auto t0 = std::chrono::high_resolution_clock::now();
        const float* a_cpu_sub = a_f32 + (gpu_rows * K);
        float* out_cpu_sub = out_f32 + (gpu_rows * N);

#ifdef __APPLE__
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(cpu_rows), static_cast<int>(N), static_cast<int>(K),
                    1.0f, a_cpu_sub, static_cast<int>(K),
                    b_f32, static_cast<int>(N),
                    0.0f, out_cpu_sub, static_cast<int>(N));
#else
        for (int64_t r = 0; r < cpu_rows; ++r) {
            for (int64_t c = 0; c < N; ++c) {
                float sum = 0.0f;
                for (int64_t k = 0; k < K; ++k) sum += a_cpu_sub[r * K + k] * b_f32[k * N + c];
                out_cpu_sub[r * N + c] = sum;
            }
        }
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_cpu));

    // Wait for co-execution completion at synchronization fence barrier
    fence.wait_all();

    report_execution_times(cpu_ms, gpu_ms, cpu_rows * N, gpu_rows * N);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.gemm_split_ops++;
    }

    if (orig_dt == DataType::Float64) {
        return out->astype(DataType::Float64, false);
    }
    return out;
}

std::shared_ptr<NDArray> HeterogeneousSplitter::elementwise_binary_split(const NDArray& a, const NDArray& b, const std::string& op, double custom_alpha) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("elementwise_binary_split requires identical shapes");
    }

    DataType orig_dt = (a.dtype() == DataType::Float64 || b.dtype() == DataType::Float64) ?
                       DataType::Float64 : DataType::Float32;

    size_t total = a.size();
    auto a_cast = a.astype(DataType::Float32, false);
    auto b_cast = b.astype(DataType::Float32, false);
    auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU, false);

    IndexSplit1D split = split_1d(static_cast<int64_t>(total), custom_alpha);
    int64_t gpu_count = split.gpu_count;
    int64_t cpu_count = split.cpu_count;

    const float* a_ptr = a_cast->data<float>();
    const float* b_ptr = b_cast->data<float>();
    float* out_ptr = out->data<float>();

    auto cpu_binary_range = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            if (op == "sub" || op == "subtract" || op == "-") out_ptr[i] = a_ptr[i] - b_ptr[i];
            else if (op == "mul" || op == "multiply" || op == "*") out_ptr[i] = a_ptr[i] * b_ptr[i];
            else if (op == "div" || op == "divide" || op == "/") out_ptr[i] = a_ptr[i] / b_ptr[i];
            else out_ptr[i] = a_ptr[i] + b_ptr[i];
        }
    };

    double cpu_ms = 0.0;
    double gpu_ms = 0.0;

    CoExecutionFence fence;

    // Asynchronous GPU worker
    auto fut_gpu = std::async(std::launch::async, [&]() {
        if (gpu_count <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
#ifdef OPENKL_ENABLE_METAL
        if (metal::is_available()) {
            if (op == "add" || op == "+") {
                metal::add_float(a_ptr, b_ptr, out_ptr, gpu_count);
            } else if (op == "sub" || op == "subtract" || op == "-") {
                metal::subtract_float(a_ptr, b_ptr, out_ptr, gpu_count);
            } else if (op == "mul" || op == "multiply" || op == "*") {
                metal::multiply_float(a_ptr, b_ptr, out_ptr, gpu_count);
            } else if (op == "div" || op == "divide" || op == "/") {
                metal::divide_float(a_ptr, b_ptr, out_ptr, gpu_count);
            } else {
                for (int64_t i = 0; i < gpu_count; ++i) out_ptr[i] = a_ptr[i] + b_ptr[i];
            }
        } else {
            cpu_binary_range(0, gpu_count);
        }
#else
        cpu_binary_range(0, gpu_count);
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_gpu));

    // Simultaneous CPU worker
    auto fut_cpu = std::async(std::launch::async, [&]() {
        if (cpu_count <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        int64_t offset = gpu_count;
        if (op == "add" || op == "+") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = a_ptr[i] + b_ptr[i];
        } else if (op == "sub" || op == "subtract" || op == "-") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = a_ptr[i] - b_ptr[i];
        } else if (op == "mul" || op == "multiply" || op == "*") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = a_ptr[i] * b_ptr[i];
        } else if (op == "div" || op == "divide" || op == "/") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = a_ptr[i] / b_ptr[i];
        } else {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = a_ptr[i] + b_ptr[i];
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_cpu));

    fence.wait_all();

    report_execution_times(cpu_ms, gpu_ms, cpu_count, gpu_count);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.binary_split_ops++;
    }

    if (orig_dt == DataType::Float64) {
        return out->astype(DataType::Float64, false);
    }
    return out;
}

std::shared_ptr<NDArray> HeterogeneousSplitter::elementwise_unary_split(const NDArray& a, const std::string& op, double custom_alpha) {
    size_t total = a.size();
    auto a_cast = a.astype(DataType::Float32, false);
    auto out = NDArray::create(a.shape(), DataType::Float32, DeviceType::CPU, false);

    IndexSplit1D split = split_1d(static_cast<int64_t>(total), custom_alpha);
    int64_t gpu_count = split.gpu_count;
    int64_t cpu_count = split.cpu_count;

    const float* a_ptr = a_cast->data<float>();
    float* out_ptr = out->data<float>();

    auto cpu_unary_range = [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            if (op == "sqrt") out_ptr[i] = std::sqrt(a_ptr[i]);
            else if (op == "exp") out_ptr[i] = std::exp(a_ptr[i]);
            else if (op == "log") out_ptr[i] = std::log(a_ptr[i]);
            else out_ptr[i] = std::abs(a_ptr[i]);
        }
    };

    double cpu_ms = 0.0;
    double gpu_ms = 0.0;

    CoExecutionFence fence;

    // Asynchronous GPU worker
    auto fut_gpu = std::async(std::launch::async, [&]() {
        if (gpu_count <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
#ifdef OPENKL_ENABLE_METAL
        if (metal::is_available()) {
            if (op == "abs") {
                metal::abs_float(a_ptr, out_ptr, gpu_count);
            } else if (op == "sqrt") {
                metal::sqrt_float(a_ptr, out_ptr, gpu_count);
            } else if (op == "exp") {
                metal::exp_float(a_ptr, out_ptr, gpu_count);
            } else if (op == "log") {
                metal::log_float(a_ptr, out_ptr, gpu_count);
            } else {
                for (int64_t i = 0; i < gpu_count; ++i) out_ptr[i] = std::abs(a_ptr[i]);
            }
        } else {
            cpu_unary_range(0, gpu_count);
        }
#else
        cpu_unary_range(0, gpu_count);
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_gpu));

    // Simultaneous CPU worker
    auto fut_cpu = std::async(std::launch::async, [&]() {
        if (cpu_count <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        int64_t offset = gpu_count;
        if (op == "abs") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = std::abs(a_ptr[i]);
        } else if (op == "sqrt") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = std::sqrt(a_ptr[i]);
        } else if (op == "exp") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = std::exp(a_ptr[i]);
        } else if (op == "log") {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = std::log(a_ptr[i]);
        } else {
            for (int64_t i = offset; i < offset + cpu_count; ++i) out_ptr[i] = std::abs(a_ptr[i]);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_cpu));

    fence.wait_all();

    report_execution_times(cpu_ms, gpu_ms, cpu_count, gpu_count);
    return out;
}

double HeterogeneousSplitter::reduction_sum_split(const NDArray& a, double custom_alpha) {
    size_t total = a.size();
    auto a_cast = a.astype(DataType::Float32, false);

    IndexSplit1D split = split_1d(static_cast<int64_t>(total), custom_alpha);
    int64_t gpu_count = split.gpu_count;
    int64_t cpu_count = split.cpu_count;

    const float* a_ptr = a_cast->data<float>();

    double sum_gpu = 0.0;
    double sum_cpu = 0.0;
    double cpu_ms = 0.0;
    double gpu_ms = 0.0;

    CoExecutionFence fence;

    auto fut_gpu = std::async(std::launch::async, [&]() {
        if (gpu_count <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
#ifdef OPENKL_ENABLE_METAL
        if (metal::is_available()) {
            sum_gpu = metal::sum_float(a_ptr, gpu_count);
        } else {
            for (int64_t i = 0; i < gpu_count; ++i) sum_gpu += a_ptr[i];
        }
#else
        for (int64_t i = 0; i < gpu_count; ++i) sum_gpu += a_ptr[i];
#endif
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_gpu));

    auto fut_cpu = std::async(std::launch::async, [&]() {
        if (cpu_count <= 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();
        int64_t offset = gpu_count;
        double s = 0.0;
        for (int64_t i = offset; i < offset + cpu_count; ++i) s += a_ptr[i];
        sum_cpu = s;
        auto t1 = std::chrono::high_resolution_clock::now();
        cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    });
    fence.add_future(std::move(fut_cpu));

    fence.wait_all();

    report_execution_times(cpu_ms, gpu_ms, cpu_count, gpu_count);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.reduction_split_ops++;
    }

    return sum_gpu + sum_cpu;
}

} // namespace engine
} // namespace openkl

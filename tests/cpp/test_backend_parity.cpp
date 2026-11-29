// Native backend conformance tests. Do not use Engine::Auto: it may fall back.
#include "openkl/compute/engine.hpp"
#include "core/cpu_engine.hpp"
#include "openkl/device/stream.hpp"
#include "openkl/device/profiler.hpp"
#ifdef OPENKL_ENABLE_METAL
#include "metal/metal_engine.h"
#endif
#ifdef OPENKL_ENABLE_CUDA
#include "cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "hip/hip_engine.h"
#endif
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace openkl;
using Values = std::vector<float>;
using Reduce = std::function<double(const Values&)>;
using Binary = std::function<void(const Values&, const Values&, Values&)>;
struct Backend {
    Reduce sum, min, max;
    std::function<double(const std::vector<int32_t>&)> sum_int32;
    std::function<double(const std::vector<int64_t>&)> sum_int64;
    std::vector<Binary> binary;
    std::function<void(const Values&, const Values&, std::vector<uint8_t>&)> greater;
};

static auto column(const Values& values) {
    return Column::from_vector(values, DeviceType::CPU);
}

static Backend cpu_backend() {
    Backend b;
    b.sum_int32 = [](const std::vector<int32_t>& a) { return cpu::sum(*Column::from_vector(a, DeviceType::CPU)); };
    b.sum_int64 = [](const std::vector<int64_t>& a) { return cpu::sum(*Column::from_vector(a, DeviceType::CPU)); };
    b.sum = [](const Values& a) { return cpu::sum(*column(a)); };
    b.min = [](const Values& a) { return cpu::min(*column(a)); };
    b.max = [](const Values& a) { return cpu::max(*column(a)); };
    for (auto fn : {cpu::add, cpu::subtract, cpu::multiply, cpu::divide}) {
        b.binary.push_back([fn](const Values& a, const Values& c, Values& out) {
            auto result = fn(*column(a), *column(c));
            if (!out.empty()) std::copy_n(result->data<float>(), out.size(), out.data());
        });
    }
    b.greater = [](const Values& a, const Values& c, std::vector<uint8_t>& out) {
        auto result = cpu::greater_than(*column(a), *column(c));
        if (!out.empty()) std::copy_n(result->data<uint8_t>(), out.size(), out.data());
    };
    return b;
}

// Calls backend entry points directly, including for arrays below auto thresholds.
#define GPU_BACKEND(NS) \
    Backend b; \
    b.sum_int32 = [](const std::vector<int32_t>& a) { return NS::sum_int32(a.data(), a.size()); }; \
    b.sum_int64 = [](const std::vector<int64_t>& a) { return NS::sum_int64(a.data(), a.size()); }; \
    b.sum = [](const Values& a) { return NS::sum_float(a.data(), a.size()); }; \
    b.min = [](const Values& a) { return NS::min_float(a.data(), a.size()); }; \
    b.max = [](const Values& a) { return NS::max_float(a.data(), a.size()); }; \
    b.binary = { \
        [](const Values& a, const Values& c, Values& out) { NS::add_float(a.data(), c.data(), out.data(), a.size()); }, \
        [](const Values& a, const Values& c, Values& out) { NS::subtract_float(a.data(), c.data(), out.data(), a.size()); }, \
        [](const Values& a, const Values& c, Values& out) { NS::multiply_float(a.data(), c.data(), out.data(), a.size()); }, \
        [](const Values& a, const Values& c, Values& out) { NS::divide_float(a.data(), c.data(), out.data(), a.size()); } \
    }; \
    b.greater = [](const Values& a, const Values& c, std::vector<uint8_t>& out) { \
        NS::greater_than_binary_float(a.data(), c.data(), out.data(), a.size()); \
    }; \
    return b;

#ifdef OPENKL_ENABLE_METAL
static Backend metal_backend() { GPU_BACKEND(metal) }
#endif
#ifdef OPENKL_ENABLE_CUDA
static Backend cuda_backend() { GPU_BACKEND(cuda) }
#endif
#ifdef OPENKL_ENABLE_HIP
static Backend hip_backend() { GPU_BACKEND(hip) }
#endif
#undef GPU_BACKEND

static void near(double actual, double expected, const std::string& label,
                 double absolute = 1e-5, double relative = 2e-5) {
    if (std::isnan(expected) ? std::isnan(actual) :
        std::isinf(expected) ? actual == expected :
        std::isfinite(actual) && std::abs(actual - expected) <= absolute + relative * std::abs(expected)) return;
    throw std::runtime_error(label + ": expected " + std::to_string(expected) +
                             ", got " + std::to_string(actual));
}

static void check_binary(const Backend& b, const Values& a, const Values& c) {
    const char* names[] = {"add", "subtract", "multiply", "divide"};
    for (size_t op = 0; op < b.binary.size(); ++op) {
        Values out(a.size(), std::numeric_limits<float>::quiet_NaN());
        b.binary[op](a, c, out);
        for (size_t i = 0; i < a.size(); ++i) {
            float expected = op == 0 ? a[i] + c[i] : op == 1 ? a[i] - c[i] :
                             op == 2 ? a[i] * c[i] : a[i] / c[i];
            near(out[i], expected, std::string(names[op]) + " index=" + std::to_string(i));
            if (expected == 0 && std::signbit(out[i]) != std::signbit(expected))
                throw std::runtime_error(std::string(names[op]) + ": signed zero mismatch");
        }
    }
    std::vector<uint8_t> mask(a.size(), 0xff);
    b.greater(a, c, mask);
    for (size_t i = 0; i < a.size(); ++i)
        if (mask[i] != static_cast<uint8_t>(a[i] > c[i]))
            throw std::runtime_error("greater_than index=" + std::to_string(i));
}

static void check_finite(const Backend& b, size_t n) {
    std::mt19937 rng(12345);
    Values a(n), c(n);
    long double total = 0;
    // Binary fractions give an exactly representable sum for these sizes.
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<float>(static_cast<int>(rng() % 129) - 64) / 8;
        c[i] = static_cast<float>(1 + rng() % 32) / 8;
        total += a[i];
    }
    near(b.sum(a), static_cast<double>(total), "sum", 0, 0);
    near(b.min(a), n ? *std::min_element(a.begin(), a.end()) : NAN, "min", 0, 0);
    near(b.max(a), n ? *std::max_element(a.begin(), a.end()) : NAN, "max", 0, 0);
    check_binary(b, a, c);
}

template <typename T> static void check_cpu_dtype(const std::vector<T>& values) {
    auto col = Column::from_vector(values, DeviceType::CPU);
    long double total = 0;
    for (T value : values) total += value;
    near(Engine::sum(*col, DeviceType::CPU), static_cast<double>(total), "typed sum", 0, 0);
    near(Engine::min(*col, DeviceType::CPU), static_cast<double>(*std::min_element(values.begin(), values.end())), "typed min", 0, 0);
    near(Engine::max(*col, DeviceType::CPU), static_cast<double>(*std::max_element(values.begin(), values.end())), "typed max", 0, 0);
}

#if defined(OPENKL_ENABLE_CUDA) || defined(OPENKL_ENABLE_HIP)
static void check_pinned_transfers(const Backend& backend, void (*enable)(bool),
                                   MemoryPoolStats (*stats)(), void (*trim)()) {
    struct Reset { void (*enable)(bool); ~Reset() { enable(false); } } reset{enable};
    trim();
    // Above the two-slot threshold, with enough chunks to reuse a slot and an odd tail.
    for (size_t n : {size_t{65539}, size_t{3 * 262144 + 17}}) {
        Values a(n, 1), b(n, 2), out(n, NAN);
        enable(true);
        backend.binary[0](a, b, out);
        for (float x : out) near(x, 3, "pinned result", 0, 0);
        auto pinned = stats();
        if (!pinned.allocations || pinned.active_bytes || pinned.cached_bytes > 32 * 1024 * 1024)
            throw std::runtime_error("pinned transfer allocation or accounting failed");
        // Aliased output must use the safe non-pipelined path.
        backend.binary[0](a, b, a);
        for (float x : a) near(x, 3, "aliased result", 0, 0);
        enable(false);
        backend.binary[0](a, b, out);
        for (float x : out) near(x, 5, "pageable result", 0, 0);
    }
}
#endif

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--require")) {
        std::cerr << "Usage: openkl_backend_parity cpu|metal|cuda|hip [--require]\n";
        return 1;
    }
    const std::string name = argv[1];
    Backend backend;
    bool available = false;
    if (name == "cpu") { backend = cpu_backend(); available = true; }
    else if (name == "metal") {
#ifdef OPENKL_ENABLE_METAL
        if (metal::is_available()) { backend = metal_backend(); available = true; }
#endif
    } else if (name == "cuda") {
#ifdef OPENKL_ENABLE_CUDA
        if (cuda::is_available()) { backend = cuda_backend(); available = true; }
#endif
    } else if (name == "hip") {
#ifdef OPENKL_ENABLE_HIP
        if (hip::is_available()) { backend = hip_backend(); available = true; }
#endif
    } else { std::cerr << "Unknown backend: " << name << '\n'; return 1; }
    if (!available) {
        std::cout << "SKIP: " << name << " was not compiled or has no available device\n";
        return argc == 3 ? 1 : 77;
    }
    size_t failures = 0, cases = 0;
    auto run = [&](const std::string& label, const std::function<void()>& test) {
        ++cases;
        try { test(); }
        catch (const std::exception& e) {
            ++failures;
            std::cerr << "FAIL " << name << '/' << label << ": " << e.what() << '\n';
        }
    };
    for (size_t n : {0, 1, 3, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 4099})
        run("finite n=" + std::to_string(n), [&] { check_finite(backend, n); });
    run("IEEE arithmetic", [&] {
        const float inf = std::numeric_limits<float>::infinity();
        check_binary(backend, {NAN, inf, -inf, 0.0f, -0.0f, 1.0f}, {1, 2, 2, -2, 2, 0});
        near(backend.sum({1, NAN, 2}), NAN, "NaN sum");
        near(backend.sum({1, inf}), inf, "infinity sum");
        near(backend.sum({inf, -inf}), NAN, "opposite infinities sum");
    });
    run("NaN extrema", [&] {
        for (const Values& values : {Values{NAN, 1, 2}, Values{1, NAN, 2}, Values{1, 2, NAN}, Values{NAN, NAN}}) {
            near(backend.min(values), NAN, "NaN min");
            near(backend.max(values), NAN, "NaN max");
        }
    });
    run("Int32 widened sum", [&] {
        std::vector<int32_t> values(1025, INT32_MAX);
        near(backend.sum_int32(values), static_cast<double>(INT32_MAX) * values.size(), "wide positive sum", 0, 0);
        values.assign(257, INT32_MIN);
        near(backend.sum_int32(values), static_cast<double>(INT32_MIN) * values.size(), "wide negative sum", 0, 0);
    });
    run("Int64 cancellation", [&] {
        near(backend.sum_int64({INT64_MAX, 1, -INT64_MAX}), 1, "wide cancellation", 0, 0);
        near(backend.sum_int64({INT64_MIN, -1, INT64_MAX}), -2, "negative cancellation", 0, 0);
    });
    if (name != "cpu") run("native stream routing", [&] {
        auto stream = Stream::create(name == "metal" ? DeviceType::Metal : name == "hip" ? DeviceType::HIP : DeviceType::CUDA);
        if (!stream->native_handle()) throw std::runtime_error("stream has no native handle");
        auto values = std::make_shared<Values>(4099, 1.0f);
        auto result = std::make_shared<double>(-1);
        stream->launch([&, values, result] { *result = backend.sum(*values); });
        auto event = Event::create(stream->device());
        stream->record_event(event);
        stream->synchronize(); event->synchronize();
        near(*result, 4099, "native stream sum", 0, 0);
    });
#ifdef OPENKL_ENABLE_CUDA
    if (name == "cuda") run("pinned transfer and pageable fallback", [&] {
        check_pinned_transfers(backend, cuda::set_pinned_transfers_enabled,
                               cuda::pinned_transfer_pool_stats, cuda::trim_temporary_pools);
    });
#endif
#ifdef OPENKL_ENABLE_HIP
    if (name == "hip") run("pinned transfer and pageable fallback", [&] {
        check_pinned_transfers(backend, hip::set_pinned_transfers_enabled,
                               hip::pinned_transfer_pool_stats, hip::trim_temporary_pools);
    });
#endif
#ifdef OPENKL_ENABLE_METAL
    if (name == "metal") run("pool reuse and hardware diagnostics", [&] {
        metal::trim_scratch_pool();
        Values values(4099, 1.0f);
        metal::sum_float(values.data(), values.size());
        auto warm = metal::scratch_pool_stats();
        auto& profiler = DeviceProfiler::instance();
        profiler.clear(); profiler.start();
        metal::sum_float(values.data(), values.size());
        profiler.stop();
        auto reused = metal::scratch_pool_stats();
        if (reused.allocations != warm.allocations || reused.hits <= warm.hits || reused.active_bytes)
            throw std::runtime_error("warm operation did not reuse scratch storage");
        auto events = profiler.events();
        if (events.size() != 1 || events[0].device != DeviceType::Metal || !events[0].transfer_bytes_known ||
            events[0].bytes_transferred != values.size() * sizeof(float))
            throw std::runtime_error("native operation diagnostics are inaccurate");
    });
    if (name == "metal") run("rectangular matrix multiply", [&] {
        Values a = {1, 2, 3, 4, 5, 6}, b = {1, 2, 3, 4, 5, 6}, out(4, NAN);
        metal::matmul_float(a.data(), b.data(), out.data(), 2, 3, 2);
        Values expected = {22, 28, 49, 64};
        for (size_t i = 0; i < out.size(); ++i) near(out[i], expected[i], "GEMM");
    });
#endif
    if (name == "cpu") {
        run("dtype boundaries", [] {
            check_cpu_dtype<double>({0.25, -0.5, 1.0});
            check_cpu_dtype<int32_t>({INT32_MAX, INT32_MAX, INT32_MIN});
            check_cpu_dtype<int64_t>({INT64_C(1) << 40, -(INT64_C(1) << 40), 3});
            check_cpu_dtype<uint8_t>({0, 255, 255});
        });
        run("statistics contract", [] {
            auto a = column({1, 2, 3, 4});
            near(cpu::mean(*a), 2.5, "mean");
            near(cpu::var(*a, 0), 1.25, "population variance");
            near(cpu::var(*a, 1), 5.0 / 3, "sample variance");
            near(cpu::var(*a, 4), NAN, "ddof >= n");
            auto empty = column({});
            near(cpu::mean(*empty), 0, "legacy empty mean");
            near(cpu::var(*empty), NAN, "empty variance");
        });
    }
    std::cout << name << ": " << cases - failures << '/' << cases << " cases passed\n";
    return failures ? 1 : 0;
}

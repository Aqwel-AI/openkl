#include "openkl/device/memory_pool.hpp"
#include "openkl/device/dispatcher.hpp"
#include "openkl/device/stream.hpp"
#include "openkl/device/profiler.hpp"
#include "core/cpu_engine.hpp"
#ifdef OPENKL_ENABLE_METAL
#include "metal/metal_engine.h"
#endif
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <stdexcept>

using namespace openkl;
static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static void pool_tests() {
    std::atomic<size_t> released{0};
    MemoryPool pool([](size_t n) { return std::malloc(n); }, [&](void* p) { ++released; std::free(p); }, 1024);
    auto a = pool.acquire(512);
    void* pointer = a.get();
    auto b = pool.acquire(512);
    require(a.get() != b.get(), "active lease reused");
    a.reset();
    auto c = pool.acquire(512);
    require(c.get() == pointer && pool.stats().hits == 1, "cached buffer not reused");
    pool.trim();
    require(pool.stats().active_bytes == 1024, "trim freed active leases");
    b.reset(); c.reset();
    pool.set_limit(512);
    require(pool.stats().cached_bytes <= 512, "pool limit exceeded");
    pool.trim();
    require(released == 2, "trim did not release storage");
    MemoryPool failing([](size_t) -> void* { return nullptr; }, [](void*) {});
    bool failed = false;
    try { failing.acquire(1); } catch (const std::bad_alloc&) { failed = true; }
    require(failed && !failing.stats().active_bytes, "allocation failure accounting");
    std::shared_ptr<void> surviving;
    {
        MemoryPool local([](size_t n) { return std::malloc(n); }, [](void* p) { std::free(p); });
        surviving = local.acquire(128);
    }
    static_cast<char*>(surviving.get())[0] = 42;
    surviving.reset(); // Lease owns state even after the MemoryPool facade dies.
    std::vector<std::future<void>> futures;
    for (int t = 0; t < 8; ++t) futures.push_back(std::async(std::launch::async, [&] {
        for (int i = 0; i < 100; ++i) {
            auto lease = pool.acquire(128);
            static_cast<char*>(lease.get())[0] = 1;
        }
    }));
    for (auto& f : futures) f.get();
    require(pool.stats().active_bytes == 0 && pool.stats().cached_bytes <= 512, "concurrent pool accounting");
    // The release callback must itself be thread safe when used concurrently.
}

static void dispatch_tests() {
    DispatchRequest request;
    request.gpu = DeviceType::CUDA;
    request.output_bytes = 16 * 1024 * 1024;
    request.operands = {{DeviceType::CPU, request.output_bytes, false}, {DeviceType::CPU, request.output_bytes, false}};
    auto host = DeviceDispatcher::choose(request);
    request.operands[0].device = request.operands[1].device = DeviceType::CUDA;
    auto resident = DeviceDispatcher::choose(request);
    require(host.device == DeviceType::CPU && resident.device == DeviceType::CUDA, "residency does not affect placement");
    require(host.transfer_bytes == 0 && resident.transfer_bytes == 0, "unexpected transfer estimate");
    request.gpu_supported = false;
    require(DeviceDispatcher::choose(request).device == DeviceType::CPU, "unsupported GPU selected");
    request.gpu_supported = true;
    request.available_gpu_bytes = 0;
    require(DeviceDispatcher::choose(request).device == DeviceType::CPU, "memory budget ignored");
    request.available_gpu_bytes = SIZE_MAX;
    request.requested = DeviceType::CPU;
    require(DeviceDispatcher::choose(request).device == DeviceType::CPU, "explicit CPU ignored");
    require(DeviceDispatcher::compute_size({2, 0, 4}) == 0, "zero dimension ignored");
    bool negative = false, overflow = false;
    try { DeviceDispatcher::compute_size({-1}); } catch (const std::invalid_argument&) { negative = true; }
    try { DeviceDispatcher::compute_size({INT64_MAX, 8}); } catch (const std::overflow_error&) { overflow = true; }
    require(negative && overflow, "invalid shape accepted");
}

static void reduction_tests() {
    std::vector<double> values(1048583);
    long double total = 0;
    for (size_t i = 0; i < values.size(); ++i) { values[i] = static_cast<int>(i % 17) - 8; total += values[i]; }
    auto col = Column::from_vector(values, DeviceType::CPU);
    cpu::set_reduction_threads(1);
    double variance = cpu::var(*col, 1);
    cpu::set_reduction_threads(4);
    require(cpu::sum(*col) == static_cast<double>(total), "parallel sum mismatch");
    require(cpu::mean(*col) == static_cast<double>(total) / values.size(), "parallel mean mismatch");
    require(cpu::min(*col) == -8 && cpu::max(*col) == 8, "parallel extrema mismatch");
    require(std::abs(cpu::var(*col, 1) - variance) < 1e-10, "parallel variance mismatch");
    values[values.size() / 2] = NAN;
    auto nan_col = Column::from_vector(values, DeviceType::CPU);
    require(std::isnan(cpu::min(*nan_col)) && std::isnan(cpu::max(*nan_col)), "chunk NaN lost");
    auto integers = Column::from_vector(std::vector<int64_t>{INT64_MAX, 1, -INT64_MAX}, DeviceType::CPU);
#if defined(__SIZEOF_INT128__)
    require(cpu::sum(*integers) == 1, "wide integer cancellation lost");
    auto near_limit = Column::from_vector(std::vector<int64_t>{INT64_MAX - 2, INT64_MAX - 1, INT64_MAX}, DeviceType::CPU);
    require(std::abs(cpu::var(*near_limit, 0) - 2.0 / 3) < 1e-12, "large integer variance lost low bits");
#endif
    std::vector<double> offset(1048583, 1e12);
    for (size_t i = 0; i < offset.size(); ++i) offset[i] += static_cast<int>(i % 17) - 8;
    auto offset_col = Column::from_vector(offset, DeviceType::CPU);
    require(std::abs(cpu::var(*offset_col, 1) - variance) < 1e-10, "high-offset variance unstable");
    std::vector<std::future<double>> futures;
    for (int i = 0; i < 8; ++i) futures.push_back(std::async(std::launch::async, [col] { return cpu::sum(*col); }));
    for (auto& f : futures) require(f.get() == static_cast<double>(total), "concurrent reduction mismatch");
}

static void stream_tests() {
    auto first = Stream::create(), second = Stream::create();
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    auto started = entered.get_future();
    std::atomic<int> value{0};
    first->launch([&] { entered.set_value(); gate.wait(); value = 1; });
    started.wait();
    require(!first->query(), "pending stream reported idle");
    auto event = Event::create();
    first->record_event(event);
    bool pending = false;
    try { event->record(first); } catch (const std::runtime_error&) { pending = true; }
    require(pending, "pending event can be recorded twice");
    second->wait_event(event);
    second->launch([&] { require(value == 1, "cross-stream event order violated"); value = 2; });
    release.set_value();
    second->synchronize(); first->synchronize();
    require(value == 2 && event->query(), "event never completed");
    event->record(first); first->synchronize();
    auto failing = Stream::create();
    failing->launch([] { throw std::runtime_error("expected worker failure"); });
    auto failed_event = Event::create();
    failing->record_event(failed_event);
    bool stream_error = false, event_error = false, unrecorded = false;
    try { failing->synchronize(); } catch (const std::runtime_error&) { stream_error = true; }
    try { failed_event->synchronize(); } catch (const std::runtime_error&) { event_error = true; }
    try { Event::create()->synchronize(); } catch (const std::runtime_error&) { unrecorded = true; }
    require(stream_error && event_error && unrecorded, "deferred failure or unrecorded-event error lost");
}
static void profiler_tests() {
    auto& profiler = DeviceProfiler::instance();
    profiler.clear(); profiler.set_capacity(64); profiler.start();
    std::vector<std::future<void>> futures;
    for (int i = 0; i < 8; ++i) futures.push_back(std::async(std::launch::async, [&] {
        for (int j = 0; j < 100; ++j) profiler.record_event("concurrent", {1}, DataType::Float32, DeviceType::CPU, 10);
    }));
    for (auto& f : futures) f.get();
    require(profiler.events().size() == 64 && profiler.dropped_events() == 736, "profiler capacity or concurrent accounting");
    profiler.stop();
    profiler.record_event("disabled", {1}, DataType::Float32, DeviceType::CPU, 10);
    require(profiler.events().size() == 64, "disabled profiler recorded an event");
    profiler.clear(); profiler.set_capacity(16384);
}

int main() {
    try {
        pool_tests(); dispatch_tests(); reduction_tests(); stream_tests(); profiler_tests();
        std::cout << "Pool, dispatch, reduction, stream, and profiler checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

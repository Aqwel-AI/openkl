#include "openkl/device/memory_pool.hpp"
#include "openkl/device/dispatcher.hpp"
#include "openkl/device/stream.hpp"
#include "openkl/device/profiler.hpp"
#include "openkl/device/context.hpp"
#include "core/cpu_engine.hpp"
#include "openkl/compute/engine.hpp"
#ifdef OPENKL_ENABLE_METAL
#include "metal/metal_engine.h"
#endif
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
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
    require(DeviceContextManager::parse_device("metal") == DeviceType::Metal,
            "explicit Metal request changed to another device");
    require(DeviceContextManager::parse_device("cuda") == DeviceType::CUDA,
            "explicit CUDA request changed to another device");
    require(DeviceContextManager::parse_device("hip") == DeviceType::HIP,
            "explicit HIP request changed to another device");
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

static void nullable_reduction_tests() {
    auto column = Column::from_vector(std::vector<double>{1, 2, 3, 4}, DeviceType::CPU);
    auto bitmap = Buffer::create(1, DeviceType::CPU);
    bitmap->as<uint8_t>()[0] = 0x0f;
    column->set_null_bitmap(bitmap);
    require(Engine::sum(*column) == 10 && Engine::mean(*column) == 2.5, "all-valid bitmap changed reductions");
    column->data<double>()[1] = std::numeric_limits<double>::max();
    column->data<double>()[3] = NAN;
    bitmap->as<uint8_t>()[0] = 0x05;
    // A requested GPU reduction must safely fall back for masked payloads.
    for (DeviceType device : {DeviceType::CPU, DeviceType::Metal, DeviceType::CUDA, DeviceType::HIP}) {
        require(Engine::sum(*column, device) == 4 && Engine::mean(*column, device) == 2, "masked payload entered sum/mean");
        require(Engine::min(*column, device) == 1 && Engine::max(*column, device) == 3, "masked payload entered extrema");
        require(Engine::var(*column, 0, device) == 1 && Engine::var(*column, 1, device) == 2, "masked variance count or ddof is wrong");
        require(std::abs(Engine::std(*column, 1, device) - std::sqrt(2.0)) < 1e-12, "masked std mismatch");
        require(std::isnan(Engine::var(*column, 2, device)), "masked ddof >= valid count must be NaN");
    }
    bitmap->as<uint8_t>()[0] = 0x0d;
    require(std::isnan(Engine::sum(*column)) && std::isnan(Engine::min(*column)) &&
            std::isnan(Engine::max(*column)), "valid NaN was treated as a masked null");
    bitmap->as<uint8_t>()[0] = 0;
    require(Engine::sum(*column) == 0 && Engine::mean(*column) == 0, "all-null legacy empty sum/mean contract");
    require(std::isnan(Engine::min(*column)) && std::isnan(Engine::max(*column)) &&
            std::isnan(Engine::var(*column)) && std::isnan(Engine::std(*column)), "all-null extrema/statistics must be NaN");
    auto invalid = Column::from_vector(std::vector<double>(9, 1), DeviceType::CPU);
    invalid->set_null_bitmap(bitmap); // One byte cannot describe nine entries.
    const std::vector<std::function<double()>> operations = {
        [&] { return Engine::sum(*invalid); }, [&] { return Engine::mean(*invalid); },
        [&] { return Engine::min(*invalid); }, [&] { return Engine::max(*invalid); },
        [&] { return Engine::var(*invalid); }, [&] { return Engine::std(*invalid); },
    };
    for (const auto& operation : operations) {
        bool rejected = false;
        try { operation(); } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "short validity bitmap accepted");
    }
}

class TestCompletion final : public Completion {
    std::function<void()> wait_;
    std::function<bool()> ready_;
public:
    TestCompletion(std::function<void()> wait, std::function<bool()> ready)
        : wait_(std::move(wait)), ready_(std::move(ready)) {}
    void wait() override { wait_(); }
    bool ready() const override { return ready_(); }
};

static void buffer_completion_tests() {
    auto buffer = Buffer::create(sizeof(int), DeviceType::CPU);
    int* pointer = static_cast<int*>(buffer->device_data());
    *pointer = 0;
    std::promise<void> produced, entered;
    auto producer = produced.get_future().share();
    auto waiting = entered.get_future();
    std::atomic<bool> notified{false};
    auto fence = std::make_shared<TestCompletion>([&] {
        if (!notified.exchange(true)) entered.set_value();
        producer.get();
    }, [&] { return producer.wait_for(std::chrono::seconds(0)) == std::future_status::ready; });
    buffer->add_completion(fence);
    buffer->add_completion(fence);
    require(buffer->dependencies().size() == 1, "duplicate completion retained");
    auto reader = std::async(std::launch::async, [buffer] { return buffer->as<int>()[0]; });
    waiting.wait();
    require(reader.wait_for(std::chrono::seconds(0)) == std::future_status::timeout, "host read exposed unfinished output");
    *pointer = 42;
    produced.set_value();
    require(reader.get() == 42 && buffer->dependencies().empty(), "host read did not clear a completed fence");

    Buffer source(sizeof(int), DeviceType::CPU);
    int* moving = static_cast<int*>(source.device_data());
    bool moved_waited = false;
    source.add_completion(std::make_shared<TestCompletion>([&] { *moving = 7; moved_waited = true; }, [&] { return moved_waited; }));
    Buffer moved(std::move(source));
    require(source.data() == nullptr && moved.as<int>()[0] == 7 && moved_waited, "move construction lost a fence");
    Buffer target(sizeof(int), DeviceType::CPU), incoming(sizeof(int), DeviceType::CPU);
    bool old_drained = false, incoming_drained = false;
    int* incoming_pointer = static_cast<int*>(incoming.device_data());
    target.add_completion(std::make_shared<TestCompletion>([&] { old_drained = true; }, [&] { return old_drained; }));
    incoming.add_completion(std::make_shared<TestCompletion>([&] { *incoming_pointer = 9; incoming_drained = true; }, [&] { return incoming_drained; }));
    target = std::move(incoming);
    require(old_drained && incoming.data() == nullptr && target.as<int>()[0] == 9, "move assignment freed pending storage or lost the incoming fence");

    auto failed = Buffer::create(sizeof(int), DeviceType::CPU);
    bool other_drained = false;
    failed->add_completion(std::make_shared<TestCompletion>([] { throw std::runtime_error("expected completion failure"); }, [] { return true; }));
    failed->add_completion(std::make_shared<TestCompletion>([&] { other_drained = true; }, [&] { return other_drained; }));
    bool propagated = false;
    try { failed->data(); } catch (const std::runtime_error&) { propagated = true; }
    require(propagated && other_drained, "completion failure bypassed remaining users");
    // Destroy while captured state is alive; failed fences remain observable.
    failed.reset();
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
        pool_tests(); dispatch_tests(); reduction_tests(); nullable_reduction_tests(); buffer_completion_tests(); stream_tests(); profiler_tests();
        std::cout << "Pool, dispatch, reduction, stream, and profiler checks passed\n";
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

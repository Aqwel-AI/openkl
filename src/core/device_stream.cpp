#include "openkl/device/stream.hpp"
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <stdexcept>
#include <exception>
#include <algorithm>
#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif
#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../hip/hip_engine.h"
#endif

namespace openkl {

static std::atomic<uint64_t> g_stream_id_counter{1};
static std::atomic<uint64_t> g_event_id_counter{1};

// ==============================================================================
// Event Implementation
// ==============================================================================
struct Event::Impl {
    std::mutex mtx;
    std::condition_variable cv;
    std::atomic<bool> completed{false};
    std::chrono::steady_clock::time_point timestamp;
    bool recorded = false;
    std::exception_ptr error;

    void begin_record() {
        std::lock_guard<std::mutex> lock(mtx);
        if (recorded && !completed.load()) throw std::runtime_error("Event is already pending");
        recorded = true;
        error = nullptr;
        completed.store(false, std::memory_order_release);
    }

    void mark_complete(std::exception_ptr failure = nullptr) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            timestamp = std::chrono::steady_clock::now();
            error = failure;
            completed.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mtx);
        if (!recorded) throw std::runtime_error("Cannot wait on an unrecorded event");
        cv.wait(lock, [this]() { return completed.load(std::memory_order_acquire); });
        if (error) std::rethrow_exception(error);
    }
};

Event::Event(DeviceType device)
    : device_(device),
      event_id_(g_event_id_counter.fetch_add(1, std::memory_order_relaxed)),
      impl_(std::make_unique<Impl>()) {}

Event::~Event() = default;

std::shared_ptr<Event> Event::create(DeviceType device) {
    return std::make_shared<Event>(device);
}

void Event::record(std::shared_ptr<Stream> stream) {
    if (!stream) {
        stream = StreamContext::current_stream();
    }
    if (stream) {
        stream->record_event(shared_from_this());
    } else {
        impl_->begin_record();
        impl_->mark_complete();
    }
}

void Event::synchronize() {
    impl_->wait();
}

bool Event::query() const {
    return impl_->completed.load(std::memory_order_acquire);
}

double Event::elapsed_time(const Event& end) const {
    if (!query() || !end.query()) {
        throw std::runtime_error("Cannot calculate elapsed time on unrecorded or incomplete events");
    }
    if (&end == this) return 0;
    std::scoped_lock lock(impl_->mtx, end.impl_->mtx);
    if (!query() || !end.query()) throw std::runtime_error("Event was recorded again during timing");
    if (impl_->error) std::rethrow_exception(impl_->error);
    if (end.impl_->error) std::rethrow_exception(end.impl_->error);
    auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
        end.impl_->timestamp - impl_->timestamp
    ).count();
    return static_cast<double>(duration) / 1e6; // Convert nanoseconds to milliseconds
}

// ==============================================================================
// Stream Implementation
// ==============================================================================
struct Stream::Impl : std::enable_shared_from_this<Stream::Impl> {
    std::queue<std::function<void()>> queue;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::thread worker;
    std::atomic<bool> stopping{false};
    std::atomic<bool> busy{false};

    std::exception_ptr error;
    std::vector<std::shared_ptr<Completion>> completions;

    void drain_native() {
        std::vector<std::shared_ptr<Completion>> pending;
        { std::lock_guard<std::mutex> lock(mtx); pending = completions; }
        std::exception_ptr failure;
        for (auto& completion : pending) {
            try { completion->wait(); } catch (...) { if (!failure) failure = std::current_exception(); }
        }
        std::lock_guard<std::mutex> lock(mtx);
        if (failure && !error) error = failure;
        completions.erase(std::remove_if(completions.begin(), completions.end(), [&](const auto& value) {
            return std::find(pending.begin(), pending.end(), value) != pending.end();
        }), completions.end());
    }

    void start() {
        worker = std::thread([self = shared_from_this()] { self->run(); });
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopping.store(true, std::memory_order_release);
        }
        cv_work.notify_all();
        if (worker.joinable()) {
            if (worker.get_id() == std::this_thread::get_id()) worker.detach();
            else worker.join();
        }
        drain_native();
    }

    void run() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv_work.wait(lock, [this]() {
                    return stopping.load(std::memory_order_acquire) || !queue.empty();
                });

                if (stopping.load(std::memory_order_acquire) && queue.empty()) {
                    break;
                }

                task = std::move(queue.front());
                queue.pop();
                busy.store(true, std::memory_order_release);
            }

            // Execute without holding lock
            if (task) {
                try { task(); }
                catch (...) {
                    std::lock_guard<std::mutex> lock(mtx);
                    if (!error) error = std::current_exception();
                }
            }

            {
                std::lock_guard<std::mutex> lock(mtx);
                busy.store(false, std::memory_order_release);
            }
            cv_done.notify_all();
        }
    }

    void enqueue(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push(std::move(task));
        }
        cv_work.notify_one();
    }

    void wait_empty() {
        if (worker.get_id() == std::this_thread::get_id())
            throw std::runtime_error("Cannot synchronize a stream from its own worker");
        std::unique_lock<std::mutex> lock(mtx);
        cv_done.wait(lock, [this]() {
            return queue.empty() && !busy.load(std::memory_order_acquire);
        });
        lock.unlock();
        drain_native();
        lock.lock();
        if (error) std::rethrow_exception(error);
    }

    bool is_idle() {
        std::vector<std::shared_ptr<Completion>> pending;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (!queue.empty() || busy.load(std::memory_order_acquire)) return false;
            pending = completions;
        }
        for (const auto& completion : pending) if (!completion->ready()) return false;
        return true;
    }
};

Stream::Stream(DeviceType device)
    : device_(device),
      stream_id_(g_stream_id_counter.fetch_add(1, std::memory_order_relaxed)),
      impl_(std::make_shared<Impl>()) {
#ifdef OPENKL_ENABLE_METAL
    if (device == DeviceType::Metal && metal::is_available()) native_handle_ = metal::create_command_queue();
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (device == DeviceType::CUDA && cuda::is_available()) native_handle_ = cuda::create_stream();
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device == DeviceType::HIP && hip::is_available()) native_handle_ = hip::create_stream();
#endif
    try { impl_->start(); }
    catch (...) {
#ifdef OPENKL_ENABLE_METAL
        if (device_ == DeviceType::Metal && native_handle_) metal::free_command_queue(native_handle_);
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (device_ == DeviceType::CUDA && native_handle_) cuda::free_stream(native_handle_);
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device_ == DeviceType::HIP && native_handle_) hip::free_stream(native_handle_);
#endif
        throw;
    }
}

Stream::~Stream() {
    impl_->shutdown();
#ifdef OPENKL_ENABLE_METAL
    if (device_ == DeviceType::Metal && native_handle_) metal::free_command_queue(native_handle_);
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (device_ == DeviceType::CUDA && native_handle_) cuda::free_stream(native_handle_);
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device_ == DeviceType::HIP && native_handle_) hip::free_stream(native_handle_);
#endif
}

std::shared_ptr<Stream> Stream::create(DeviceType device) {
    return std::make_shared<Stream>(device);
}

void Stream::launch(std::function<void()> task) {
    auto owner = weak_from_this().lock();
    impl_->enqueue([self = std::move(owner), task = std::move(task)] {
        // Each queued task retains its stream and native resources until completion.
#ifdef OPENKL_ENABLE_CUDA
        if (self && self->device() == DeviceType::CUDA && self->native_handle())
            cuda::activate_stream_device(self->native_handle());
#endif
#ifdef OPENKL_ENABLE_HIP
        if (self && self->device() == DeviceType::HIP && self->native_handle())
            hip::activate_stream_device(self->native_handle());
#endif
        if (self) { ScopedStreamGuard guard(self); task(); }
        else task();
    });
}

void Stream::synchronize() {
#ifdef OPENKL_ENABLE_METAL
    if (device_ == DeviceType::Metal) metal::flush_batch();
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (device_ == DeviceType::CUDA) cuda::flush_batch();
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device_ == DeviceType::HIP) hip::flush_batch();
#endif
    impl_->wait_empty();
}

bool Stream::query() const {
    return impl_->is_idle();
}

void Stream::record_event(std::shared_ptr<Event> event) {
    if (!event) return;
    event->impl_->begin_record();
    auto state = impl_;
    try {
        impl_->enqueue([event, state]() {
            state->drain_native();
            std::exception_ptr error;
            { std::lock_guard<std::mutex> lock(state->mtx); error = state->error; }
            event->impl_->mark_complete(error);
        });
    } catch (...) { event->impl_->mark_complete(std::current_exception()); throw; }
}

void Stream::wait_event(std::shared_ptr<Event> event) {
    if (!event) return;
    impl_->enqueue([event]() {
        event->synchronize();
    });
}

static thread_local Stream* active_batch_stream = nullptr;
void Stream::track_completion(std::shared_ptr<Completion> completion) {
    std::lock_guard<std::mutex> lock(impl_->mtx);
    impl_->completions.push_back(std::move(completion));
}
void Stream::begin_batch() {
    if (active_batch_stream) throw std::runtime_error("A stream batch is already active on this thread");
#ifdef OPENKL_ENABLE_METAL
    if (device_ == DeviceType::Metal && native_handle_) {
        auto self = shared_from_this();
        metal::begin_batch(native_handle_, [self](std::shared_ptr<Completion> completion) {
            self->track_completion(std::move(completion));
        });
        try { StreamContext::push_stream(self); }
        catch (...) { metal::end_batch(); throw; }
        active_batch_stream = this;
        return;
    }
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (device_ == DeviceType::CUDA && native_handle_) {
        auto self = shared_from_this();
        cuda::begin_batch(native_handle_, [self](std::shared_ptr<Completion> completion) {
            self->track_completion(std::move(completion));
        });
        try { StreamContext::push_stream(self); }
        catch (...) { cuda::end_batch(); throw; }
        active_batch_stream = this;
        return;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device_ == DeviceType::HIP && native_handle_) {
        auto self = shared_from_this();
        hip::begin_batch(native_handle_, [self](std::shared_ptr<Completion> completion) {
            self->track_completion(std::move(completion));
        });
        try { StreamContext::push_stream(self); }
        catch (...) { hip::end_batch(); throw; }
        active_batch_stream = this;
        return;
    }
#endif
    throw std::runtime_error("Native command batching requires an available GPU stream");
}
void Stream::end_batch() {
    if (active_batch_stream != this) throw std::runtime_error("This stream has no batch on the current thread");
    active_batch_stream = nullptr;
    try {
#ifdef OPENKL_ENABLE_METAL
        if (device_ == DeviceType::Metal) metal::end_batch();
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (device_ == DeviceType::CUDA) cuda::end_batch();
#endif
#ifdef OPENKL_ENABLE_HIP
        if (device_ == DeviceType::HIP) hip::end_batch();
#endif
    } catch (...) { StreamContext::pop_stream(); throw; }
    StreamContext::pop_stream();
}

// ==============================================================================
// StreamContext (Thread-local stack)
// ==============================================================================
static thread_local std::vector<std::shared_ptr<Stream>> t_stream_stack;
static std::shared_ptr<Stream> g_default_stream = std::make_shared<Stream>(DeviceType::CPU);

std::shared_ptr<Stream> StreamContext::current_stream() {
    if (!t_stream_stack.empty()) {
        return t_stream_stack.back();
    }
    return g_default_stream;
}

void StreamContext::push_stream(std::shared_ptr<Stream> stream) {
    t_stream_stack.push_back(std::move(stream));
}

void StreamContext::pop_stream() {
    if (!t_stream_stack.empty()) {
        t_stream_stack.pop_back();
    }
}

std::shared_ptr<Stream> Stream::get_current_stream(DeviceType /*device*/) {
    return StreamContext::current_stream();
}

void Stream::set_current_stream(std::shared_ptr<Stream> stream) {
    StreamContext::push_stream(std::move(stream));
}

} // namespace openkl

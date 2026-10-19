#include "openkl/device/stream.hpp"
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <stdexcept>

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
    std::chrono::high_resolution_clock::time_point timestamp;

    void mark_complete() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            timestamp = std::chrono::high_resolution_clock::now();
            completed.store(true, std::memory_order_release);
        }
        cv.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [this]() { return completed.load(std::memory_order_acquire); });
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
    impl_->completed.store(false, std::memory_order_release);
    if (!stream) {
        stream = StreamContext::current_stream();
    }
    if (stream) {
        stream->record_event(shared_from_this());
    } else {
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
    auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
        end.impl_->timestamp - impl_->timestamp
    ).count();
    return static_cast<double>(duration) / 1e6; // Convert nanoseconds to milliseconds
}

// ==============================================================================
// Stream Implementation
// ==============================================================================
struct Stream::Impl {
    std::queue<std::function<void()>> queue;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::thread worker;
    std::atomic<bool> stopping{false};
    std::atomic<bool> busy{false};

    Impl() {
        worker = std::thread([this]() { run(); });
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopping.store(true, std::memory_order_release);
        }
        cv_work.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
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
                task();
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
        std::unique_lock<std::mutex> lock(mtx);
        cv_done.wait(lock, [this]() {
            return queue.empty() && !busy.load(std::memory_order_acquire);
        });
    }

    bool is_idle() {
        std::lock_guard<std::mutex> lock(mtx);
        return queue.empty() && !busy.load(std::memory_order_acquire);
    }
};

Stream::Stream(DeviceType device)
    : device_(device),
      stream_id_(g_stream_id_counter.fetch_add(1, std::memory_order_relaxed)),
      impl_(std::make_unique<Impl>()) {}

Stream::~Stream() = default;

std::shared_ptr<Stream> Stream::create(DeviceType device) {
    return std::make_shared<Stream>(device);
}

void Stream::launch(std::function<void()> task) {
    impl_->enqueue(std::move(task));
}

void Stream::synchronize() {
    impl_->wait_empty();
}

bool Stream::query() const {
    return impl_->is_idle();
}

void Stream::record_event(std::shared_ptr<Event> event) {
    if (!event) return;
    impl_->enqueue([event]() {
        event->impl_->mark_complete();
    });
}

void Stream::wait_event(std::shared_ptr<Event> event) {
    if (!event) return;
    impl_->enqueue([event]() {
        event->synchronize();
    });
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

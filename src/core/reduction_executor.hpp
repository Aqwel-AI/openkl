#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace openkl::cpu::detail {
inline std::atomic<size_t> reduction_threads{std::min(8u, std::max(1u, std::thread::hardware_concurrency()))};
inline std::atomic<size_t> reduction_threshold{262144};
inline thread_local bool in_reduction_worker = false;

class ReductionExecutor {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::queue<std::function<void()>> queue_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
public:
    ReductionExecutor() {
        try {
            for (size_t i = 0; i < std::min(8u, std::max(1u, std::thread::hardware_concurrency())); ++i)
                workers_.emplace_back([this] {
                    in_reduction_worker = true;
                    for (;;) {
                        std::function<void()> task;
                        {
                            std::unique_lock<std::mutex> lock(mutex_);
                            ready_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
                            if (stopping_ && queue_.empty()) return;
                            task = std::move(queue_.front());
                            queue_.pop();
                        }
                        task(); // packaged_task transports failures to the caller.
                    }
                });
        } catch (...) { stop(); throw; }
    }
    ~ReductionExecutor() { stop(); }
    void stop() noexcept {
        { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
        ready_.notify_all();
        for (auto& thread : workers_) if (thread.joinable()) thread.join();
    }
    static ReductionExecutor& instance() { static ReductionExecutor executor; return executor; }
    template<class F> auto submit(F fn) {
        using T = decltype(fn());
        auto task = std::make_shared<std::packaged_task<T()>>(std::move(fn));
        auto future = task->get_future();
        { std::lock_guard<std::mutex> lock(mutex_); queue_.push([task] { (*task)(); }); }
        ready_.notify_one();
        return future;
    }
};

template<class T> struct Results {
    std::array<T, 8> values{};
    size_t count = 0;
    T* begin() { return values.data(); }
    T* end() { return values.data() + count; }
    T& operator[](size_t i) { return values[i]; }
};

template<class F> auto chunks(size_t n, F fn) {
    using T = decltype(fn(size_t{}, size_t{}));
    size_t count = in_reduction_worker || n < reduction_threshold.load() ? 1 :
        std::min(reduction_threads.load(), std::max(size_t{1}, n / 65536));
    Results<T> results;
    results.count = count;
    if (count <= 1) { results[0] = fn(0, n); return results; }
    std::vector<std::future<T>> futures;
    futures.reserve(count);
    // Drain every submitted task even if submission or a worker fails: callbacks
    // may refer to the caller's column and stack-local state.
    std::exception_ptr error;
    try {
        for (size_t i = 0; i < count; ++i) {
            size_t begin = (n / count) * i + std::min(n % count, i);
            size_t end = begin + n / count + (i < n % count);
            futures.push_back(ReductionExecutor::instance().submit([=] { return fn(begin, end); }));
        }
    } catch (...) { error = std::current_exception(); }
    for (size_t i = 0; i < futures.size(); ++i) {
        try { results[i] = futures[i].get(); }
        catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
    return results;
}
} // namespace openkl::cpu::detail

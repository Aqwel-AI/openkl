#pragma once

#include "openkl/core/types.hpp"
#include <memory>
#include <string>
#include <functional>
#include <chrono>
#include <vector>
#include "openkl/device/completion.hpp"

namespace openkl {

class Event;

class Stream : public std::enable_shared_from_this<Stream> {
public:
    static std::shared_ptr<Stream> create(DeviceType device = DeviceType::CPU);
    static std::shared_ptr<Stream> get_current_stream(DeviceType device = DeviceType::CPU);
    static void set_current_stream(std::shared_ptr<Stream> stream);

    explicit Stream(DeviceType device);
    ~Stream();

    DeviceType device() const noexcept { return device_; }
    uint64_t stream_id() const noexcept { return stream_id_; }

    // Asynchronous dispatch
    void launch(std::function<void()> task);
    void synchronize();
    bool query() const;
    void begin_batch();
    void end_batch();
    void track_completion(std::shared_ptr<Completion> completion);

    // Event operations
    void record_event(std::shared_ptr<Event> event);
    void wait_event(std::shared_ptr<Event> event);

    void* native_handle() const noexcept { return native_handle_; }

private:
    DeviceType device_;
    uint64_t stream_id_;
    void* native_handle_ = nullptr;
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class StreamBatch {
    std::shared_ptr<Stream> stream_;
    bool active_ = false;
public:
    explicit StreamBatch(std::shared_ptr<Stream> stream) : stream_(std::move(stream)) {}
    StreamBatch(const StreamBatch&) = delete;
    StreamBatch(StreamBatch&&) = default;
    void enter() { stream_->begin_batch(); active_ = true; }
    void exit() { if (active_) { active_ = false; stream_->end_batch(); } }
    ~StreamBatch() { if (active_) try { exit(); } catch (...) {} }
};

class Event : public std::enable_shared_from_this<Event> {
public:
    static std::shared_ptr<Event> create(DeviceType device = DeviceType::CPU);

    explicit Event(DeviceType device);
    ~Event();

    DeviceType device() const noexcept { return device_; }
    uint64_t event_id() const noexcept { return event_id_; }

    void record(std::shared_ptr<Stream> stream = nullptr);
    void synchronize();
    bool query() const;
    double elapsed_time(const Event& end) const; // in milliseconds
    friend class Stream;

private:
    DeviceType device_;
    uint64_t event_id_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Thread-local active stream manager
class StreamContext {
public:
    static std::shared_ptr<Stream> current_stream();
    static void push_stream(std::shared_ptr<Stream> stream);
    static void pop_stream();
};

class ScopedStreamGuard {
public:
    explicit ScopedStreamGuard(std::shared_ptr<Stream> stream) {
        StreamContext::push_stream(stream);
    }
    ~ScopedStreamGuard() {
        StreamContext::pop_stream();
    }
    ScopedStreamGuard(const ScopedStreamGuard&) = delete;
    ScopedStreamGuard& operator=(const ScopedStreamGuard&) = delete;
};

} // namespace openkl

#pragma once

#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <atomic>
#include <functional>
#include <unordered_map>

namespace openkl {
namespace streaming {

// ==============================================================================
// Streaming Event Structure
// ==============================================================================
struct StreamEvent {
    int64_t timestamp_ns = 0;
    std::string key;        // e.g. Ticker / Symbol
    double price = 0.0;     // e.g. Price or metric
    int64_t volume = 0;     // e.g. Size or quantity
    std::string payload;    // Optional JSON / metadata

    StreamEvent() = default;
    StreamEvent(int64_t ts, std::string k, double p, int64_t v, std::string pl = "")
        : timestamp_ns(ts), key(std::move(k)), price(p), volume(v), payload(std::move(pl)) {}
};

// ==============================================================================
// High-Throughput Preallocated Stream Ring Buffer
// ==============================================================================
class StreamRingBuffer {
public:
    explicit StreamRingBuffer(size_t capacity = 1048576); // 1M events default
    ~StreamRingBuffer() = default;

    // Single & batch event ingestion
    bool push(const StreamEvent& event);
    size_t push_batch(const std::vector<StreamEvent>& events);

    // Micro-batch extraction directly into an OpenKL columnar Table
    std::shared_ptr<Table> pop_micro_batch(size_t max_count = 10000);

    // Inspection
    size_t size() const;
    size_t capacity() const;
    void clear();

private:
    size_t capacity_;
    std::vector<StreamEvent> buffer_;
    size_t head_{0};
    size_t tail_{0};
    size_t count_{0};
    mutable std::mutex mutex_;
};

// ==============================================================================
// Window Aggregation Specifications
// ==============================================================================
enum class WindowType {
    Tumbling,
    Sliding
};

struct WindowSpec {
    WindowType type = WindowType::Tumbling;
    int64_t duration_ns = 10000000000LL;     // 10s default
    int64_t slide_ns = 10000000000LL;        // equals duration for tumbling
    int64_t watermark_delay_ns = 1000000000LL; // 1s default watermark
};

struct WindowAggResult {
    int64_t window_start_ns = 0;
    int64_t window_end_ns = 0;
    std::string key;
    double min_price = 0.0;
    double max_price = 0.0;
    double first_price = 0.0;
    double last_price = 0.0;
    double sum_price = 0.0;
    int64_t count = 0;
    double mean_price = 0.0;
    int64_t total_volume = 0;
    double vwap = 0.0; // Volume-Weighted Average Price
};

// ==============================================================================
// Streaming Window Engine
// ==============================================================================
class StreamingWindowEngine {
public:
    static std::shared_ptr<Table> compute_window_aggs(const Table& stream_table,
                                                      const WindowSpec& spec);
};

// ==============================================================================
// Sub-Millisecond Continuous Query Engine
// ==============================================================================
struct ContinuousRule {
    std::string name;
    double min_price = -1e9;
    double max_price = 1e9;
    int64_t min_volume = 0;
    std::string symbol_filter; // empty means all
};

class ContinuousQueryEngine {
public:
    ContinuousQueryEngine() = default;
    ~ContinuousQueryEngine() = default;

    void add_rule(const ContinuousRule& rule);
    void remove_rule(const std::string& name);
    void clear_rules();
    size_t rule_count() const;

    // Evaluates rules over streaming micro-batch with sub-millisecond p99 latency
    std::shared_ptr<Table> evaluate(const Table& batch,
                                    std::vector<std::pair<std::string, size_t>>& triggered_alerts);

private:
    std::mutex mutex_;
    std::vector<ContinuousRule> rules_;
};

} // namespace streaming
} // namespace openkl

#include "openkl/storage/stream_engine.hpp"
#include <algorithm>
#include <map>
#include <tuple>
#include <cmath>
#include <limits>

namespace openkl {
namespace streaming {

// ==============================================================================
// StreamRingBuffer Implementation
// ==============================================================================

StreamRingBuffer::StreamRingBuffer(size_t capacity)
    : capacity_(capacity ? capacity : 1024),
      buffer_(capacity ? capacity : 1024) {}

bool StreamRingBuffer::push(const StreamEvent& event) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (count_ >= capacity_) {
        // Drop oldest or advance tail (standard circular ring overwrite)
        tail_ = (tail_ + 1) % capacity_;
        --count_;
    }
    buffer_[head_] = event;
    head_ = (head_ + 1) % capacity_;
    ++count_;
    return true;
}

size_t StreamRingBuffer::push_batch(const std::vector<StreamEvent>& events) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t pushed = 0;
    for (const auto& ev : events) {
        if (count_ >= capacity_) {
            tail_ = (tail_ + 1) % capacity_;
            --count_;
        }
        buffer_[head_] = ev;
        head_ = (head_ + 1) % capacity_;
        ++count_;
        ++pushed;
    }
    return pushed;
}

std::shared_ptr<Table> StreamRingBuffer::pop_micro_batch(size_t max_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t to_pop = std::min(max_count, count_);
    if (to_pop == 0) {
        return Table::create({});
    }

    std::vector<int64_t> timestamps;
    std::vector<std::string> keys;
    std::vector<double> prices;
    std::vector<int64_t> volumes;

    timestamps.reserve(to_pop);
    keys.reserve(to_pop);
    prices.reserve(to_pop);
    volumes.reserve(to_pop);

    for (size_t i = 0; i < to_pop; ++i) {
        const auto& ev = buffer_[tail_];
        timestamps.push_back(ev.timestamp_ns);
        keys.push_back(ev.key);
        prices.push_back(ev.price);
        volumes.push_back(ev.volume);

        tail_ = (tail_ + 1) % capacity_;
        --count_;
    }

    auto col_ts = Column::from_vector<int64_t>(timestamps, DeviceType::CPU, "timestamp");
    auto col_key = Column::from_strings(keys, DeviceType::CPU, "key");
    auto col_price = Column::from_vector<double>(prices, DeviceType::CPU, "price");
    auto col_vol = Column::from_vector<int64_t>(volumes, DeviceType::CPU, "volume");

    return Table::create({col_ts, col_key, col_price, col_vol});
}

size_t StreamRingBuffer::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return count_;
}

size_t StreamRingBuffer::capacity() const {
    return capacity_;
}

void StreamRingBuffer::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    head_ = 0;
    tail_ = 0;
    count_ = 0;
}

// ==============================================================================
// StreamingWindowEngine Implementation
// ==============================================================================

struct WindowAggState {
    int64_t window_start_ns = 0;
    int64_t window_end_ns = 0;
    std::string key;
    double min_price = std::numeric_limits<double>::infinity();
    double max_price = -std::numeric_limits<double>::infinity();
    double first_price = 0.0;
    double last_price = 0.0;
    double sum_price = 0.0;
    int64_t count = 0;
    int64_t total_volume = 0;
    double sum_price_volume = 0.0;
};

std::shared_ptr<Table> StreamingWindowEngine::compute_window_aggs(const Table& stream_table,
                                                                 const WindowSpec& spec) {
    if (stream_table.num_rows() == 0) {
        return Table::create({});
    }

    auto col_ts = stream_table.get_column("timestamp");
    auto col_key = stream_table.get_column("key");
    auto col_price = stream_table.get_column("price");
    auto col_vol = stream_table.get_column("volume");

    if (!col_ts || !col_price) {
        return Table::create({});
    }

    const int64_t* ts_data = col_ts->data<int64_t>();
    const double* price_data = col_price->data<double>();
    const int64_t* vol_data = col_vol ? col_vol->data<int64_t>() : nullptr;

    size_t n = stream_table.num_rows();

    // Determine watermark threshold (highest seen timestamp - watermark_delay_ns)
    int64_t max_ts = 0;
    for (size_t i = 0; i < n; ++i) {
        if (ts_data[i] > max_ts) {
            max_ts = ts_data[i];
        }
    }
    int64_t watermark_ts = max_ts - spec.watermark_delay_ns;

    int64_t duration = spec.duration_ns <= 0 ? 1000000000LL : spec.duration_ns;
    int64_t slide = (spec.type == WindowType::Tumbling || spec.slide_ns <= 0) ? duration : spec.slide_ns;

    // Key: (window_start_ns, key_string)
    std::map<std::pair<int64_t, std::string>, WindowAggState> aggs;

    for (size_t i = 0; i < n; ++i) {
        int64_t t = ts_data[i];
        if (t < watermark_ts) {
            // Drop late-arriving event behind watermark
            continue;
        }

        std::string key_str = col_key ? std::string(col_key->get_string(i)) : "ALL";
        double p = price_data[i];
        int64_t v = vol_data ? vol_data[i] : 1;

        if (spec.type == WindowType::Tumbling) {
            int64_t w_start = (t / duration) * duration;
            int64_t w_end = w_start + duration;
            auto& state = aggs[{w_start, key_str}];
            state.window_start_ns = w_start;
            state.window_end_ns = w_end;
            state.key = key_str;
            if (p < state.min_price) state.min_price = p;
            if (p > state.max_price) state.max_price = p;
            if (state.count == 0) state.first_price = p;
            state.last_price = p;
            state.sum_price += p;
            state.count += 1;
            state.total_volume += v;
            state.sum_price_volume += (p * v);
        } else {
            // Sliding window: event may fall into multiple sliding windows
            int64_t first_window_start = ((t - duration + slide) / slide) * slide;
            if (first_window_start < 0) first_window_start = 0;
            for (int64_t w_start = first_window_start; w_start <= t; w_start += slide) {
                int64_t w_end = w_start + duration;
                if (t >= w_start && t < w_end) {
                    auto& state = aggs[{w_start, key_str}];
                    state.window_start_ns = w_start;
                    state.window_end_ns = w_end;
                    state.key = key_str;
                    if (p < state.min_price) state.min_price = p;
                    if (p > state.max_price) state.max_price = p;
                    if (state.count == 0) state.first_price = p;
                    state.last_price = p;
                    state.sum_price += p;
                    state.count += 1;
                    state.total_volume += v;
                    state.sum_price_volume += (p * v);
                }
            }
        }
    }

    // Materialize results into columns
    std::vector<int64_t> out_w_start;
    std::vector<int64_t> out_w_end;
    std::vector<std::string> out_keys;
    std::vector<double> out_min;
    std::vector<double> out_max;
    std::vector<double> out_first;
    std::vector<double> out_last;
    std::vector<double> out_sum;
    std::vector<int64_t> out_count;
    std::vector<double> out_mean;
    std::vector<int64_t> out_total_vol;
    std::vector<double> out_vwap;

    size_t out_n = aggs.size();
    out_w_start.reserve(out_n);
    out_w_end.reserve(out_n);
    out_keys.reserve(out_n);
    out_min.reserve(out_n);
    out_max.reserve(out_n);
    out_first.reserve(out_n);
    out_last.reserve(out_n);
    out_sum.reserve(out_n);
    out_count.reserve(out_n);
    out_mean.reserve(out_n);
    out_total_vol.reserve(out_n);
    out_vwap.reserve(out_n);

    for (const auto& kv : aggs) {
        const auto& s = kv.second;
        out_w_start.push_back(s.window_start_ns);
        out_w_end.push_back(s.window_end_ns);
        out_keys.push_back(s.key);
        out_min.push_back(s.min_price);
        out_max.push_back(s.max_price);
        out_first.push_back(s.first_price);
        out_last.push_back(s.last_price);
        out_sum.push_back(s.sum_price);
        out_count.push_back(s.count);
        double mean_val = s.count > 0 ? (s.sum_price / s.count) : 0.0;
        out_mean.push_back(mean_val);
        out_total_vol.push_back(s.total_volume);
        double vwap_val = s.total_volume > 0 ? (s.sum_price_volume / s.total_volume) : mean_val;
        out_vwap.push_back(vwap_val);
    }

    auto c_w_start = Column::from_vector<int64_t>(out_w_start, DeviceType::CPU, "window_start");
    auto c_w_end = Column::from_vector<int64_t>(out_w_end, DeviceType::CPU, "window_end");
    auto c_key = Column::from_strings(out_keys, DeviceType::CPU, "key");
    auto c_min = Column::from_vector<double>(out_min, DeviceType::CPU, "min_price");
    auto c_max = Column::from_vector<double>(out_max, DeviceType::CPU, "max_price");
    auto c_first = Column::from_vector<double>(out_first, DeviceType::CPU, "first_price");
    auto c_last = Column::from_vector<double>(out_last, DeviceType::CPU, "last_price");
    auto c_sum = Column::from_vector<double>(out_sum, DeviceType::CPU, "sum_price");
    auto c_count = Column::from_vector<int64_t>(out_count, DeviceType::CPU, "count");
    auto c_mean = Column::from_vector<double>(out_mean, DeviceType::CPU, "mean_price");
    auto c_vol = Column::from_vector<int64_t>(out_total_vol, DeviceType::CPU, "total_volume");
    auto c_vwap = Column::from_vector<double>(out_vwap, DeviceType::CPU, "vwap");

    return Table::create({c_w_start, c_w_end, c_key, c_min, c_max, c_first,
                          c_last, c_sum, c_count, c_mean, c_vol, c_vwap});
}

// ==============================================================================
// ContinuousQueryEngine Implementation
// ==============================================================================

void ContinuousQueryEngine::add_rule(const ContinuousRule& rule) {
    std::lock_guard<std::mutex> lock(mutex_);
    rules_.push_back(rule);
}

void ContinuousQueryEngine::remove_rule(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    rules_.erase(std::remove_if(rules_.begin(), rules_.end(),
                                [&](const ContinuousRule& r) { return r.name == name; }),
                 rules_.end());
}

void ContinuousQueryEngine::clear_rules() {
    std::lock_guard<std::mutex> lock(mutex_);
    rules_.clear();
}

size_t ContinuousQueryEngine::rule_count() const {
    return rules_.size();
}

std::shared_ptr<Table> ContinuousQueryEngine::evaluate(const Table& batch,
                                                      std::vector<std::pair<std::string, size_t>>& triggered_alerts) {
    triggered_alerts.clear();
    size_t n = batch.num_rows();
    if (n == 0) return Table::create({});

    auto col_key = batch.get_column("key");
    auto col_price = batch.get_column("price");
    auto col_vol = batch.get_column("volume");

    const double* prices = col_price ? col_price->data<double>() : nullptr;
    const int64_t* volumes = col_vol ? col_vol->data<int64_t>() : nullptr;

    std::vector<uint8_t> matched_mask(n, 0);

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& rule : rules_) {
            size_t match_count = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!rule.symbol_filter.empty() && col_key) {
                    if (col_key->get_string(i) != rule.symbol_filter) {
                        continue;
                    }
                }
                if (prices) {
                    if (prices[i] < rule.min_price || prices[i] > rule.max_price) {
                        continue;
                    }
                }
                if (volumes) {
                    if (volumes[i] < rule.min_volume) {
                        continue;
                    }
                }

                // Passed all filters for this rule
                matched_mask[i] = 1;
                ++match_count;
            }
            if (match_count > 0) {
                triggered_alerts.emplace_back(rule.name, match_count);
            }
        }
    }

    auto mask_col = Column::from_vector<uint8_t>(matched_mask, DeviceType::CPU, "mask");
    return batch.filter(*mask_col);
}

} // namespace streaming
} // namespace openkl

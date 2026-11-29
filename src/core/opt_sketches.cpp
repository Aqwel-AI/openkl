#include "openkl/optimizer/sketches.hpp"
#include <cstring>
#include <cmath>
#include <algorithm>

namespace openkl {
namespace optimizer {

double HyperLogLog64::compute_alpha(size_t m) {
    if (m == 16) return 0.673;
    if (m == 32) return 0.697;
    if (m == 64) return 0.709;
    return 0.7213 / (1.0 + 1.079 / static_cast<double>(m));
}

HyperLogLog64::HyperLogLog64(uint8_t precision)
    : precision_(std::min<uint8_t>(18, std::max<uint8_t>(4, precision))),
      m_(static_cast<size_t>(1) << precision_),
      alpha_m_(compute_alpha(m_)),
      registers_(m_, 0) {}

void HyperLogLog64::clear() {
    std::fill(registers_.begin(), registers_.end(), 0);
}

void HyperLogLog64::add_hash(uint64_t hash_val) {
    size_t j = hash_val >> (64 - precision_);
    uint64_t w = hash_val << precision_;
    uint8_t rho = 1;
    if (w == 0) {
        rho = static_cast<uint8_t>(64 - precision_ + 1);
    } else {
#if defined(__GNUC__) || defined(__clang__)
        rho = static_cast<uint8_t>(__builtin_clzll(w) + 1);
#else
        while ((w & 0x8000000000000000ULL) == 0 && rho <= (64 - precision_)) {
            rho++;
            w <<= 1;
        }
#endif
    }
    if (rho > registers_[j]) {
        registers_[j] = rho;
    }
}

void HyperLogLog64::add_int64(int64_t val) {
    add_hash(hash64(static_cast<uint64_t>(val)));
}

void HyperLogLog64::add_double(double val) {
    uint64_t u;
    std::memcpy(&u, &val, sizeof(double));
    add_hash(hash64(u));
}

void HyperLogLog64::add_string(const std::string& str) {
    add_hash(hash_bytes64(str.data(), str.size()));
}

void HyperLogLog64::add_bytes(const void* data, size_t len) {
    add_hash(hash_bytes64(data, len));
}

void HyperLogLog64::add_column(const Column& col) {
    size_t n = col.size();
    DataType dt = col.type();
    if (dt == DataType::Int32) {
        const int32_t* ptr = col.data<int32_t>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) add_int64(ptr[i]);
        }
    } else if (dt == DataType::Int64) {
        const int64_t* ptr = col.data<int64_t>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) add_int64(ptr[i]);
        }
    } else if (dt == DataType::Float32) {
        const float* ptr = col.data<float>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) add_double(static_cast<double>(ptr[i]));
        }
    } else if (dt == DataType::Float64) {
        const double* ptr = col.data<double>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) add_double(ptr[i]);
        }
    } else if (dt == DataType::String) {
        for (size_t i = 0; i < n; ++i) {
            add_string(std::string(col.get_string(i)));
        }
    } else {
        const uint8_t* ptr = col.data<uint8_t>();
        size_t elem_size = data_type_size(dt);
        if (ptr && elem_size > 0) {
            for (size_t i = 0; i < n; ++i) {
                add_bytes(ptr + i * elem_size, elem_size);
            }
        }
    }
}

void HyperLogLog64::add_table_column(const Table& table, const std::string& col_name) {
    auto col = table.get_column(col_name);
    if (col) {
        add_column(*col);
    }
}

double HyperLogLog64::estimate_cardinality() const {
    double sum = 0.0;
    size_t zeros = 0;
    for (size_t j = 0; j < m_; ++j) {
        uint8_t val = registers_[j];
        if (val == 0) zeros++;
        sum += std::ldexp(1.0, -static_cast<int>(val));
    }

    double E = alpha_m_ * static_cast<double>(m_) * static_cast<double>(m_) / sum;

    // Small range linear counting correction
    if (E <= 2.5 * static_cast<double>(m_)) {
        if (zeros > 0) {
            return static_cast<double>(m_) * std::log(static_cast<double>(m_) / static_cast<double>(zeros));
        }
    }

    // Large range 64-bit correction
    static constexpr double TWO_64 = 18446744073709551616.0;
    if (E > (1.0 / 30.0) * TWO_64) {
        return -TWO_64 * std::log1p(-E / TWO_64);
    }

    return E;
}

void HyperLogLog64::merge(const HyperLogLog64& other) {
    if (precision_ != other.precision_) {
        throw std::invalid_argument("HyperLogLog64 merge requires identical precision");
    }
    for (size_t j = 0; j < m_; ++j) {
        registers_[j] = std::max(registers_[j], other.registers_[j]);
    }
}

HyperLogLog64 HyperLogLog64::compute_union(const HyperLogLog64& a, const HyperLogLog64& b) {
    HyperLogLog64 res = a;
    res.merge(b);
    return res;
}

double HyperLogLog64::estimate_intersection(const HyperLogLog64& a, const HyperLogLog64& b) {
    double card_a = a.estimate_cardinality();
    double card_b = b.estimate_cardinality();
    HyperLogLog64 u = compute_union(a, b);
    double card_u = u.estimate_cardinality();
    double inter = card_a + card_b - card_u;
    return std::max(0.0, inter);
}

double HyperLogLog64::estimate_jaccard(const HyperLogLog64& a, const HyperLogLog64& b) {
    HyperLogLog64 u = compute_union(a, b);
    double card_u = u.estimate_cardinality();
    if (card_u <= 0.0) return 1.0;
    double inter = estimate_intersection(a, b);
    return std::min(1.0, std::max(0.0, inter / card_u));
}

// -----------------------------------------------------------------------------
// CountMinSketch64 Implementation
// -----------------------------------------------------------------------------

CountMinSketch64::CountMinSketch64(size_t width, size_t depth, bool conservative)
    : width_(std::max<size_t>(64, width)),
      depth_(std::max<size_t>(1, depth)),
      conservative_(conservative),
      total_count_(0),
      table_(depth_, std::vector<int32_t>(width_, 0)),
      seeds_(depth_) {
    // Generate distinct prime seeds for each row
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < depth_; ++i) {
        seeds_[i] = seed;
        seed = hash64(seed + 0x517cc1b727220a95ULL);
    }
}

void CountMinSketch64::clear() {
    total_count_ = 0;
    for (auto& row : table_) {
        std::fill(row.begin(), row.end(), 0);
    }
    tracked_keys_.clear();
}

uint64_t CountMinSketch64::hash_row(size_t row, uint64_t item_hash) const {
    uint64_t h = item_hash ^ seeds_[row];
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h % width_;
}

void CountMinSketch64::update_hash(uint64_t item_hash, int32_t count) {
    if (count <= 0) return;
    total_count_ += count;

    if (conservative_) {
        int32_t min_val = estimate_hash(item_hash);
        int32_t target = min_val + count;
        for (size_t r = 0; r < depth_; ++r) {
            size_t col = hash_row(r, item_hash);
            if (table_[r][col] < target) {
                table_[r][col] = target;
            }
        }
    } else {
        for (size_t r = 0; r < depth_; ++r) {
            size_t col = hash_row(r, item_hash);
            table_[r][col] += count;
        }
    }
}

void CountMinSketch64::update_string(const std::string& str, int32_t count) {
    uint64_t h = hash_bytes64(str.data(), str.size());
    tracked_keys_[str] = h;
    update_hash(h, count);
}

void CountMinSketch64::update_int64(int64_t val, int32_t count) {
    uint64_t h = hash64(static_cast<uint64_t>(val));
    std::string key = std::to_string(val);
    tracked_keys_[key] = h;
    update_hash(h, count);
}

void CountMinSketch64::update_column(const Column& col) {
    size_t n = col.size();
    DataType dt = col.type();
    if (dt == DataType::Int32) {
        const int32_t* ptr = col.data<int32_t>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) update_int64(ptr[i]);
        }
    } else if (dt == DataType::Int64) {
        const int64_t* ptr = col.data<int64_t>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) update_int64(ptr[i]);
        }
    } else if (dt == DataType::String) {
        for (size_t i = 0; i < n; ++i) update_string(std::string(col.get_string(i)));
    } else {
        for (size_t i = 0; i < n; ++i) update_int64(static_cast<int64_t>(i));
    }
}

int32_t CountMinSketch64::estimate_hash(uint64_t item_hash) const {
    int32_t min_val = INT32_MAX;
    for (size_t r = 0; r < depth_; ++r) {
        size_t col = hash_row(r, item_hash);
        min_val = std::min(min_val, table_[r][col]);
    }
    return min_val;
}

int32_t CountMinSketch64::estimate_string(const std::string& str) const {
    uint64_t h = hash_bytes64(str.data(), str.size());
    return estimate_hash(h);
}

int32_t CountMinSketch64::estimate_int64(int64_t val) const {
    uint64_t h = hash64(static_cast<uint64_t>(val));
    return estimate_hash(h);
}

int64_t CountMinSketch64::inner_product(const CountMinSketch64& a, const CountMinSketch64& b) {
    if (a.width_ != b.width_ || a.depth_ != b.depth_) {
        throw std::invalid_argument("CountMinSketch inner product requires matching dimensions");
    }
    int64_t min_dot = INT64_MAX;
    for (size_t r = 0; r < a.depth_; ++r) {
        int64_t dot = 0;
        for (size_t c = 0; c < a.width_; ++c) {
            dot += static_cast<int64_t>(a.table_[r][c]) * static_cast<int64_t>(b.table_[r][c]);
        }
        min_dot = std::min(min_dot, dot);
    }
    return min_dot;
}

std::vector<HeavyHitter> CountMinSketch64::get_heavy_hitters(double threshold_ratio) const {
    if (total_count_ <= 0) return {};
    int64_t threshold = static_cast<int64_t>(threshold_ratio * static_cast<double>(total_count_));
    if (threshold < 1) threshold = 1;

    std::vector<HeavyHitter> result;
    for (const auto& pair : tracked_keys_) {
        int32_t est = estimate_hash(pair.second);
        if (est >= threshold) {
            result.push_back({pair.first, pair.second, est});
        }
    }
    std::sort(result.begin(), result.end(), [](const HeavyHitter& a, const HeavyHitter& b) {
        return a.estimated_frequency > b.estimated_frequency;
    });
    return result;
}

void CountMinSketch64::merge(const CountMinSketch64& other) {
    if (width_ != other.width_ || depth_ != other.depth_) {
        throw std::invalid_argument("CountMinSketch merge requires identical dimensions");
    }
    total_count_ += other.total_count_;
    for (size_t r = 0; r < depth_; ++r) {
        for (size_t c = 0; c < width_; ++c) {
            table_[r][c] += other.table_[r][c];
        }
    }
    for (const auto& pair : other.tracked_keys_) {
        tracked_keys_.insert(pair);
    }
}

} // namespace optimizer
} // namespace openkl

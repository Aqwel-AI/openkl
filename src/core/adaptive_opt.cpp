#include "openkl/analytics/adaptive_opt.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace openkl {
namespace opt {

static inline uint64_t splitmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t hash_bytes(const void* data, size_t len, uint64_t seed = 0) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ULL ^ seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return splitmix64(h);
}

// -----------------------------------------------------------------------------
// HyperLogLog Implementation
// -----------------------------------------------------------------------------

HyperLogLogSketch::HyperLogLogSketch(uint8_t precision)
    : precision_(std::max<uint8_t>(4, std::min<uint8_t>(16, precision))),
      m_(1ULL << precision_),
      registers_(m_, 0) {
    if (m_ == 16) {
        alpha_m_ = 0.673;
    } else if (m_ == 32) {
        alpha_m_ = 0.697;
    } else if (m_ == 64) {
        alpha_m_ = 0.709;
    } else {
        alpha_m_ = 0.7213 / (1.0 + 1.079 / static_cast<double>(m_));
    }
}

void HyperLogLogSketch::add(uint64_t hash_val) {
    size_t idx = hash_val >> (64 - precision_);
    uint64_t w = (hash_val << precision_) | (1ULL << (precision_ - 1)); // ensure non-zero
    uint8_t lz = static_cast<uint8_t>(__builtin_clzll(w) + 1);
    if (lz > registers_[idx]) {
        registers_[idx] = lz;
    }
}

void HyperLogLogSketch::add_value(double val) {
    uint64_t h = hash_bytes(&val, sizeof(val));
    add(h);
}

void HyperLogLogSketch::add_string(const std::string& str) {
    uint64_t h = hash_bytes(str.data(), str.size());
    add(h);
}

void HyperLogLogSketch::add_column(const Column& col) {
    size_t rows = col.size();
    if (col.type() == DataType::Float32) {
        const float* p = col.data<float>();
        for (size_t i = 0; i < rows; ++i) add_value(p[i]);
    } else if (col.type() == DataType::Float64) {
        const double* p = col.data<double>();
        for (size_t i = 0; i < rows; ++i) add_value(p[i]);
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < rows; ++i) add_value(p[i]);
    } else if (col.type() == DataType::Int64) {
        const int64_t* p = col.data<int64_t>();
        for (size_t i = 0; i < rows; ++i) add_value(static_cast<double>(p[i]));
    }
}

double HyperLogLogSketch::estimate_cardinality() const {
    double z_inv = 0.0;
    size_t zero_regs = 0;

    for (size_t i = 0; i < m_; ++i) {
        uint8_t val = registers_[i];
        if (val == 0) zero_regs++;
        z_inv += std::ldexp(1.0, -static_cast<int>(val));
    }

    double e = alpha_m_ * static_cast<double>(m_) * static_cast<double>(m_) / z_inv;

    // Small range linear counting correction
    if (e <= 2.5 * static_cast<double>(m_)) {
        if (zero_regs > 0) {
            e = static_cast<double>(m_) * std::log(static_cast<double>(m_) / static_cast<double>(zero_regs));
        }
    }
    return e;
}

void HyperLogLogSketch::merge(const HyperLogLogSketch& other) {
    if (precision_ != other.precision_) return;
    for (size_t i = 0; i < m_; ++i) {
        registers_[i] = std::max(registers_[i], other.registers_[i]);
    }
}

// -----------------------------------------------------------------------------
// Count-Min Sketch Implementation
// -----------------------------------------------------------------------------

CountMinSketch::CountMinSketch(size_t width, size_t depth)
    : width_(std::max<size_t>(64, width)),
      depth_(std::max<size_t>(1, depth)),
      table_(depth_, std::vector<int32_t>(width_, 0)),
      hash_seeds_(depth_) {
    for (size_t i = 0; i < depth_; ++i) {
        hash_seeds_[i] = splitmix64(0x9e3779b97f4a7c15ULL * (i + 1));
    }
}

void CountMinSketch::update(uint64_t item, int32_t count) {
    for (size_t i = 0; i < depth_; ++i) {
        uint64_t h = hash_bytes(&item, sizeof(item), hash_seeds_[i]);
        size_t col = h % width_;
        table_[i][col] += count;
    }
}

void CountMinSketch::update_string(const std::string& str, int32_t count) {
    for (size_t i = 0; i < depth_; ++i) {
        uint64_t h = hash_bytes(str.data(), str.size(), hash_seeds_[i]);
        size_t col = h % width_;
        table_[i][col] += count;
    }
}

void CountMinSketch::update_column(const Column& col) {
    size_t rows = col.size();
    if (col.type() == DataType::Float32) {
        const float* p = col.data<float>();
        for (size_t i = 0; i < rows; ++i) update(*reinterpret_cast<const uint32_t*>(&p[i]));
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < rows; ++i) update(static_cast<uint64_t>(p[i]));
    } else if (col.type() == DataType::Int64) {
        const int64_t* p = col.data<int64_t>();
        for (size_t i = 0; i < rows; ++i) update(static_cast<uint64_t>(p[i]));
    }
}

int32_t CountMinSketch::estimate(uint64_t item) const {
    int32_t min_count = INT32_MAX;
    for (size_t i = 0; i < depth_; ++i) {
        uint64_t h = hash_bytes(&item, sizeof(item), hash_seeds_[i]);
        size_t col = h % width_;
        min_count = std::min(min_count, table_[i][col]);
    }
    return min_count;
}

int32_t CountMinSketch::estimate_string(const std::string& str) const {
    int32_t min_count = INT32_MAX;
    for (size_t i = 0; i < depth_; ++i) {
        uint64_t h = hash_bytes(str.data(), str.size(), hash_seeds_[i]);
        size_t col = h % width_;
        min_count = std::min(min_count, table_[i][col]);
    }
    return min_count;
}

// -----------------------------------------------------------------------------
// Dynamic Bloom Filter Implementation
// -----------------------------------------------------------------------------

DynamicBloomFilter::DynamicBloomFilter(size_t expected_items, double fpp) {
    if (expected_items == 0) expected_items = 1000;
    if (fpp <= 0.0 || fpp >= 1.0) fpp = 0.01;

    // m = - (n * ln(p)) / (ln(2)^2)
    double m = -static_cast<double>(expected_items) * std::log(fpp) / (0.69314718 * 0.69314718);
    num_bits_ = std::max<size_t>(64, static_cast<size_t>(std::ceil(m)));
    // k = (m / n) * ln(2)
    double k = (static_cast<double>(num_bits_) / static_cast<double>(expected_items)) * 0.69314718;
    num_hashes_ = std::max<size_t>(1, std::min<size_t>(16, static_cast<size_t>(std::round(k))));

    size_t num_bytes = (num_bits_ + 7) / 8;
    bits_.resize(num_bytes, 0);
}

void DynamicBloomFilter::insert(uint64_t hash_val) {
    uint64_t h1 = hash_val;
    uint64_t h2 = splitmix64(hash_val);
    for (size_t i = 0; i < num_hashes_; ++i) {
        uint64_t combined = h1 + i * h2;
        size_t bit_idx = combined % num_bits_;
        bits_[bit_idx / 8] |= (1 << (bit_idx % 8));
    }
}

void DynamicBloomFilter::insert_value(double val) {
    insert(hash_bytes(&val, sizeof(val)));
}

void DynamicBloomFilter::insert_string(const std::string& str) {
    insert(hash_bytes(str.data(), str.size()));
}

void DynamicBloomFilter::insert_column(const Column& col) {
    size_t rows = col.size();
    if (col.type() == DataType::Float32) {
        const float* p = col.data<float>();
        for (size_t i = 0; i < rows; ++i) insert_value(p[i]);
    } else if (col.type() == DataType::Float64) {
        const double* p = col.data<double>();
        for (size_t i = 0; i < rows; ++i) insert_value(p[i]);
    } else if (col.type() == DataType::Int32) {
        const int32_t* p = col.data<int32_t>();
        for (size_t i = 0; i < rows; ++i) insert_value(p[i]);
    } else if (col.type() == DataType::Int64) {
        const int64_t* p = col.data<int64_t>();
        for (size_t i = 0; i < rows; ++i) insert_value(static_cast<double>(p[i]));
    }
}

bool DynamicBloomFilter::contains(uint64_t hash_val) const {
    uint64_t h1 = hash_val;
    uint64_t h2 = splitmix64(hash_val);
    for (size_t i = 0; i < num_hashes_; ++i) {
        uint64_t combined = h1 + i * h2;
        size_t bit_idx = combined % num_bits_;
        if (!(bits_[bit_idx / 8] & (1 << (bit_idx % 8)))) {
            return false;
        }
    }
    return true;
}

bool DynamicBloomFilter::contains_value(double val) const {
    return contains(hash_bytes(&val, sizeof(val)));
}

bool DynamicBloomFilter::contains_string(const std::string& str) const {
    return contains(hash_bytes(str.data(), str.size()));
}

std::shared_ptr<Table> DynamicBloomFilter::filter_table(const Table& table, const std::string& probe_col) const {
    if (!table.has_column(probe_col)) {
        return std::make_shared<Table>(table);
    }
    auto col = table.get_column(probe_col);
    size_t rows = table.num_rows();
    std::vector<uint8_t> mask(rows, 0);

    if (col->type() == DataType::Float32) {
        const float* p = col->data<float>();
        for (size_t i = 0; i < rows; ++i) mask[i] = contains_value(p[i]) ? 1 : 0;
    } else if (col->type() == DataType::Float64) {
        const double* p = col->data<double>();
        for (size_t i = 0; i < rows; ++i) mask[i] = contains_value(p[i]) ? 1 : 0;
    } else if (col->type() == DataType::Int32) {
        const int32_t* p = col->data<int32_t>();
        for (size_t i = 0; i < rows; ++i) mask[i] = contains_value(p[i]) ? 1 : 0;
    } else if (col->type() == DataType::Int64) {
        const int64_t* p = col->data<int64_t>();
        for (size_t i = 0; i < rows; ++i) mask[i] = contains_value(static_cast<double>(p[i])) ? 1 : 0;
    }

    auto mask_col = Column::from_vector<uint8_t>(mask, DeviceType::CPU, "_bf_mask");
    return table.filter(*mask_col);
}

// -----------------------------------------------------------------------------
// Adaptive CBO Optimizer
// -----------------------------------------------------------------------------

JoinStrategy AdaptiveQueryOptimizer::select_join_strategy(size_t build_rows, size_t probe_rows, size_t broadcast_threshold) {
    (void)probe_rows;
    if (build_rows <= broadcast_threshold) {
        return JoinStrategy::Broadcast;
    }
    return JoinStrategy::HashShuffle;
}

std::vector<int> AdaptiveQueryOptimizer::reorder_joins(const std::vector<TableStats>& tables) {
    std::vector<int> order(tables.size());
    for (size_t i = 0; i < tables.size(); ++i) order[i] = static_cast<int>(i);

    // Sort relations by estimated row count ascending (smallest relation builds hash table first)
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return tables[a].row_count < tables[b].row_count;
    });
    return order;
}

std::shared_ptr<Table> AdaptiveQueryOptimizer::pushdown_bloom_filter(const Table& build_table, const std::string& build_key,
                                                                   const Table& probe_table, const std::string& probe_key) {
    if (!build_table.has_column(build_key)) {
        return std::make_shared<Table>(probe_table);
    }
    auto build_col = build_table.get_column(build_key);
    DynamicBloomFilter bf(build_table.num_rows(), 0.01);
    bf.insert_column(*build_col);
    return bf.filter_table(probe_table, probe_key);
}

} // namespace opt
} // namespace openkl

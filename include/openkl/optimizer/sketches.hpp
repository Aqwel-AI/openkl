#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

#include <cstdint>
#include <vector>
#include <string>
#include <cmath>
#include <memory>
#include <algorithm>
#include <unordered_map>
#include <utility>

namespace openkl {
namespace optimizer {

/**
 * High-quality 64-bit fast hash based on SplitMix64 / Murmur-style mixing.
 */
inline uint64_t hash64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline uint64_t hash_bytes64(const void* data, size_t len, uint64_t seed = 0x9e3779b97f4a7c15ULL) {
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    uint64_t h = seed ^ (len * 0xc6a4a7935bd1e995ULL);
    while (len >= 8) {
        uint64_t k;
        std::memcpy(&k, ptr, 8);
        k *= 0xc6a4a7935bd1e995ULL;
        k ^= k >> 47;
        k *= 0xc6a4a7935bd1e995ULL;
        h ^= k;
        h *= 0xc6a4a7935bd1e995ULL;
        ptr += 8;
        len -= 8;
    }
    if (len > 0) {
        uint64_t k = 0;
        std::memcpy(&k, ptr, len);
        h ^= k;
        h *= 0xc6a4a7935bd1e995ULL;
    }
    h ^= h >> 47;
    h *= 0xc6a4a7935bd1e995ULL;
    h ^= h >> 47;
    return h;
}

/**
 * Phase 281: HyperLogLog 64-bit Approximate Distinct Counting.
 * Precision p in [4, 18], m = 2^p registers.
 * Standard error <= 1.04 / sqrt(m).
 */
class HyperLogLog64 {
public:
    explicit HyperLogLog64(uint8_t precision = 12);
    ~HyperLogLog64() = default;

    // Ingestion
    void add_hash(uint64_t hash_val);
    void add_int64(int64_t val);
    void add_double(double val);
    void add_string(const std::string& str);
    void add_bytes(const void* data, size_t len);
    void add_column(const Column& col);
    void add_table_column(const Table& table, const std::string& col_name);

    // Cardinality & Set Operations
    double estimate_cardinality() const;
    void merge(const HyperLogLog64& other);
    static HyperLogLog64 compute_union(const HyperLogLog64& a, const HyperLogLog64& b);
    static double estimate_intersection(const HyperLogLog64& a, const HyperLogLog64& b);
    static double estimate_jaccard(const HyperLogLog64& a, const HyperLogLog64& b);

    // Properties
    uint8_t precision() const { return precision_; }
    size_t num_registers() const { return m_; }
    const std::vector<uint8_t>& registers() const { return registers_; }
    double standard_error() const { return 1.04 / std::sqrt(static_cast<double>(m_)); }
    void clear();

private:
    uint8_t precision_{12};
    size_t m_{4096};
    double alpha_m_{0.7213 / (1.0 + 1.079 / 4096.0)};
    std::vector<uint8_t> registers_;

    static double compute_alpha(size_t m);
};

/**
 * Phase 281: Count-Min Sketch with Heavy Hitters.
 * Frequency estimation and top-k heavy hitters detection.
 */
struct HeavyHitter {
    std::string key;
    uint64_t hash{0};
    int64_t estimated_frequency{0};
};

class CountMinSketch64 {
public:
    CountMinSketch64(size_t width = 2048, size_t depth = 5, bool conservative = true);
    ~CountMinSketch64() = default;

    // Updates
    void update_hash(uint64_t item_hash, int32_t count = 1);
    void update_string(const std::string& str, int32_t count = 1);
    void update_int64(int64_t val, int32_t count = 1);
    void update_column(const Column& col);

    // Point and Dot-Product Queries
    int32_t estimate_hash(uint64_t item_hash) const;
    int32_t estimate_string(const std::string& str) const;
    int32_t estimate_int64(int64_t val) const;
    static int64_t inner_product(const CountMinSketch64& a, const CountMinSketch64& b);

    // Heavy Hitters
    std::vector<HeavyHitter> get_heavy_hitters(double threshold_ratio = 0.01) const;
    void merge(const CountMinSketch64& other);

    // Getters
    size_t width() const { return width_; }
    size_t depth() const { return depth_; }
    int64_t total_count() const { return total_count_; }
    bool is_conservative() const { return conservative_; }
    void clear();

private:
    size_t width_{2048};
    size_t depth_{5};
    bool conservative_{true};
    int64_t total_count_{0};
    std::vector<std::vector<int32_t>> table_;
    std::vector<uint64_t> seeds_;
    std::unordered_map<std::string, uint64_t> tracked_keys_;

    uint64_t hash_row(size_t row, uint64_t item_hash) const;
};

} // namespace optimizer
} // namespace openkl

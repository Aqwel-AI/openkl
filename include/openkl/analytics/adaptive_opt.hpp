#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <cmath>

namespace openkl {
namespace opt {

// HyperLogLog cardinality estimator (64-bit hash, p precision bits -> m = 2^p registers)
class HyperLogLogSketch {
public:
    explicit HyperLogLogSketch(uint8_t precision = 10);
    ~HyperLogLogSketch() = default;

    void add(uint64_t hash_val);
    void add_value(double val);
    void add_string(const std::string& str);
    void add_column(const Column& col);

    // Get estimated distinct count
    double estimate_cardinality() const;

    // Merge another HLL sketch (union)
    void merge(const HyperLogLogSketch& other);

    uint8_t precision() const { return precision_; }
    size_t num_registers() const { return m_; }
    const std::vector<uint8_t>& registers() const { return registers_; }

private:
    uint8_t precision_{10};
    size_t m_{1024};
    double alpha_m_{0.7213 / (1.0 + 1.079 / 1024.0)};
    std::vector<uint8_t> registers_;
};

// Count-Min Sketch for frequency estimation & heavy hitters
class CountMinSketch {
public:
    CountMinSketch(size_t width = 1024, size_t depth = 4);
    ~CountMinSketch() = default;

    void update(uint64_t item, int32_t count = 1);
    void update_string(const std::string& str, int32_t count = 1);
    void update_column(const Column& col);

    int32_t estimate(uint64_t item) const;
    int32_t estimate_string(const std::string& str) const;

    size_t width() const { return width_; }
    size_t depth() const { return depth_; }

private:
    size_t width_{1024};
    size_t depth_{4};
    std::vector<std::vector<int32_t>> table_;
    std::vector<uint64_t> hash_seeds_;
};

// Dynamic Bloom Filter for runtime pushdown in multi-stage joins
class DynamicBloomFilter {
public:
    explicit DynamicBloomFilter(size_t expected_items = 10000, double fpp = 0.01);
    ~DynamicBloomFilter() = default;

    void insert(uint64_t hash_val);
    void insert_value(double val);
    void insert_string(const std::string& str);
    void insert_column(const Column& col);

    bool contains(uint64_t hash_val) const;
    bool contains_value(double val) const;
    bool contains_string(const std::string& str) const;

    // Filter a table using Bloom filter pushdown on probe column
    std::shared_ptr<Table> filter_table(const Table& table, const std::string& probe_col) const;

    size_t num_bits() const { return num_bits_; }
    size_t num_hashes() const { return num_hashes_; }

private:
    size_t num_bits_{0};
    size_t num_hashes_{0};
    std::vector<uint8_t> bits_;
};

// Adaptive Cost-Based Optimizer (CBO)
enum class JoinStrategy {
    Broadcast,
    HashShuffle
};

struct TableStats {
    std::string name;
    size_t row_count;
    double distinct_keys;
    double data_size_bytes;
};

class AdaptiveQueryOptimizer {
public:
    AdaptiveQueryOptimizer() = default;
    ~AdaptiveQueryOptimizer() = default;

    // Dynamically choose between Broadcast Join and Hash Shuffle Join based on runtime statistics
    static JoinStrategy select_join_strategy(size_t build_rows, size_t probe_rows, size_t broadcast_threshold = 10000);

    // Reorder joins based on estimated runtime cardinalities (greedy CBO: smallest intermediate relations first)
    static std::vector<int> reorder_joins(const std::vector<TableStats>& tables);

    // Apply dynamic Bloom filter pushdown from build side onto probe side
    static std::shared_ptr<Table> pushdown_bloom_filter(const Table& build_table, const std::string& build_key,
                                                        const Table& probe_table, const std::string& probe_key);
};

} // namespace opt
} // namespace openkl

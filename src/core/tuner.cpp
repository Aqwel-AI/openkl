#include "openkl/analytics/tuner.hpp"
#include "openkl/compute/engine.hpp"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace openkl {
namespace tuner {

// =============================================================================
// String Helpers
// =============================================================================

std::string index_type_to_string(IndexType type) {
    switch (type) {
        case IndexType::Zonemap: return "Zonemap";
        case IndexType::Bitmap: return "Bitmap";
        case IndexType::BTree: return "BTree";
        case IndexType::InvertedHash: return "InvertedHash";
        default: return "None";
    }
}

IndexType string_to_index_type(const std::string& str) {
    std::string s = str;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "zonemap" || s == "zone") return IndexType::Zonemap;
    if (s == "bitmap" || s == "bit") return IndexType::Bitmap;
    if (s == "btree" || s == "b-tree" || s == "sorted") return IndexType::BTree;
    if (s == "hash" || s == "invertedhash") return IndexType::InvertedHash;
    return IndexType::None;
}

// =============================================================================
// QueryTelemetryCollector Implementation
// =============================================================================

QueryTelemetryCollector& QueryTelemetryCollector::instance() {
    static QueryTelemetryCollector collector;
    return collector;
}

void QueryTelemetryCollector::record_scan(const std::string& table, const std::string& col, size_t rows, double runtime_ms) {
    std::string key = table + "." + col;
    auto& s = stats_map_[key];
    s.table_name = table;
    s.column_name = col;
    s.scan_count++;
    s.total_runtime_ms += runtime_ms;
    (void)rows;
}

void QueryTelemetryCollector::record_filter(const std::string& table, const std::string& col, const std::string& op, double selectivity, double runtime_ms) {
    std::string key = table + "." + col;
    auto& s = stats_map_[key];
    s.table_name = table;
    s.column_name = col;
    s.filter_count++;
    s.total_selectivity += selectivity;
    s.total_runtime_ms += runtime_ms;
    (void)op;
}

void QueryTelemetryCollector::record_sort(const std::string& table, const std::string& col, double runtime_ms) {
    std::string key = table + "." + col;
    auto& s = stats_map_[key];
    s.table_name = table;
    s.column_name = col;
    s.sort_count++;
    s.total_runtime_ms += runtime_ms;
}

void QueryTelemetryCollector::record_join(const std::string& table, const std::string& col, const std::string& partner_table, const std::string& partner_col) {
    std::string key = table + "." + col;
    auto& s = stats_map_[key];
    s.table_name = table;
    s.column_name = col;
    s.join_count++;
    (void)partner_table;
    (void)partner_col;
}

ColumnAccessStats QueryTelemetryCollector::get_stats(const std::string& table, const std::string& col) const {
    std::string key = table + "." + col;
    auto it = stats_map_.find(key);
    if (it != stats_map_.end()) {
        return it->second;
    }
    ColumnAccessStats empty;
    empty.table_name = table;
    empty.column_name = col;
    return empty;
}

std::vector<ColumnAccessStats> QueryTelemetryCollector::all_stats() const {
    std::vector<ColumnAccessStats> res;
    res.reserve(stats_map_.size());
    for (const auto& kv : stats_map_) {
        res.push_back(kv.second);
    }
    return res;
}

void QueryTelemetryCollector::reset() {
    stats_map_.clear();
}

// =============================================================================
// Helper: Extract double scalar value from Column
// =============================================================================

static inline double get_col_val(const Column& col, size_t i) {
    if (col.type() == DataType::Float32) {
        return reinterpret_cast<const float*>(col.buffer()->data())[i];
    } else if (col.type() == DataType::Float64) {
        return reinterpret_cast<const double*>(col.buffer()->data())[i];
    } else if (col.type() == DataType::Int32) {
        return static_cast<double>(reinterpret_cast<const int32_t*>(col.buffer()->data())[i]);
    } else if (col.type() == DataType::Int64) {
        return static_cast<double>(reinterpret_cast<const int64_t*>(col.buffer()->data())[i]);
    } else if (col.type() == DataType::UInt8) {
        return static_cast<double>(reinterpret_cast<const uint8_t*>(col.buffer()->data())[i]);
    }
    return 0.0;
}

static inline bool evaluate_op(double val, const std::string& op, double threshold) {
    if (op == "==" || op == "=") return val == threshold;
    if (op == "!=") return val != threshold;
    if (op == ">") return val > threshold;
    if (op == ">=") return val >= threshold;
    if (op == "<") return val < threshold;
    if (op == "<=") return val <= threshold;
    return false;
}

// =============================================================================
// ZonemapIndex Implementation
// =============================================================================

ZonemapIndex::ZonemapIndex(const Column& col, size_t block_size)
    : col_name_(col.name()), block_size_(std::max(size_t(1), block_size)) {
    size_t n = col.size();
    size_t num_blocks = (n + block_size_ - 1) / block_size_;
    blocks_.reserve(num_blocks);

    for (size_t b = 0; b < num_blocks; ++b) {
        size_t start = b * block_size_;
        size_t end = std::min(n, start + block_size_);

        double min_v = std::numeric_limits<double>::infinity();
        double max_v = -std::numeric_limits<double>::infinity();

        for (size_t i = start; i < end; ++i) {
            double v = get_col_val(col, i);
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }

        ZonemapBlock blk;
        blk.start_row = start;
        blk.end_row = end;
        blk.min_val = min_v;
        blk.max_val = max_v;
        blk.has_nulls = false;
        blocks_.push_back(blk);
    }
    col_ref_ = std::make_shared<Column>(col);
}

std::vector<uint32_t> ZonemapIndex::lookup(const std::string& op, double val) const {
    std::vector<uint32_t> matches;
    if (!col_ref_) return matches;

    for (const auto& blk : blocks_) {
        // 1. Block-level pruning check
        if (blk.can_prune(op, val)) {
            continue; // Completely bypass reading this block!
        }

        // 2. Scan remaining active block
        for (size_t i = blk.start_row; i < blk.end_row; ++i) {
            double v = get_col_val(*col_ref_, i);
            if (evaluate_op(v, op, val)) {
                matches.push_back(static_cast<uint32_t>(i));
            }
        }
    }
    return matches;
}

size_t ZonemapIndex::pruned_blocks_count(const std::string& op, double val) const {
    size_t count = 0;
    for (const auto& blk : blocks_) {
        if (blk.can_prune(op, val)) count++;
    }
    return count;
}

// =============================================================================
// BitmapIndex Implementation
// =============================================================================

BitmapIndex::BitmapIndex(const Column& col)
    : col_name_(col.name()), num_rows_(col.size()) {
    size_t words = (num_rows_ + 63) / 64;

    for (size_t i = 0; i < num_rows_; ++i) {
        int64_t v = static_cast<int64_t>(get_col_val(col, i));
        auto& bm = bitmaps_[v];
        if (bm.empty()) {
            bm.assign(words, 0);
        }
        bm[i / 64] |= (1ULL << (i % 64));
    }
}

size_t BitmapIndex::size_bytes() const {
    size_t total = sizeof(BitmapIndex);
    size_t words = (num_rows_ + 63) / 64;
    total += bitmaps_.size() * (sizeof(int64_t) + words * sizeof(uint64_t));
    return total;
}

std::vector<uint32_t> BitmapIndex::lookup(const std::string& op, double val) const {
    std::vector<uint32_t> matches;
    size_t words = (num_rows_ + 63) / 64;
    std::vector<uint64_t> combined(words, 0);

    bool has_matches = false;
    for (const auto& kv : bitmaps_) {
        if (evaluate_op(static_cast<double>(kv.first), op, val)) {
            has_matches = true;
            for (size_t w = 0; w < words; ++w) {
                combined[w] |= kv.second[w];
            }
        }
    }

    if (!has_matches) return matches;

    // Decode set bits
    for (size_t w = 0; w < words; ++w) {
        uint64_t word = combined[w];
        while (word != 0) {
            int bit = __builtin_ctzll(word);
            size_t row = w * 64 + bit;
            if (row < num_rows_) {
                matches.push_back(static_cast<uint32_t>(row));
            }
            word &= ~(1ULL << bit);
        }
    }
    return matches;
}

// =============================================================================
// BTreeIndex Implementation
// =============================================================================

BTreeIndex::BTreeIndex(const Column& col)
    : col_name_(col.name()) {
    size_t n = col.size();
    sorted_entries_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t v = static_cast<int64_t>(get_col_val(col, i));
        sorted_entries_.emplace_back(v, static_cast<uint32_t>(i));
    }

    std::sort(sorted_entries_.begin(), sorted_entries_.end(),
              [](const std::pair<int64_t, uint32_t>& a, const std::pair<int64_t, uint32_t>& b) {
                  return a.first < b.first;
              });
}

std::vector<uint32_t> BTreeIndex::lookup(const std::string& op, double val) const {
    std::vector<uint32_t> matches;
    int64_t target = static_cast<int64_t>(std::round(val));

    auto comp = [](const std::pair<int64_t, uint32_t>& a, int64_t val) {
        return a.first < val;
    };
    auto comp_rev = [](int64_t val, const std::pair<int64_t, uint32_t>& b) {
        return val < b.first;
    };

    if (op == "==" || op == "=") {
        auto lower = std::lower_bound(sorted_entries_.begin(), sorted_entries_.end(), target, comp);
        auto upper = std::upper_bound(sorted_entries_.begin(), sorted_entries_.end(), target, comp_rev);
        matches.reserve(upper - lower);
        for (auto it = lower; it != upper; ++it) {
            matches.push_back(it->second);
        }
    } else if (op == "<") {
        auto lower = std::lower_bound(sorted_entries_.begin(), sorted_entries_.end(), target, comp);
        matches.reserve(lower - sorted_entries_.begin());
        for (auto it = sorted_entries_.begin(); it != lower; ++it) {
            matches.push_back(it->second);
        }
    } else if (op == "<=") {
        auto upper = std::upper_bound(sorted_entries_.begin(), sorted_entries_.end(), target, comp_rev);
        matches.reserve(upper - sorted_entries_.begin());
        for (auto it = sorted_entries_.begin(); it != upper; ++it) {
            matches.push_back(it->second);
        }
    } else if (op == ">") {
        auto upper = std::upper_bound(sorted_entries_.begin(), sorted_entries_.end(), target, comp_rev);
        matches.reserve(sorted_entries_.end() - upper);
        for (auto it = upper; it != sorted_entries_.end(); ++it) {
            matches.push_back(it->second);
        }
    } else if (op == ">=") {
        auto lower = std::lower_bound(sorted_entries_.begin(), sorted_entries_.end(), target, comp);
        matches.reserve(sorted_entries_.end() - lower);
        for (auto it = lower; it != sorted_entries_.end(); ++it) {
            matches.push_back(it->second);
        }
    }
    return matches;
}

// =============================================================================
// WorkloadAutoTuner Implementation
// =============================================================================

std::vector<IndexRecommendation> WorkloadAutoTuner::recommend_indices(
    const Table& table,
    double min_utility_threshold,
    const std::string& table_name
) {
    std::vector<IndexRecommendation> recommendations;
    size_t n = table.num_rows();
    if (n == 0) return recommendations;

    auto& collector = QueryTelemetryCollector::instance();

    for (size_t c = 0; c < table.num_columns(); ++c) {
        auto col = table.get_column(c);
        std::string col_name = col->name();
        auto stats = collector.get_stats(table_name, col_name);

        uint64_t filter_hits = stats.filter_count;
        double selectivity = stats.filter_count > 0 ? stats.average_selectivity() : 0.5;

        // Sample cardinality
        size_t sample_size = std::min(n, static_cast<size_t>(500));
        std::unordered_set<int64_t> sample_distinct;
        for (size_t i = 0; i < sample_size; ++i) {
            sample_distinct.insert(static_cast<int64_t>(get_col_val(*col, i)));
        }

        IndexRecommendation rec;
        rec.column_name = col_name;

        // Benefit estimation
        double benefit = (filter_hits + 1) * (1.0 - selectivity) * n * 0.001;

        if (sample_distinct.size() <= 32) {
            // Low-cardinality discrete column -> Bitmap Index
            rec.recommended_index = IndexType::Bitmap;
            rec.estimated_storage_kb = (sample_distinct.size() * ((n + 63) / 64) * 8.0) / 1024.0;
            rec.rationale = "Low distinct cardinality (" + std::to_string(sample_distinct.size()) +
                            ") highly suitable for vectorized bitset filtering.";
        } else if (stats.sort_count > 0 || (n >= 1024 && selectivity > 0.2)) {
            // Clustered or range-heavy query -> Zonemap
            rec.recommended_index = IndexType::Zonemap;
            rec.estimated_storage_kb = ((n / 1024.0) * sizeof(ZonemapBlock)) / 1024.0;
            rec.rationale = "Range query selectivity benefits from block-level min/max pruning at near-zero storage footprint.";
        } else {
            // High-cardinality point query -> BTree / Sorted Array
            rec.recommended_index = IndexType::BTree;
            rec.estimated_storage_kb = (n * 12.0) / 1024.0;
            rec.rationale = "High cardinality point and range queries benefit from O(log N) binary search traversal.";
        }

        rec.estimated_benefit = benefit;
        rec.net_utility = benefit / std::max(0.01, rec.estimated_storage_kb * 0.05);

        if (rec.net_utility >= min_utility_threshold || filter_hits > 0) {
            recommendations.push_back(rec);
        }
    }

    std::sort(recommendations.begin(), recommendations.end(),
              [](const IndexRecommendation& a, const IndexRecommendation& b) {
                  return a.net_utility > b.net_utility;
              });

    return recommendations;
}

std::string WorkloadAutoTuner::recommend_sort_key(
    const Table& table,
    const std::string& table_name
) {
    if (table.num_columns() == 0) return "";
    auto& collector = QueryTelemetryCollector::instance();

    std::string best_col = table.get_column(0)->name();
    double best_score = -1.0;

    for (size_t c = 0; c < table.num_columns(); ++c) {
        auto col = table.get_column(c);
        auto stats = collector.get_stats(table_name, col->name());

        double filter_weight = static_cast<double>(stats.filter_count);
        double range_prune_pot = (1.0 - stats.average_selectivity());
        double score = filter_weight * range_prune_pot + static_cast<double>(stats.sort_count) * 2.0;

        if (score > best_score) {
            best_score = score;
            best_col = col->name();
        }
    }

    return best_col;
}

// =============================================================================
// SelfDrivingTable Implementation
// =============================================================================

SelfDrivingTable::SelfDrivingTable(std::shared_ptr<Table> table, std::string table_name)
    : table_(std::move(table)), table_name_(std::move(table_name)) {}

void SelfDrivingTable::add_index(std::shared_ptr<BaseSecondaryIndex> idx) {
    if (!idx) return;
    indices_[idx->column_name()] = idx;
}

bool SelfDrivingTable::has_index(const std::string& col) const {
    return indices_.find(col) != indices_.end();
}

std::shared_ptr<BaseSecondaryIndex> SelfDrivingTable::get_index(const std::string& col) const {
    auto it = indices_.find(col);
    if (it != indices_.end()) return it->second;
    return nullptr;
}

void SelfDrivingTable::drop_index(const std::string& col) {
    indices_.erase(col);
}

std::vector<std::string> SelfDrivingTable::indexed_columns() const {
    std::vector<std::string> res;
    res.reserve(indices_.size());
    for (const auto& kv : indices_) {
        res.push_back(kv.first);
    }
    return res;
}

std::shared_ptr<Table> SelfDrivingTable::indexed_filter(const std::string& col, const std::string& op, double val) {
    if (!table_ || table_->num_rows() == 0) return table_;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<uint32_t> matching_indices;

    auto it = indices_.find(col);
    if (it != indices_.end()) {
        matching_indices = it->second->lookup(op, val);
    } else {
        // Fallback: sequential scan
        auto c = table_->get_column(col);
        if (c) {
            for (size_t i = 0; i < c->size(); ++i) {
                if (evaluate_op(get_col_val(*c, i), op, val)) {
                    matching_indices.push_back(static_cast<uint32_t>(i));
                }
            }
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double runtime_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double selectivity = static_cast<double>(matching_indices.size()) / static_cast<double>(table_->num_rows());

    // Record query execution trace
    QueryTelemetryCollector::instance().record_filter(table_name_, col, op, selectivity, runtime_ms);

    // Build filtered Table
    auto out_tbl = std::make_shared<Table>();
    for (size_t c = 0; c < table_->num_columns(); ++c) {
        auto src_col = table_->get_column(c);
        if (src_col->type() == DataType::Int64) {
            const int64_t* p = reinterpret_cast<const int64_t*>(src_col->buffer()->data());
            std::vector<int64_t> sliced(matching_indices.size());
            for (size_t k = 0; k < matching_indices.size(); ++k) sliced[k] = p[matching_indices[k]];
            out_tbl->add_column(Column::from_vector(sliced, DeviceType::CPU, src_col->name()));
        } else if (src_col->type() == DataType::Int32) {
            const int32_t* p = reinterpret_cast<const int32_t*>(src_col->buffer()->data());
            std::vector<int32_t> sliced(matching_indices.size());
            for (size_t k = 0; k < matching_indices.size(); ++k) sliced[k] = p[matching_indices[k]];
            out_tbl->add_column(Column::from_vector(sliced, DeviceType::CPU, src_col->name()));
        } else if (src_col->type() == DataType::Float64) {
            const double* p = reinterpret_cast<const double*>(src_col->buffer()->data());
            std::vector<double> sliced(matching_indices.size());
            for (size_t k = 0; k < matching_indices.size(); ++k) sliced[k] = p[matching_indices[k]];
            out_tbl->add_column(Column::from_vector(sliced, DeviceType::CPU, src_col->name()));
        } else if (src_col->type() == DataType::Float32) {
            const float* p = reinterpret_cast<const float*>(src_col->buffer()->data());
            std::vector<float> sliced(matching_indices.size());
            for (size_t k = 0; k < matching_indices.size(); ++k) sliced[k] = p[matching_indices[k]];
            out_tbl->add_column(Column::from_vector(sliced, DeviceType::CPU, src_col->name()));
        } else if (src_col->is_string()) {
            std::vector<std::string> sliced(matching_indices.size());
            const int32_t* offsets = src_col->offsets();
            const char* data = reinterpret_cast<const char*>(src_col->buffer()->data());
            for (size_t k = 0; k < matching_indices.size(); ++k) {
                uint32_t idx = matching_indices[k];
                sliced[k] = std::string(data + offsets[idx], offsets[idx + 1] - offsets[idx]);
            }
            out_tbl->add_column(Column::from_strings(sliced, DeviceType::CPU, src_col->name()));
        }
    }
    return out_tbl;
}

size_t SelfDrivingTable::auto_tune(double min_utility) {
    if (!table_) return 0;
    auto recs = WorkloadAutoTuner::recommend_indices(*table_, min_utility, table_name_);
    size_t created = 0;

    for (const auto& rec : recs) {
        if (has_index(rec.column_name)) continue;
        auto col = table_->get_column(rec.column_name);
        if (!col) continue;

        if (rec.recommended_index == IndexType::Zonemap) {
            add_index(std::make_shared<ZonemapIndex>(*col, 1024));
            created++;
        } else if (rec.recommended_index == IndexType::Bitmap) {
            add_index(std::make_shared<BitmapIndex>(*col));
            created++;
        } else if (rec.recommended_index == IndexType::BTree) {
            add_index(std::make_shared<BTreeIndex>(*col));
            created++;
        }
    }
    return created;
}

} // namespace tuner
} // namespace openkl

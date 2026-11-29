#include "openkl/optimizer/self_tuning.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace openkl {
namespace optimizer {

// -----------------------------------------------------------------------------
// BitSlicedIndex Implementation
// -----------------------------------------------------------------------------

BitSlicedIndex::BitSlicedIndex(uint8_t bit_width)
    : bit_width_(std::min<uint8_t>(32, std::max<uint8_t>(1, bit_width))),
      num_rows_(0),
      num_words_(0) {}

size_t BitSlicedIndex::memory_bytes() const {
    return bit_width_ * num_words_ * sizeof(uint64_t);
}

void BitSlicedIndex::build_from_uint32(const uint32_t* data, size_t num_rows) {
    num_rows_ = num_rows;
    num_words_ = (num_rows + 63) / 64;
    slices_.assign(bit_width_, std::vector<uint64_t>(num_words_, 0ULL));

    for (size_t i = 0; i < num_rows; ++i) {
        uint32_t val = data[i];
        size_t word_idx = i / 64;
        uint64_t bit_mask = 1ULL << (i % 64);

        for (uint8_t b = 0; b < bit_width_; ++b) {
            if ((val >> b) & 1U) {
                slices_[b][word_idx] |= bit_mask;
            }
        }
    }
}

void BitSlicedIndex::build(const Column& col) {
    size_t n = col.size();
    std::vector<uint32_t> buf(n, 0);
    DataType dt = col.type();

    if (dt == DataType::Int32 || dt == DataType::UInt32) {
        const uint32_t* ptr = col.data<uint32_t>();
        if (ptr) std::memcpy(buf.data(), ptr, n * sizeof(uint32_t));
    } else if (dt == DataType::Int64 || dt == DataType::UInt64) {
        const uint64_t* ptr = col.data<uint64_t>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint32_t>(ptr[i]);
        }
    } else if (dt == DataType::Float32) {
        const float* ptr = col.data<float>();
        if (ptr) {
            for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint32_t>(std::max(0.0f, ptr[i]));
        }
    } else {
        for (size_t i = 0; i < n; ++i) buf[i] = static_cast<uint32_t>(i);
    }
    build_from_uint32(buf.data(), n);
}

static std::vector<uint8_t> unpack_words_to_bytes(const std::vector<uint64_t>& words, size_t num_rows) {
    std::vector<uint8_t> result(num_rows, 0);
    for (size_t i = 0; i < num_rows; ++i) {
        if ((words[i / 64] >> (i % 64)) & 1ULL) {
            result[i] = 1;
        }
    }
    return result;
}

std::vector<uint8_t> BitSlicedIndex::evaluate_equal(uint32_t value) const {
    std::vector<uint64_t> eq_words(num_words_, ~0ULL);

    for (size_t w = 0; w < num_words_; ++w) {
        uint64_t m = ~0ULL;
        for (uint8_t b = 0; b < bit_width_; ++b) {
            uint64_t s = slices_[b][w];
            if ((value >> b) & 1U) {
                m &= s;
            } else {
                m &= ~s;
            }
        }
        eq_words[w] = m;
    }
    return unpack_words_to_bytes(eq_words, num_rows_);
}

std::vector<uint8_t> BitSlicedIndex::evaluate_less_than(uint32_t value) const {
    std::vector<uint64_t> lt_words(num_words_, 0ULL);

    for (size_t w = 0; w < num_words_; ++w) {
        uint64_t eq = ~0ULL;
        uint64_t lt = 0ULL;
        for (int b = static_cast<int>(bit_width_) - 1; b >= 0; --b) {
            uint64_t s = slices_[b][w];
            if ((value >> b) & 1U) {
                lt |= (eq & ~s);
                eq &= s;
            } else {
                eq &= ~s;
            }
        }
        lt_words[w] = lt;
    }
    return unpack_words_to_bytes(lt_words, num_rows_);
}

std::vector<uint8_t> BitSlicedIndex::evaluate_less_equal(uint32_t value) const {
    std::vector<uint64_t> le_words(num_words_, 0ULL);

    for (size_t w = 0; w < num_words_; ++w) {
        uint64_t eq = ~0ULL;
        uint64_t lt = 0ULL;
        for (int b = static_cast<int>(bit_width_) - 1; b >= 0; --b) {
            uint64_t s = slices_[b][w];
            if ((value >> b) & 1U) {
                lt |= (eq & ~s);
                eq &= s;
            } else {
                eq &= ~s;
            }
        }
        le_words[w] = lt | eq;
    }
    return unpack_words_to_bytes(le_words, num_rows_);
}

std::vector<uint8_t> BitSlicedIndex::evaluate_greater_than(uint32_t value) const {
    // x > value <=> !(x <= value)
    std::vector<uint8_t> le = evaluate_less_equal(value);
    for (size_t i = 0; i < num_rows_; ++i) {
        le[i] = le[i] ? 0 : 1;
    }
    return le;
}

std::vector<uint8_t> BitSlicedIndex::evaluate_greater_equal(uint32_t value) const {
    // x >= value <=> !(x < value)
    std::vector<uint8_t> lt = evaluate_less_than(value);
    for (size_t i = 0; i < num_rows_; ++i) {
        lt[i] = lt[i] ? 0 : 1;
    }
    return lt;
}

std::vector<uint8_t> BitSlicedIndex::evaluate_between(uint32_t low, uint32_t high) const {
    std::vector<uint8_t> ge = evaluate_greater_equal(low);
    std::vector<uint8_t> le = evaluate_less_equal(high);
    for (size_t i = 0; i < num_rows_; ++i) {
        ge[i] = (ge[i] && le[i]) ? 1 : 0;
    }
    return ge;
}

uint64_t BitSlicedIndex::compute_sum(const std::vector<uint8_t>& mask) const {
    std::vector<uint64_t> mask_words(num_words_, 0ULL);
    size_t limit = std::min(mask.size(), num_rows_);
    for (size_t i = 0; i < limit; ++i) {
        if (mask[i]) {
            mask_words[i / 64] |= (1ULL << (i % 64));
        }
    }

    uint64_t total = 0;
    for (uint8_t b = 0; b < bit_width_; ++b) {
        uint64_t slice_popcnt = 0;
        for (size_t w = 0; w < num_words_; ++w) {
            uint64_t active = slices_[b][w] & mask_words[w];
#if defined(__GNUC__) || defined(__clang__)
            slice_popcnt += __builtin_popcountll(active);
#else
            while (active) { active &= (active - 1); slice_popcnt++; }
#endif
        }
        total += slice_popcnt * (1ULL << b);
    }
    return total;
}

uint64_t BitSlicedIndex::compute_sum_all() const {
    std::vector<uint8_t> all_ones(num_rows_, 1);
    return compute_sum(all_ones);
}

// -----------------------------------------------------------------------------
// WorkloadAnalyzer Implementation
// -----------------------------------------------------------------------------

void WorkloadAnalyzer::clear() {
    filter_history_.clear();
    groupby_history_.clear();
}

void WorkloadAnalyzer::record_filter(const std::string& table, const std::string& col,
                                     const std::string& op, double sel) {
    for (auto& item : filter_history_) {
        if (item.table_name == table && item.column_name == col && item.op == op) {
            item.frequency++;
            item.selectivity = (item.selectivity + sel) / 2.0;
            return;
        }
    }
    filter_history_.push_back({table, col, op, sel, 1});
}

void WorkloadAnalyzer::record_group_by(const std::string& table, const std::string& group_col,
                                       const std::string& agg_col, const std::string& agg_op) {
    for (auto& item : groupby_history_) {
        if (item.table_name == table && item.group_col == group_col &&
            item.agg_col == agg_col && item.agg_op == agg_op) {
            item.frequency++;
            return;
        }
    }
    groupby_history_.push_back({table, group_col, agg_col, agg_op, 1});
}

std::vector<std::string> WorkloadAnalyzer::recommend_indices(const std::string& table, uint64_t min_frequency) const {
    std::unordered_map<std::string, uint64_t> col_scores;
    for (const auto& item : filter_history_) {
        if (item.table_name == table) {
            col_scores[item.column_name] += item.frequency;
        }
    }
    std::vector<std::pair<std::string, uint64_t>> sorted(col_scores.begin(), col_scores.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    std::vector<std::string> recommended;
    for (const auto& p : sorted) {
        if (p.second >= min_frequency) {
            recommended.push_back(p.first);
        }
    }
    return recommended;
}

std::vector<GroupByPattern> WorkloadAnalyzer::recommend_materialized_views(const std::string& table, uint64_t min_frequency) const {
    std::vector<GroupByPattern> recs;
    for (const auto& item : groupby_history_) {
        if (item.table_name == table && item.frequency >= min_frequency) {
            recs.push_back(item);
        }
    }
    std::sort(recs.begin(), recs.end(), [](const auto& a, const auto& b) {
        return a.frequency > b.frequency;
    });
    return recs;
}

// -----------------------------------------------------------------------------
// MaterializedView Implementation
// -----------------------------------------------------------------------------

MaterializedView::MaterializedView(ViewDefinition def)
    : def_(std::move(def)) {}

uint64_t MaterializedView::num_rows() const {
    return view_table_ ? view_table_->num_rows() : 0;
}

static double extract_double(const Column& col, size_t i) {
    switch (col.type()) {
        case DataType::Float64: {
            const double* p = col.data<double>();
            return p ? p[i] : 0.0;
        }
        case DataType::Float32: {
            const float* p = col.data<float>();
            return p ? static_cast<double>(p[i]) : 0.0;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            return p ? static_cast<double>(p[i]) : 0.0;
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            return p ? static_cast<double>(p[i]) : 0.0;
        }
        default: return 0.0;
    }
}

static std::string extract_string(const Column& col, size_t i) {
    if (col.type() == DataType::String) {
        return std::string(col.get_string(i));
    }
    return std::to_string(static_cast<int64_t>(extract_double(col, i)));
}

void MaterializedView::rebuild_table_from_store() {
    size_t n = agg_store_.size();
    std::vector<std::string> keys;
    std::vector<double> aggs;
    keys.reserve(n);
    aggs.reserve(n);

    for (const auto& pair : agg_store_) {
        keys.push_back(pair.first);
        double val = 0.0;
        if (def_.agg_op == "SUM") val = pair.second.sum;
        else if (def_.agg_op == "COUNT") val = static_cast<double>(pair.second.count);
        else if (def_.agg_op == "MIN") val = pair.second.min;
        else if (def_.agg_op == "MAX") val = pair.second.max;
        else if (def_.agg_op == "AVG") val = (pair.second.count > 0) ? (pair.second.sum / pair.second.count) : 0.0;
        else val = pair.second.sum;
        aggs.push_back(val);
    }

    auto col_key = Column::from_strings(keys);
    auto col_val = Column::from_vector(aggs);
    col_key->set_name(def_.group_by_col);
    col_val->set_name(def_.agg_col + "_" + def_.agg_op);

    view_table_ = std::make_shared<Table>();
    view_table_->add_column(col_key);
    view_table_->add_column(col_val);
}

void MaterializedView::build_initial(const Table& base_table) {
    agg_store_.clear();
    delta_rows_applied_ = 0;
    apply_delta(base_table);
}

void MaterializedView::apply_delta(const Table& delta_table) {
    auto g_col = delta_table.get_column(def_.group_by_col);
    auto a_col = delta_table.get_column(def_.agg_col);
    if (!g_col || !a_col) return;

    size_t n = delta_table.num_rows();
    delta_rows_applied_ += n;

    for (size_t i = 0; i < n; ++i) {
        std::string key = extract_string(*g_col, i);
        double val = extract_double(*a_col, i);

        auto& state = agg_store_[key];
        state.sum += val;
        state.count += 1;
        state.min = std::min(state.min, val);
        state.max = std::max(state.max, val);
    }

    rebuild_table_from_store();
}

// -----------------------------------------------------------------------------
// MaterializedViewEngine Implementation
// -----------------------------------------------------------------------------

void MaterializedViewEngine::register_view(const ViewDefinition& def, const Table& base_table) {
    auto view = std::make_shared<MaterializedView>(def);
    view->build_initial(base_table);
    views_[def.view_name] = view;
    registered_names_.push_back(def.view_name);
}

void MaterializedViewEngine::propagate_delta(const std::string& source_table, const Table& delta_table) {
    for (auto& pair : views_) {
        if (pair.second->definition().source_table == source_table) {
            pair.second->apply_delta(delta_table);
        }
    }
}

std::shared_ptr<MaterializedView> MaterializedViewEngine::get_view(const std::string& view_name) const {
    auto it = views_.find(view_name);
    if (it != views_.end()) return it->second;
    return nullptr;
}

bool MaterializedViewEngine::can_rewrite_query(const std::string& table, const std::string& group_col,
                                             const std::string& agg_col, const std::string& agg_op,
                                             std::string& out_view_name) const {
    for (const auto& pair : views_) {
        const auto& d = pair.second->definition();
        if (d.source_table == table && d.group_by_col == group_col &&
            d.agg_col == agg_col && d.agg_op == agg_op) {
            out_view_name = pair.first;
            return true;
        }
    }
    return false;
}

} // namespace optimizer
} // namespace openkl

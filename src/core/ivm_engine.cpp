#include "openkl/extensions/ivm_engine.hpp"
#include <iomanip>
#include <cmath>

namespace openkl {
namespace ivm {

namespace {

// Helper to extract a cell value as double
double get_cell_as_double(const std::shared_ptr<Column>& col, size_t row_idx) {
    if (!col || row_idx >= col->size()) return 0.0;
    switch (col->type()) {
        case DataType::Float64:
            return col->data<double>()[row_idx];
        case DataType::Float32:
            return static_cast<double>(col->data<float>()[row_idx]);
        case DataType::Int64:
            return static_cast<double>(col->data<int64_t>()[row_idx]);
        case DataType::Int32:
            return static_cast<double>(col->data<int32_t>()[row_idx]);
        case DataType::UInt8:
        case DataType::Bool:
            return static_cast<double>(col->data<uint8_t>()[row_idx]);
        case DataType::String: {
            std::string_view sv = col->get_string(row_idx);
            try {
                return std::stod(std::string(sv));
            } catch (...) {
                return 0.0;
            }
        }
        default:
            return 0.0;
    }
}

// Helper to extract a cell value as string
std::string get_cell_as_string(const std::shared_ptr<Column>& col, size_t row_idx) {
    if (!col || row_idx >= col->size()) return "";
    switch (col->type()) {
        case DataType::String:
            return std::string(col->get_string(row_idx));
        case DataType::Int64:
            return std::to_string(col->data<int64_t>()[row_idx]);
        case DataType::Int32:
            return std::to_string(col->data<int32_t>()[row_idx]);
        case DataType::Float64: {
            std::ostringstream ss;
            ss << std::setprecision(10) << col->data<double>()[row_idx];
            return ss.str();
        }
        case DataType::Float32: {
            std::ostringstream ss;
            ss << std::setprecision(7) << col->data<float>()[row_idx];
            return ss.str();
        }
        case DataType::Bool:
        case DataType::UInt8:
            return std::to_string(static_cast<int>(col->data<uint8_t>()[row_idx]));
        case DataType::Categorical: {
            const auto& cats = col->categories();
            int32_t cat_idx = col->data<int32_t>()[row_idx];
            if (cat_idx >= 0 && static_cast<size_t>(cat_idx) < cats.size()) {
                return cats[cat_idx];
            }
            return "";
        }
        default:
            return "";
    }
}

// Extract row data from a Table
JoinRowData extract_row(const Table& tbl, size_t row_idx) {
    JoinRowData r;
    for (size_t c = 0; c < tbl.num_columns(); ++c) {
        auto col = tbl.get_column(c);
        if (col->type() == DataType::String || col->type() == DataType::Categorical) {
            r.str_fields[col->name()] = get_cell_as_string(col, row_idx);
        } else {
            r.num_fields[col->name()] = get_cell_as_double(col, row_idx);
            r.str_fields[col->name()] = get_cell_as_string(col, row_idx);
        }
    }
    return r;
}

} // anonymous namespace

// ==============================================================================
// MaterializedView Implementation
// ==============================================================================

MaterializedView::MaterializedView(MaterializedViewSpec spec)
    : spec_(std::move(spec)) {
    stats_.speedup_vs_full_recompute = 1.0;
}

size_t MaterializedView::num_rows() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!spec_.aggs.empty()) {
        return groups_.size();
    }
    return materialized_joined_rows_.size();
}

bool MaterializedView::empty() const {
    return num_rows() == 0;
}

void MaterializedView::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    groups_.clear();
    base_rows_.clear();
    join_rows_.clear();
    materialized_joined_rows_.clear();
    stats_ = IVMStats{};
}

IVMStats MaterializedView::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

double MaterializedView::last_refresh_latency_us() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_.last_refresh_duration_us;
}

double MaterializedView::avg_refresh_latency_us() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stats_.total_deltas_applied == 0) return 0.0;
    return stats_.total_refresh_duration_us / static_cast<double>(stats_.total_deltas_applied);
}

void MaterializedView::apply_delta(const Table& delta_table, DeltaKind kind) {
    apply_delta(spec_.base_table, delta_table, kind);
}

void MaterializedView::apply_delta(const std::string& table_name, const Table& delta_table, DeltaKind kind) {
    auto start_time = std::chrono::high_resolution_clock::now();

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!spec_.join_table.empty()) {
            apply_join_delta_locked(table_name, delta_table, kind);
        } else {
            apply_aggregation_delta_locked(delta_table, kind);
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        double duration_us = std::chrono::duration<double, std::micro>(end_time - start_time).count();

        stats_.total_deltas_applied++;
        stats_.total_rows_processed += delta_table.num_rows();
        stats_.last_refresh_duration_us = duration_us;
        stats_.total_refresh_duration_us += duration_us;
        stats_.full_recomputes_avoided++;

        // Analytical speedup ratio: full recompute baseline (~0.05 us per total row processed) vs IVM delta latency
        double baseline_full_us = std::max(5.0, static_cast<double>(stats_.total_rows_processed) * 0.05);
        if (duration_us > 0.001) {
            stats_.speedup_vs_full_recompute = std::max(1.0, baseline_full_us / duration_us);
        }
    }
}

void MaterializedView::apply_update(const Table& old_batch, const Table& new_batch) {
    apply_update(spec_.base_table, old_batch, new_batch);
}

void MaterializedView::apply_update(const std::string& table_name, const Table& old_batch, const Table& new_batch) {
    apply_delta(table_name, old_batch, DeltaKind::Delete);
    apply_delta(table_name, new_batch, DeltaKind::Insert);
}

void MaterializedView::apply_aggregation_delta_locked(const Table& delta, DeltaKind kind) {
    if (delta.empty()) return;

    // Resolve group-by column pointers
    std::vector<std::shared_ptr<Column>> group_cols;
    for (const auto& g_name : spec_.group_by_cols) {
        if (!delta.has_column(g_name)) return;
        group_cols.push_back(delta.get_column(g_name));
    }

    // Resolve aggregate input column pointers
    std::vector<std::shared_ptr<Column>> agg_input_cols;
    for (const auto& agg : spec_.aggs) {
        if (!agg.input_col.empty() && delta.has_column(agg.input_col)) {
            agg_input_cols.push_back(delta.get_column(agg.input_col));
        } else {
            agg_input_cols.push_back(nullptr);
        }
    }

    size_t num_rows = delta.num_rows();
    std::vector<std::string> keys_to_delete;

    for (size_t r = 0; r < num_rows; ++r) {
        // Construct composite grouping key
        std::string comp_key;
        std::vector<std::string> key_vals;
        if (group_cols.empty()) {
            comp_key = "__global__";
        } else {
            for (size_t g = 0; g < group_cols.size(); ++g) {
                std::string v = get_cell_as_string(group_cols[g], r);
                key_vals.push_back(v);
                if (g > 0) comp_key += "\x1f";
                comp_key += v;
            }
        }

        auto it = groups_.find(comp_key);
        if (it == groups_.end()) {
            if (kind == DeltaKind::Delete) continue; // Nothing to delete
            GroupState new_gs;
            new_gs.key_values = std::move(key_vals);
            new_gs.agg_states.resize(spec_.aggs.size());
            auto insert_res = groups_.emplace(comp_key, std::move(new_gs));
            it = insert_res.first;
        }

        GroupState& gs = it->second;
        bool all_empty = true;

        for (size_t a = 0; a < spec_.aggs.size(); ++a) {
            const auto& as = spec_.aggs[a];
            SingleAggState& st = gs.agg_states[a];
            double val = agg_input_cols[a] ? get_cell_as_double(agg_input_cols[a], r) : 1.0;

            if (kind == DeltaKind::Insert) {
                switch (as.op) {
                    case AggOp::Count:
                        st.count++;
                        break;
                    case AggOp::Sum:
                        st.sum += val;
                        st.count++;
                        break;
                    case AggOp::Avg:
                        st.sum += val;
                        st.count++;
                        break;
                    case AggOp::Min:
                    case AggOp::Max:
                        st.values.insert(val);
                        st.count++;
                        break;
                }
            } else if (kind == DeltaKind::Delete) {
                switch (as.op) {
                    case AggOp::Count:
                        st.count = std::max<int64_t>(0, st.count - 1);
                        break;
                    case AggOp::Sum:
                        st.sum -= val;
                        st.count = std::max<int64_t>(0, st.count - 1);
                        break;
                    case AggOp::Avg:
                        st.sum -= val;
                        st.count = std::max<int64_t>(0, st.count - 1);
                        break;
                    case AggOp::Min:
                    case AggOp::Max: {
                        auto val_it = st.values.find(val);
                        if (val_it != st.values.end()) {
                            st.values.erase(val_it);
                        }
                        st.count = std::max<int64_t>(0, st.count - 1);
                        break;
                    }
                }
            }

            if (st.count > 0) {
                all_empty = false;
            }
        }

        if (all_empty && kind == DeltaKind::Delete) {
            keys_to_delete.push_back(comp_key);
        }
    }

    for (const auto& k : keys_to_delete) {
        groups_.erase(k);
    }
}

void MaterializedView::apply_join_delta_locked(const std::string& table_name, const Table& delta, DeltaKind kind) {
    if (delta.empty()) return;

    bool is_base = (table_name == spec_.base_table);
    bool is_join = (table_name == spec_.join_table);
    if (!is_base && !is_join) return;

    std::string key_col = is_base ? spec_.base_join_key : spec_.join_key;
    if (!delta.has_column(key_col)) return;

    auto col = delta.get_column(key_col);
    size_t num_rows = delta.num_rows();

    for (size_t r = 0; r < num_rows; ++r) {
        std::string key = get_cell_as_string(col, r);
        JoinRowData row_data = extract_row(delta, r);

        if (is_base) {
            if (kind == DeltaKind::Insert) {
                base_rows_[key].push_back(row_data);
                // Look up matching records in join_rows_
                auto jt = join_rows_.find(key);
                if (jt != join_rows_.end()) {
                    for (const auto& dim_row : jt->second) {
                        JoinRowData joined = row_data;
                        for (const auto& kv : dim_row.str_fields) {
                            joined.str_fields[kv.first] = kv.second;
                        }
                        for (const auto& kv : dim_row.num_fields) {
                            joined.num_fields[kv.first] = kv.second;
                        }
                        materialized_joined_rows_.push_back(joined);
                    }
                }
            } else if (kind == DeltaKind::Delete) {
                auto bt = base_rows_.find(key);
                if (bt != base_rows_.end() && !bt->second.empty()) {
                    bt->second.pop_back();
                    if (bt->second.empty()) base_rows_.erase(bt);
                }
                // Remove matching row from joined rows
                for (auto it = materialized_joined_rows_.rbegin(); it != materialized_joined_rows_.rend(); ++it) {
                    if (it->str_fields[key_col] == key) {
                        materialized_joined_rows_.erase(std::next(it).base());
                        break;
                    }
                }
            }
        } else {
            // is_join
            if (kind == DeltaKind::Insert) {
                join_rows_[key].push_back(row_data);
                auto bt = base_rows_.find(key);
                if (bt != base_rows_.end()) {
                    for (const auto& b_row : bt->second) {
                        JoinRowData joined = b_row;
                        for (const auto& kv : row_data.str_fields) {
                            joined.str_fields[kv.first] = kv.second;
                        }
                        for (const auto& kv : row_data.num_fields) {
                            joined.num_fields[kv.first] = kv.second;
                        }
                        materialized_joined_rows_.push_back(joined);
                    }
                }
            } else if (kind == DeltaKind::Delete) {
                auto jt = join_rows_.find(key);
                if (jt != join_rows_.end() && !jt->second.empty()) {
                    jt->second.pop_back();
                    if (jt->second.empty()) join_rows_.erase(jt);
                }
                for (auto it = materialized_joined_rows_.rbegin(); it != materialized_joined_rows_.rend(); ++it) {
                    if (it->str_fields[key_col] == key) {
                        materialized_joined_rows_.erase(std::next(it).base());
                        break;
                    }
                }
            }
        }
    }
}

std::shared_ptr<Table> MaterializedView::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);

    // If aggregation view:
    if (!spec_.aggs.empty()) {
        size_t N = groups_.size();
        std::vector<std::shared_ptr<Column>> out_cols;

        // Populate group-by columns
        size_t num_gcols = spec_.group_by_cols.size();
        for (size_t g = 0; g < num_gcols; ++g) {
            std::vector<std::string> vals;
            vals.reserve(N);
            for (const auto& kv : groups_) {
                if (g < kv.second.key_values.size()) {
                    vals.push_back(kv.second.key_values[g]);
                } else {
                    vals.push_back("");
                }
            }
            out_cols.push_back(Column::from_strings(vals, DeviceType::CPU, spec_.group_by_cols[g]));
        }

        // Populate aggregate columns
        for (size_t a = 0; a < spec_.aggs.size(); ++a) {
            const auto& as = spec_.aggs[a];
            if (as.op == AggOp::Count) {
                std::vector<int64_t> counts;
                counts.reserve(N);
                for (const auto& kv : groups_) {
                    counts.push_back(kv.second.agg_states[a].count);
                }
                out_cols.push_back(Column::from_vector(counts, DeviceType::CPU, as.output_col));
            } else {
                std::vector<double> vals;
                vals.reserve(N);
                for (const auto& kv : groups_) {
                    const auto& st = kv.second.agg_states[a];
                    double res = 0.0;
                    switch (as.op) {
                        case AggOp::Sum:
                            res = st.sum;
                            break;
                        case AggOp::Avg:
                            res = (st.count > 0) ? (st.sum / static_cast<double>(st.count)) : 0.0;
                            break;
                        case AggOp::Min:
                            res = (!st.values.empty()) ? *st.values.begin() : 0.0;
                            break;
                        case AggOp::Max:
                            res = (!st.values.empty()) ? *st.values.rbegin() : 0.0;
                            break;
                        default:
                            break;
                    }
                    vals.push_back(res);
                }
                out_cols.push_back(Column::from_vector(vals, DeviceType::CPU, as.output_col));
            }
        }

        return Table::create(out_cols);
    }

    // If raw join view:
    size_t N = materialized_joined_rows_.size();
    std::vector<std::shared_ptr<Column>> out_cols;

    if (N == 0) {
        return Table::create({});
    }

    // Collect all field names
    const auto& sample = materialized_joined_rows_[0];
    for (const auto& kv : sample.str_fields) {
        // If present in num_fields, make it numeric, else string
        if (sample.num_fields.count(kv.first)) {
            std::vector<double> vals;
            vals.reserve(N);
            for (const auto& r : materialized_joined_rows_) {
                auto it = r.num_fields.find(kv.first);
                vals.push_back(it != r.num_fields.end() ? it->second : 0.0);
            }
            out_cols.push_back(Column::from_vector(vals, DeviceType::CPU, kv.first));
        } else {
            std::vector<std::string> vals;
            vals.reserve(N);
            for (const auto& r : materialized_joined_rows_) {
                auto it = r.str_fields.find(kv.first);
                vals.push_back(it != r.str_fields.end() ? it->second : "");
            }
            out_cols.push_back(Column::from_strings(vals, DeviceType::CPU, kv.first));
        }
    }

    return Table::create(out_cols);
}

// ==============================================================================
// ContinuousViewEngine Implementation
// ==============================================================================

std::shared_ptr<MaterializedView> ContinuousViewEngine::create_view(const MaterializedViewSpec& spec) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto view = std::make_shared<MaterializedView>(spec);
    views_[spec.view_name] = view;
    return view;
}

void ContinuousViewEngine::register_view(std::shared_ptr<MaterializedView> view) {
    if (!view) return;
    std::lock_guard<std::mutex> lock(mutex_);
    views_[view->name()] = view;
}

std::shared_ptr<MaterializedView> ContinuousViewEngine::get_view(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = views_.find(name);
    if (it != views_.end()) {
        return it->second;
    }
    return nullptr;
}

bool ContinuousViewEngine::has_view(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return views_.find(name) != views_.end();
}

void ContinuousViewEngine::drop_view(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    views_.erase(name);
}

std::vector<std::string> ContinuousViewEngine::list_views() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> names;
    names.reserve(views_.size());
    for (const auto& kv : views_) {
        names.push_back(kv.first);
    }
    return names;
}

void ContinuousViewEngine::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    views_.clear();
}

void ContinuousViewEngine::propagate_delta(const std::string& table_name, const Table& delta, DeltaKind kind) {
    std::vector<std::shared_ptr<MaterializedView>> matching_views;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& kv : views_) {
            const auto& spec = kv.second->spec();
            if (spec.base_table == table_name || spec.join_table == table_name) {
                matching_views.push_back(kv.second);
            }
        }
    }

    for (auto& view : matching_views) {
        view->apply_delta(table_name, delta, kind);
    }
}

void ContinuousViewEngine::propagate_insert(const std::string& table_name, const Table& delta) {
    propagate_delta(table_name, delta, DeltaKind::Insert);
}

void ContinuousViewEngine::propagate_delete(const std::string& table_name, const Table& delta) {
    propagate_delta(table_name, delta, DeltaKind::Delete);
}

void ContinuousViewEngine::propagate_update(const std::string& table_name, const Table& old_batch, const Table& new_batch) {
    propagate_delete(table_name, old_batch);
    propagate_insert(table_name, new_batch);
}

IVMStats ContinuousViewEngine::get_aggregated_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    IVMStats agg;
    for (const auto& kv : views_) {
        auto s = kv.second->get_stats();
        agg.total_deltas_applied += s.total_deltas_applied;
        agg.total_rows_processed += s.total_rows_processed;
        agg.total_refresh_duration_us += s.total_refresh_duration_us;
        agg.full_recomputes_avoided += s.full_recomputes_avoided;
    }
    if (agg.total_deltas_applied > 0) {
        agg.last_refresh_duration_us = agg.total_refresh_duration_us / static_cast<double>(agg.total_deltas_applied);
        agg.speedup_vs_full_recompute = std::max(1.0, (static_cast<double>(agg.total_rows_processed) * 0.05) / std::max(0.1, agg.last_refresh_duration_us));
    }
    return agg;
}

} // namespace ivm
} // namespace openkl

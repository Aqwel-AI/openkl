#include "openkl/analytics/groupby_spill.hpp"
#include "openkl/storage/spill.hpp"
#include <unordered_map>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <limits>
#include <cmath>

namespace openkl {
namespace groupby_spill {

namespace {

struct Accumulator {
    double sum = 0.0;
    int64_t count = 0;
    double min_val = std::numeric_limits<double>::infinity();
    double max_val = -std::numeric_limits<double>::infinity();

    void update(double val) {
        if (std::isnan(val)) return;
        sum += val;
        count++;
        if (val < min_val) min_val = val;
        if (val > max_val) max_val = val;
    }

    void merge(const Accumulator& other) {
        sum += other.sum;
        count += other.count;
        if (other.min_val < min_val) min_val = other.min_val;
        if (other.max_val > max_val) max_val = other.max_val;
    }
};

std::string extract_key_string(const Table& table, const std::vector<std::string>& group_keys, size_t row) {
    std::string key;
    for (size_t i = 0; i < group_keys.size(); ++i) {
        auto col = table.get_column(group_keys[i]);
        if (i > 0) key.push_back('\x1f');
        if (col->type() == DataType::String || col->type() == DataType::Categorical) {
            key.append(col->get_string(row));
        } else if (col->type() == DataType::Int32) {
            key.append(std::to_string(col->data<int32_t>()[row]));
        } else if (col->type() == DataType::Int64 || col->type() == DataType::Timestamp) {
            key.append(std::to_string(col->data<int64_t>()[row]));
        } else if (col->type() == DataType::Float32) {
            key.append(std::to_string(col->data<float>()[row]));
        } else if (col->type() == DataType::Float64) {
            key.append(std::to_string(col->data<double>()[row]));
        } else if (col->type() == DataType::UInt8 || col->type() == DataType::Bool) {
            key.append(std::to_string(col->data<uint8_t>()[row]));
        }
    }
    return key;
}

std::vector<std::string> split_key(const std::string& key) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        size_t pos = key.find('\x1f', start);
        if (pos == std::string::npos) {
            parts.push_back(key.substr(start));
            break;
        }
        parts.push_back(key.substr(start, pos - start));
        start = pos + 1;
    }
    return parts;
}

} // anonymous namespace

std::shared_ptr<Table> SpillableGroupByEngine::aggregate(
    const Table& table,
    const std::vector<std::string>& group_keys,
    const std::vector<AggregationSpec>& aggregations,
    const SpillableGroupByOptions& options
) {
    size_t num_rows = table.num_rows();
    if (num_rows == 0) {
        // Return empty table with schema
        std::vector<std::shared_ptr<Column>> empty_cols;
        for (const auto& k : group_keys) {
            auto src_col = table.get_column(k);
            empty_cols.push_back(Column::create(src_col ? src_col->type() : DataType::String, 0, DeviceType::CPU, k));
        }
        for (const auto& agg : aggregations) {
            std::string out_n = agg.out_name.empty() ? (agg.col_name + "_" + agg.agg_op) : agg.out_name;
            DataType dt = (agg.agg_op == "count") ? DataType::Int64 : DataType::Float64;
            empty_cols.push_back(Column::create(dt, 0, DeviceType::CPU, out_n));
        }
        return std::make_shared<Table>(empty_cols);
    }

    size_t num_radix_bits = std::min<size_t>(std::max<size_t>(options.num_radix_bits, 1), 10);
    size_t num_buckets = 1 << num_radix_bits;

    std::string base_temp = options.spill_dir.empty() ? std::filesystem::temp_directory_path().string() : options.spill_dir;
    std::filesystem::path spill_path = std::filesystem::path(base_temp) / ("openkl_spill_groupby_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(spill_path);

    // Each bucket stores an in-memory aggregation map or spilled flag + list of spill files
    struct BucketState {
        bool spilled = false;
        std::unordered_map<std::string, std::vector<Accumulator>> in_mem_aggs;
        std::vector<size_t> row_buffer;
        std::vector<std::string> spill_files;
    };

    std::vector<BucketState> buckets(num_buckets);
    size_t total_in_memory_keys = 0;
    size_t max_keys_per_bucket = std::max<size_t>(options.max_in_memory_keys / num_buckets, 50);

    // Cache aggregation target column pointers
    std::vector<std::shared_ptr<Column>> agg_cols;
    agg_cols.reserve(aggregations.size());
    for (const auto& agg : aggregations) {
        agg_cols.push_back(table.get_column(agg.col_name));
    }

    auto extract_agg_val = [](const Column* col, size_t row) -> double {
        if (!col) return 1.0;
        switch (col->type()) {
            case DataType::Float32: return col->data<float>()[row];
            case DataType::Float64: return col->data<double>()[row];
            case DataType::Int32:   return static_cast<double>(col->data<int32_t>()[row]);
            case DataType::Int64:
            case DataType::Timestamp: return static_cast<double>(col->data<int64_t>()[row]);
            case DataType::UInt8:
            case DataType::Bool:    return static_cast<double>(col->data<uint8_t>()[row]);
            default: return 1.0;
        }
    };

    // First pass: Radix partition and aggregate
    for (size_t r = 0; r < num_rows; ++r) {
        std::string key = extract_key_string(table, group_keys, r);
        uint64_t h = std::hash<std::string>{}(key);
        size_t bucket_id = (h >> (64 - num_radix_bits)) % num_buckets;

        auto& b = buckets[bucket_id];

        if (b.spilled) {
            b.row_buffer.push_back(r);
            if (b.row_buffer.size() >= 5000) {
                // Flush row buffer to a spill slice
                std::string fname = (spill_path / ("bucket_" + std::to_string(bucket_id) + "_" + std::to_string(b.spill_files.size()) + ".okls")).string();
                // Create sub-table for row buffer
                std::vector<std::shared_ptr<Column>> slice_cols;
                for (size_t c = 0; c < table.num_columns(); ++c) {
                    auto orig = table.get_column(c);
                    // Slice indices
                    if (orig->type() == DataType::String || orig->type() == DataType::Categorical) {
                        std::vector<std::string> svec;
                        svec.reserve(b.row_buffer.size());
                        for (size_t idx : b.row_buffer) svec.emplace_back(orig->get_string(idx));
                        slice_cols.push_back(Column::from_strings(svec, DeviceType::CPU, orig->name()));
                    } else {
                        auto scol = Column::create(orig->type(), b.row_buffer.size(), DeviceType::CPU, orig->name());
                        for (size_t i = 0; i < b.row_buffer.size(); ++i) {
                            size_t src_idx = b.row_buffer[i];
                            switch (orig->type()) {
                                case DataType::Float32: scol->data<float>()[i] = orig->data<float>()[src_idx]; break;
                                case DataType::Float64: scol->data<double>()[i] = orig->data<double>()[src_idx]; break;
                                case DataType::Int32:   scol->data<int32_t>()[i] = orig->data<int32_t>()[src_idx]; break;
                                case DataType::Int64:   scol->data<int64_t>()[i] = orig->data<int64_t>()[src_idx]; break;
                                case DataType::UInt8:   scol->data<uint8_t>()[i] = orig->data<uint8_t>()[src_idx]; break;
                                default: break;
                            }
                        }
                        slice_cols.push_back(scol);
                    }
                }
                Table slice_tbl(slice_cols);
                spill::write_table(slice_tbl, fname);
                b.spill_files.push_back(fname);
                b.row_buffer.clear();
            }
            continue;
        }

        auto it = b.in_mem_aggs.find(key);
        if (it == b.in_mem_aggs.end()) {
            if (b.in_mem_aggs.size() >= max_keys_per_bucket || total_in_memory_keys >= options.max_in_memory_keys) {
                // Spill this bucket!
                b.spilled = true;
                b.row_buffer.push_back(r);
                continue;
            }
            std::vector<Accumulator> accs(aggregations.size());
            for (size_t a = 0; a < aggregations.size(); ++a) {
                accs[a].update(extract_agg_val(agg_cols[a].get(), r));
            }
            b.in_mem_aggs.emplace(std::move(key), std::move(accs));
            total_in_memory_keys++;
        } else {
            for (size_t a = 0; a < aggregations.size(); ++a) {
                it->second[a].update(extract_agg_val(agg_cols[a].get(), r));
            }
        }
    }

    // Flush any remaining row buffers in spilled buckets
    for (size_t b_idx = 0; b_idx < num_buckets; ++b_idx) {
        auto& b = buckets[b_idx];
        if (b.spilled && !b.row_buffer.empty()) {
            std::string fname = (spill_path / ("bucket_" + std::to_string(b_idx) + "_" + std::to_string(b.spill_files.size()) + ".okls")).string();
            std::vector<std::shared_ptr<Column>> slice_cols;
            for (size_t c = 0; c < table.num_columns(); ++c) {
                auto orig = table.get_column(c);
                if (orig->type() == DataType::String || orig->type() == DataType::Categorical) {
                    std::vector<std::string> svec;
                    svec.reserve(b.row_buffer.size());
                    for (size_t idx : b.row_buffer) svec.emplace_back(orig->get_string(idx));
                    slice_cols.push_back(Column::from_strings(svec, DeviceType::CPU, orig->name()));
                } else {
                    auto scol = Column::create(orig->type(), b.row_buffer.size(), DeviceType::CPU, orig->name());
                    for (size_t i = 0; i < b.row_buffer.size(); ++i) {
                        size_t src_idx = b.row_buffer[i];
                        switch (orig->type()) {
                            case DataType::Float32: scol->data<float>()[i] = orig->data<float>()[src_idx]; break;
                            case DataType::Float64: scol->data<double>()[i] = orig->data<double>()[src_idx]; break;
                            case DataType::Int32:   scol->data<int32_t>()[i] = orig->data<int32_t>()[src_idx]; break;
                            case DataType::Int64:   scol->data<int64_t>()[i] = orig->data<int64_t>()[src_idx]; break;
                            case DataType::UInt8:   scol->data<uint8_t>()[i] = orig->data<uint8_t>()[src_idx]; break;
                            default: break;
                        }
                    }
                    slice_cols.push_back(scol);
                }
            }
            Table slice_tbl(slice_cols);
            spill::write_table(slice_tbl, fname);
            b.spill_files.push_back(fname);
            b.row_buffer.clear();
        }
    }

    // Second pass: Process spilled buckets one-by-one with isolated memory
    for (size_t b_idx = 0; b_idx < num_buckets; ++b_idx) {
        auto& b = buckets[b_idx];
        if (!b.spilled) continue;

        for (const auto& file : b.spill_files) {
            auto slice_tbl = spill::read_table(file, DeviceType::CPU);
            if (!slice_tbl) continue;

            std::vector<std::shared_ptr<Column>> slice_agg_cols;
            for (const auto& agg : aggregations) {
                slice_agg_cols.push_back(slice_tbl->get_column(agg.col_name));
            }

            for (size_t sr = 0; sr < slice_tbl->num_rows(); ++sr) {
                std::string key = extract_key_string(*slice_tbl, group_keys, sr);
                auto it = b.in_mem_aggs.find(key);
                if (it == b.in_mem_aggs.end()) {
                    std::vector<Accumulator> accs(aggregations.size());
                    for (size_t a = 0; a < aggregations.size(); ++a) {
                        accs[a].update(extract_agg_val(slice_agg_cols[a].get(), sr));
                    }
                    b.in_mem_aggs.emplace(std::move(key), std::move(accs));
                } else {
                    for (size_t a = 0; a < aggregations.size(); ++a) {
                        it->second[a].update(extract_agg_val(slice_agg_cols[a].get(), sr));
                    }
                }
            }

            // Cleanup spill slice
            if (options.cleanup_temp) {
                std::filesystem::remove(file);
            }
        }
    }

    if (options.cleanup_temp) {
        std::filesystem::remove_all(spill_path);
    }

    // Merge all bucket results into unified table
    std::vector<std::string> final_keys;
    std::vector<std::vector<Accumulator>> final_accs;

    for (auto& b : buckets) {
        for (auto& pair : b.in_mem_aggs) {
            final_keys.push_back(pair.first);
            final_accs.push_back(std::move(pair.second));
        }
        b.in_mem_aggs.clear();
    }

    size_t result_rows = final_keys.size();

    // Reconstruct group key columns
    std::vector<std::shared_ptr<Column>> out_columns;
    out_columns.reserve(group_keys.size() + aggregations.size());

    std::vector<std::vector<std::string>> parsed_keys(group_keys.size());
    for (size_t k = 0; k < group_keys.size(); ++k) {
        parsed_keys[k].reserve(result_rows);
    }
    for (const auto& fk : final_keys) {
        auto parts = split_key(fk);
        for (size_t k = 0; k < group_keys.size(); ++k) {
            parsed_keys[k].push_back(k < parts.size() ? parts[k] : "");
        }
    }

    for (size_t k = 0; k < group_keys.size(); ++k) {
        auto orig = table.get_column(group_keys[k]);
        if (orig->type() == DataType::Int32) {
            std::vector<int32_t> ivals;
            ivals.reserve(result_rows);
            for (const auto& s : parsed_keys[k]) ivals.push_back(s.empty() ? 0 : std::stoi(s));
            out_columns.push_back(Column::from_vector<int32_t>(ivals, DeviceType::CPU, group_keys[k]));
        } else if (orig->type() == DataType::Int64 || orig->type() == DataType::Timestamp) {
            std::vector<int64_t> ivals;
            ivals.reserve(result_rows);
            for (const auto& s : parsed_keys[k]) ivals.push_back(s.empty() ? 0 : std::stoll(s));
            out_columns.push_back(Column::from_vector<int64_t>(ivals, DeviceType::CPU, group_keys[k]));
        } else if (orig->type() == DataType::Float32) {
            std::vector<float> fvals;
            fvals.reserve(result_rows);
            for (const auto& s : parsed_keys[k]) fvals.push_back(s.empty() ? 0.0f : std::stof(s));
            out_columns.push_back(Column::from_vector<float>(fvals, DeviceType::CPU, group_keys[k]));
        } else if (orig->type() == DataType::Float64) {
            std::vector<double> dvals;
            dvals.reserve(result_rows);
            for (const auto& s : parsed_keys[k]) dvals.push_back(s.empty() ? 0.0 : std::stod(s));
            out_columns.push_back(Column::from_vector<double>(dvals, DeviceType::CPU, group_keys[k]));
        } else {
            out_columns.push_back(Column::from_strings(parsed_keys[k], DeviceType::CPU, group_keys[k]));
        }
    }

    // Build aggregation columns
    for (size_t a = 0; a < aggregations.size(); ++a) {
        const auto& agg = aggregations[a];
        std::string out_name = agg.out_name.empty() ? (agg.col_name + "_" + agg.agg_op) : agg.out_name;

        if (agg.agg_op == "count") {
            std::vector<int64_t> counts;
            counts.reserve(result_rows);
            for (size_t r = 0; r < result_rows; ++r) {
                counts.push_back(final_accs[r][a].count);
            }
            out_columns.push_back(Column::from_vector<int64_t>(counts, DeviceType::CPU, out_name));
        } else {
            std::vector<double> vals;
            vals.reserve(result_rows);
            for (size_t r = 0; r < result_rows; ++r) {
                const auto& acc = final_accs[r][a];
                if (agg.agg_op == "sum") {
                    vals.push_back(acc.sum);
                } else if (agg.agg_op == "mean") {
                    vals.push_back(acc.count > 0 ? (acc.sum / acc.count) : 0.0);
                } else if (agg.agg_op == "min") {
                    vals.push_back(acc.min_val);
                } else if (agg.agg_op == "max") {
                    vals.push_back(acc.max_val);
                } else {
                    vals.push_back(acc.sum);
                }
            }
            out_columns.push_back(Column::from_vector<double>(vals, DeviceType::CPU, out_name));
        }
    }

    return std::make_shared<Table>(out_columns);
}

} // namespace groupby_spill
} // namespace openkl

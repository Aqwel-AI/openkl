#include "openkl/analytics/scan.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace openkl {
namespace scan {

std::vector<HivePartition> parse_hive_partitions(const std::string& path) {
    std::vector<HivePartition> result;
    std::string seg;
    std::stringstream ss(path);

    while (std::getline(ss, seg, '/')) {
        if (seg.empty()) continue;
        size_t eq_pos = seg.find('=');
        if (eq_pos != std::string::npos && eq_pos > 0 && eq_pos < seg.size() - 1) {
            std::string key = seg.substr(0, eq_pos);
            std::string val = seg.substr(eq_pos + 1);
            // Don't treat filenames like file=1.parquet as partition if it contains an extension
            if (val.find(".parquet") == std::string::npos && val.find(".csv") == std::string::npos) {
                result.push_back({key, val});
            }
        }
    }
    return result;
}

static bool is_integer_string(const std::string& s) {
    if (s.empty()) return false;
    size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
    if (i == s.size()) return false;
    for (; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    return true;
}

static bool is_double_string(const std::string& s) {
    if (s.empty()) return false;
    try {
        size_t idx = 0;
        (void)std::stod(s, &idx);
        return idx == s.size();
    } catch (...) {
        return false;
    }
}

std::vector<PartitionedFile> prune_hive_files(
    const std::vector<PartitionedFile>& files,
    const std::string& key,
    const std::string& op,
    const std::string& value) {

    std::vector<PartitionedFile> active;
    active.reserve(files.size());

    bool is_num = is_double_string(value);
    double num_target = is_num ? std::stod(value) : 0.0;

    for (const auto& f : files) {
        if (!f.has_partition(key)) {
            active.push_back(f);
            continue;
        }

        std::string f_val = f.get_partition_val(key);
        bool match = false;

        if (is_num && is_double_string(f_val)) {
            double f_num = std::stod(f_val);
            if (op == "==" || op == "=") match = (f_num == num_target);
            else if (op == "!=") match = (f_num != num_target);
            else if (op == ">") match = (f_num > num_target);
            else if (op == ">=") match = (f_num >= num_target);
            else if (op == "<") match = (f_num < num_target);
            else if (op == "<=") match = (f_num <= num_target);
            else match = true;
        } else {
            if (op == "==" || op == "=") match = (f_val == value);
            else if (op == "!=") match = (f_val != value);
            else if (op == ">") match = (f_val > value);
            else if (op == ">=") match = (f_val >= value);
            else if (op == "<") match = (f_val < value);
            else if (op == "<=") match = (f_val <= value);
            else match = true;
        }

        if (match) {
            active.push_back(f);
        }
    }

    return active;
}

std::vector<RowGroupStats> prune_row_groups(
    const std::vector<RowGroupStats>& row_groups,
    const std::string& col,
    const std::string& op,
    double val) {

    std::vector<RowGroupStats> active;
    active.reserve(row_groups.size());
    for (const auto& rg : row_groups) {
        if (rg.can_match(col, op, val)) {
            active.push_back(rg);
        }
    }
    return active;
}

void MultiFileScanSession::add_file(const std::string& path, int64_t file_size, int64_t num_rows) {
    PartitionedFile f;
    f.path = path;
    f.file_size = file_size;
    f.num_rows = num_rows;
    f.partitions = parse_hive_partitions(path);
    files_.push_back(f);
}

void MultiFileScanSession::set_projection(const std::vector<std::string>& columns) {
    projection_ = columns;
}

void MultiFileScanSession::add_partition_filter(const std::string& key, const std::string& op, const std::string& value) {
    partition_filters_.push_back({key, op, value});
}

std::vector<PartitionedFile> MultiFileScanSession::get_active_files() const {
    std::vector<PartitionedFile> active = files_;
    for (const auto& pf : partition_filters_) {
        active = prune_hive_files(active, pf.key, pf.op, pf.val);
    }
    return active;
}

std::shared_ptr<Table> MultiFileScanSession::assemble_tables(
    const std::vector<std::shared_ptr<Table>>& tables,
    const std::vector<PartitionedFile>& source_files) {

    if (tables.empty()) {
        return std::make_shared<Table>();
    }

    std::vector<std::shared_ptr<Table>> prepared;
    prepared.reserve(tables.size());

    for (size_t i = 0; i < tables.size(); ++i) {
        auto tbl = tables[i];
        if (!tbl || tbl->num_rows() == 0) continue;

        // Copy or wrap table to append partition columns
        auto enriched_tbl = std::make_shared<Table>();
        for (size_t c = 0; c < tbl->num_columns(); ++c) {
            enriched_tbl->add_column(tbl->get_column(c));
        }

        if (i < source_files.size()) {
            const auto& pf = source_files[i];
            size_t n_rows = tbl->num_rows();
            DeviceType dev = (tbl->num_columns() > 0) ? tbl->get_column(0)->device() : DeviceType::CPU;

            for (const auto& part : pf.partitions) {
                if (!enriched_tbl->has_column(part.key)) {
                    if (is_integer_string(part.value)) {
                        int64_t val = std::stoll(part.value);
                        std::vector<int64_t> vec(n_rows, val);
                        enriched_tbl->add_column(Column::from_vector<int64_t>(vec, dev, part.key));
                    } else if (is_double_string(part.value)) {
                        double val = std::stod(part.value);
                        std::vector<double> vec(n_rows, val);
                        enriched_tbl->add_column(Column::from_vector<double>(vec, dev, part.key));
                    } else {
                        std::vector<std::string> vec(n_rows, part.value);
                        enriched_tbl->add_column(Column::from_strings(vec, dev, part.key));
                    }
                }
            }
        }

        // Apply projection if specified
        if (!projection_.empty()) {
            auto projected_tbl = std::make_shared<Table>();
            for (const auto& col_name : projection_) {
                if (enriched_tbl->has_column(col_name)) {
                    projected_tbl->add_column(enriched_tbl->get_column(col_name));
                }
            }
            prepared.push_back(projected_tbl);
        } else {
            prepared.push_back(enriched_tbl);
        }
    }

    if (prepared.empty()) {
        return std::make_shared<Table>();
    }

    return Table::concat(prepared);
}

} // namespace scan
} // namespace openkl

#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace openkl {
namespace scan {

struct HivePartition {
    std::string key;
    std::string value;
};

struct PartitionedFile {
    std::string path;
    std::vector<HivePartition> partitions;
    int64_t file_size = 0;
    int64_t num_rows = 0;

    std::string get_partition_val(const std::string& key) const {
        for (const auto& p : partitions) {
            if (p.key == key) return p.value;
        }
        return "";
    }

    bool has_partition(const std::string& key) const {
        for (const auto& p : partitions) {
            if (p.key == key) return true;
        }
        return false;
    }
};

struct RowGroupStats {
    int64_t index = 0;
    int64_t num_rows = 0;
    std::unordered_map<std::string, double> min_double;
    std::unordered_map<std::string, double> max_double;
    std::unordered_map<std::string, std::string> min_str;
    std::unordered_map<std::string, std::string> max_str;

    bool can_match(const std::string& col, const std::string& op, double val) const {
        auto it_min = min_double.find(col);
        auto it_max = max_double.find(col);
        if (it_min == min_double.end() || it_max == max_double.end()) return true;

        double mi = it_min->second;
        double ma = it_max->second;

        if (op == "==" || op == "=") {
            return (val >= mi && val <= ma);
        } else if (op == ">") {
            return (ma > val);
        } else if (op == ">=") {
            return (ma >= val);
        } else if (op == "<") {
            return (mi < val);
        } else if (op == "<=") {
            return (mi <= val);
        } else if (op == "!=") {
            return !(mi == ma && mi == val);
        }
        return true;
    }

    bool can_match_str(const std::string& col, const std::string& op, const std::string& val) const {
        auto it_min = min_str.find(col);
        auto it_max = max_str.find(col);
        if (it_min == min_str.end() || it_max == max_str.end()) return true;

        const std::string& mi = it_min->second;
        const std::string& ma = it_max->second;

        if (op == "==" || op == "=") {
            return (val >= mi && val <= ma);
        } else if (op == ">") {
            return (ma > val);
        } else if (op == ">=") {
            return (ma >= val);
        } else if (op == "<") {
            return (mi < val);
        } else if (op == "<=") {
            return (mi <= val);
        } else if (op == "!=") {
            return !(mi == ma && mi == val);
        }
        return true;
    }
};

// Parse Hive partition key-value pairs from file directory path
// Example: "data/year=2024/region=EU/chunk_0.parquet" -> [("year", "2024"), ("region", "EU")]
std::vector<HivePartition> parse_hive_partitions(const std::string& path);

// Filter files based on partition predicates
std::vector<PartitionedFile> prune_hive_files(
    const std::vector<PartitionedFile>& files,
    const std::string& key,
    const std::string& op,
    const std::string& value);

// Filter row groups using column statistics
std::vector<RowGroupStats> prune_row_groups(
    const std::vector<RowGroupStats>& row_groups,
    const std::string& col,
    const std::string& op,
    double val);

// Multi-file scan session coordinating partition discovery, pruning and table assembly
class MultiFileScanSession {
public:
    MultiFileScanSession() = default;

    void add_file(const std::string& path, int64_t file_size = 0, int64_t num_rows = 0);
    void set_projection(const std::vector<std::string>& columns);
    void add_partition_filter(const std::string& key, const std::string& op, const std::string& value);

    const std::vector<PartitionedFile>& all_files() const { return files_; }
    std::vector<PartitionedFile> get_active_files() const;
    const std::vector<std::string>& projection() const { return projection_; }

    // Merge multiple per-file tables and attach partition columns
    std::shared_ptr<Table> assemble_tables(
        const std::vector<std::shared_ptr<Table>>& tables,
        const std::vector<PartitionedFile>& source_files);

private:
    std::vector<PartitionedFile> files_;
    std::vector<std::string> projection_;
    struct PartitionFilter {
        std::string key;
        std::string op;
        std::string val;
    };
    std::vector<PartitionFilter> partition_filters_;
};

} // namespace scan
} // namespace openkl

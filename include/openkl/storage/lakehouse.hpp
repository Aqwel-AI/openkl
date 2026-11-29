#pragma once

#include <string>
#include <vector>
#include <memory>
#include "openkl/core/table.hpp"

namespace openkl {
namespace lakehouse {

struct DeltaFileCommit {
    std::string path;
    int64_t size_bytes = 0;
    int64_t modification_time = 0;
    bool is_add = true;
};

struct DeltaTableMetadata {
    std::string id;
    std::string name;
    std::string format_provider = "parquet";
    std::vector<std::string> partition_columns;
    std::vector<std::string> active_data_files;
    int64_t version = 0;
};

/**
 * Scan Delta Lake metadata directory (_delta_log) and resolve active Parquet files.
 */
DeltaTableMetadata inspect_delta_metadata(const std::string& table_dir);

/**
 * Scan Apache Iceberg metadata directory (metadata/) and resolve active Parquet files.
 */
std::vector<std::string> inspect_iceberg_manifest_files(const std::string& metadata_dir);

/**
 * High-performance direct reader for local Delta Lake tables.
 */
std::shared_ptr<Table> read_delta(const std::string& table_dir,
                                  const std::vector<std::string>& columns = {});

} // namespace lakehouse
} // namespace openkl

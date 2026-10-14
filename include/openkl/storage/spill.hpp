#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/analytics/relational.hpp"
#include <string>
#include <vector>
#include <memory>
#include <functional>

namespace openkl {
namespace spill {

// ==============================================================================
// 1. Zero-Copy Binary Table Serialization & Disk Storage (.okls)
// ==============================================================================
/**
 * Fast binary serialization of Table to disk.
 * Dumps 64-byte aligned columnar buffers directly to disk at NVMe speeds.
 */
void write_table(const Table& table, const std::string& filepath);

/**
 * Fast binary deserialization of Table from disk.
 */
std::shared_ptr<Table> read_table(const std::string& filepath, DeviceType device = DeviceType::CPU);

// ==============================================================================
// 2. Disk-Backed External Merge Sort
// ==============================================================================
struct ExternalSortOptions {
    size_t max_chunk_rows = 100000;    // Rows per sorted run
    std::string temp_dir = "";        // Directory for spill files (empty = system temp)
    bool cleanup_temp = true;         // Automatically delete temp files when complete
};

/**
 * Perform out-of-core External Merge Sort on Table.
 * Splits Table into sorted runs on disk, then executes K-way merge with minimal RAM footprint.
 */
std::shared_ptr<Table> external_sort(const Table& table,
                                    const std::vector<std::string>& by_columns,
                                    const std::vector<bool>& ascending,
                                    const ExternalSortOptions& options = {});

// ==============================================================================
// 3. Disk-Backed Partitioned Hash Join (Grace Hash Join)
// ==============================================================================
struct ExternalJoinOptions {
    size_t num_partitions = 8;        // Number of disk-backed hash buckets
    std::string temp_dir = "";        // Directory for spill files
    bool cleanup_temp = true;
};

/**
 * Perform out-of-core Partitioned Hash Join on massive tables that exceed RAM.
 */
std::shared_ptr<Table> external_merge(const Table& left,
                                      const Table& right,
                                      const std::string& left_on,
                                      const std::string& right_on,
                                      JoinType type = JoinType::Inner,
                                      const std::string& suffix_left = "_x",
                                      const std::string& suffix_right = "_y",
                                      const ExternalJoinOptions& options = {});

// ==============================================================================
// 4. Chunked Batch Stream Processing
// ==============================================================================
/**
 * Stream-based chunk processor callback: receives batch of Table, returns false to cancel.
 */
using BatchCallback = std::function<bool(std::shared_ptr<Table> batch)>;

/**
 * Process a large table in memory-budgeted chunk batches.
 */
void stream_table_batches(const Table& table, size_t batch_size, BatchCallback callback);

} // namespace spill
} // namespace openkl

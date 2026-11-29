#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace multi_device {

struct DeviceInfo {
    int device_id = 0;
    std::string name;
    DeviceType type = DeviceType::CPU;
    size_t total_memory_bytes = 0;
    bool is_default = false;
};

/**
 * Returns a list of all detected hardware compute devices (Metal, CUDA, CPU).
 */
std::vector<DeviceInfo> enumerate_devices();

/**
 * Get count of available GPU accelerators.
 */
int get_accelerator_count();

/**
 * Parallel multi-device data-parallel reduction (sum).
 * Slices the column into K contiguous chunks and executes reductions concurrently
 * across available accelerator streams / devices, gathering results.
 */
double multi_device_sum(const Column& input, int num_devices = 0);

/**
 * Parallel multi-device element-wise addition across devices.
 */
Column multi_device_add(const Column& a, const Column& b, int num_devices = 0);

/**
 * Partition a table across N devices into K sub-tables.
 */
std::vector<std::shared_ptr<Table>> scatter_table(const Table& table, int num_devices);

/**
 * Gather sub-tables from N devices back into a single table.
 */
std::shared_ptr<Table> gather_tables(const std::vector<std::shared_ptr<Table>>& tables);

} // namespace multi_device
} // namespace openkl

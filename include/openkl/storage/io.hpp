#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace io {

struct CSVReadOptions {
    char delimiter = ',';
    bool has_header = true;
    std::vector<std::string> columns = {}; // empty = read all columns
    DeviceType device = DeviceType::CPU;
};

// Memory-mapped high-throughput CSV reader directly into 64-byte aligned columnar buffers
std::shared_ptr<Table> read_csv(const std::string& filepath, const CSVReadOptions& options = {});

// Fast streaming CSV writer directly from columnar buffers
void write_csv(const Table& table, const std::string& filepath, char delimiter = ',');

} // namespace io
} // namespace openkl

#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace interop {

enum class SerializationFormat {
    ArrowIPCStream,
    ArrowIPCFile,
    Feather,
    Parquet
};

struct BufferDescriptor {
    std::string column_name;
    DataType type;
    size_t num_elements;
    size_t element_size_bytes;
    const void* data_ptr;
    size_t total_bytes;
};

/**
 * Export raw buffer descriptors across all columns for zero-copy consumer handoff.
 */
std::vector<BufferDescriptor> export_table_buffers(const Table& table);

/**
 * Fast binary IPC batch serializer / deserializer for high-throughput stream transmission.
 */
std::vector<uint8_t> serialize_table_ipc(const Table& table);
std::shared_ptr<Table> deserialize_table_ipc(const uint8_t* data, size_t size, DeviceType device = DeviceType::CPU);

/**
 * File-based IPC serialization.
 */
void write_table_ipc_file(const Table& table, const std::string& filepath);
std::shared_ptr<Table> read_table_ipc_file(const std::string& filepath, DeviceType device = DeviceType::CPU);

} // namespace interop
} // namespace openkl

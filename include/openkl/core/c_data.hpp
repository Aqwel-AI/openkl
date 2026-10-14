#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace openkl {
namespace c_data {

// Standard Apache Arrow C Data Interface specification definitions
#ifndef ARROW_C_DATA_INTERFACE
#define ARROW_C_DATA_INTERFACE

#define ARROW_FLAG_DICTIONARY_ORDERED 1
#define ARROW_FLAG_NULLABLE 2
#define ARROW_FLAG_MAP_KEYS_SORTED 4

struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    struct ArrowSchema** children;
    struct ArrowSchema* dictionary;
    void (*release)(struct ArrowSchema*);
    void* private_data;
};

struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    struct ArrowArray** children;
    struct ArrowArray* dictionary;
    void (*release)(struct ArrowArray*);
    void* private_data;
};

#endif // ARROW_C_DATA_INTERFACE

#ifndef ARROW_C_STREAM_INTERFACE
#define ARROW_C_STREAM_INTERFACE

struct ArrowArrayStream {
    int (*get_schema)(struct ArrowArrayStream*, struct ArrowSchema* out);
    int (*get_next)(struct ArrowArrayStream*, struct ArrowArray* out);
    const char* (*get_last_error)(struct ArrowArrayStream*);
    void (*release)(struct ArrowArrayStream*);
    void* private_data;
};

#endif // ARROW_C_STREAM_INTERFACE

/**
 * Export OpenKL Column to Arrow C Data structs.
 */
void export_column_to_c(const Column& col, ArrowSchema* out_schema, ArrowArray* out_array);

/**
 * Import OpenKL Column from Arrow C Data structs.
 */
std::shared_ptr<Column> import_column_from_c(ArrowSchema* schema, ArrowArray* array, DeviceType device = DeviceType::CPU);

/**
 * Export OpenKL Table to Arrow C Data structs (struct array / record batch).
 */
void export_table_to_c_array(const Table& table, ArrowSchema* out_schema, ArrowArray* out_array);

/**
 * Import OpenKL Table from Arrow C Data structs (struct array / record batch).
 */
std::shared_ptr<Table> import_table_from_c_array(ArrowSchema* schema, ArrowArray* array, DeviceType device = DeviceType::CPU);

/**
 * Export OpenKL Table to Arrow C Stream struct.
 */
void export_table_to_c_stream(const Table& table, ArrowArrayStream* out_stream);

/**
 * Import OpenKL Table from Arrow C Stream struct.
 */
std::shared_ptr<Table> import_table_from_c_stream(ArrowArrayStream* stream, DeviceType device = DeviceType::CPU);

} // namespace c_data
} // namespace openkl

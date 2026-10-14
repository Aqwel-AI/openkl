#include "openkl/core/c_data.hpp"
#include "openkl/core/nulls.hpp"
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <iostream>

namespace openkl {
namespace c_data {

namespace {

const char* format_for_type(DataType type) {
    switch (type) {
        case DataType::Float32: return "f";
        case DataType::Float64: return "g";
        case DataType::Int32:   return "i";
        case DataType::Int64:   return "l";
        case DataType::Timestamp: return "tsn:";
        case DataType::UInt8:   return "C";
        case DataType::Bool:    return "b";
        case DataType::String:  return "u";
        case DataType::Categorical: return "u";
        case DataType::Decimal128: return "d:38,2";
        default:                return "g";
    }
}

DataType type_for_format(const char* fmt) {
    if (!fmt) return DataType::Float64;
    if (std::strcmp(fmt, "f") == 0) return DataType::Float32;
    if (std::strcmp(fmt, "g") == 0) return DataType::Float64;
    if (std::strcmp(fmt, "c") == 0 || std::strcmp(fmt, "i") == 0 || std::strcmp(fmt, "s") == 0) return DataType::Int32;
    if (std::strcmp(fmt, "l") == 0 || std::strcmp(fmt, "L") == 0) return DataType::Int64;
    if (std::strcmp(fmt, "C") == 0) return DataType::UInt8;
    if (std::strcmp(fmt, "b") == 0) return DataType::Bool;
    if (std::strcmp(fmt, "u") == 0 || std::strcmp(fmt, "U") == 0 || std::strcmp(fmt, "z") == 0 ||
        std::strcmp(fmt, "vu") == 0 || std::strcmp(fmt, "vz") == 0) return DataType::String;
    if (std::strncmp(fmt, "ts", 2) == 0) return DataType::Timestamp;
    if (std::strncmp(fmt, "d:", 2) == 0) return DataType::Decimal128;
    return DataType::Float64;
}

char* duplicate_string(const std::string& str) {
    char* copy = static_cast<char*>(std::malloc(str.size() + 1));
    if (copy) {
        std::memcpy(copy, str.c_str(), str.size() + 1);
    }
    return copy;
}

void release_schema(ArrowSchema* schema) {
    if (!schema || !schema->release) return;
    if (schema->private_data) {
        std::free(const_cast<char*>(schema->format));
        schema->format = nullptr;
        schema->private_data = nullptr;
    }
    if (schema->name) {
        std::free(const_cast<char*>(schema->name));
        schema->name = nullptr;
    }
    if (schema->children) {
        for (int64_t i = 0; i < schema->n_children; ++i) {
            if (schema->children[i]) {
                if (schema->children[i]->release) {
                    schema->children[i]->release(schema->children[i]);
                }
                delete schema->children[i];
            }
        }
        delete[] schema->children;
        schema->children = nullptr;
    }
    if (schema->dictionary) {
        if (schema->dictionary->release) {
            schema->dictionary->release(schema->dictionary);
        }
        delete schema->dictionary;
        schema->dictionary = nullptr;
    }
    schema->release = nullptr;
}

struct ArrayPrivateData {
    std::shared_ptr<Column> col_ref;
    const void* buffer_ptrs[4];
    std::vector<uint8_t> extra_buffer;
    std::string format_str;
};

void release_array(ArrowArray* array) {
    if (!array || !array->release) return;
    if (array->children) {
        for (int64_t i = 0; i < array->n_children; ++i) {
            if (array->children[i]) {
                if (array->children[i]->release) {
                    array->children[i]->release(array->children[i]);
                }
                delete array->children[i];
            }
        }
        delete[] array->children;
        array->children = nullptr;
    }
    if (array->dictionary) {
        if (array->dictionary->release) {
            array->dictionary->release(array->dictionary);
        }
        delete array->dictionary;
        array->dictionary = nullptr;
    }
    if (array->private_data) {
        delete static_cast<ArrayPrivateData*>(array->private_data);
        array->private_data = nullptr;
    }
    array->release = nullptr;
}

std::shared_ptr<Column> import_column_data(const ArrowSchema* schema, const ArrowArray* array, DeviceType device) {
    if (!schema || !array) return nullptr;

    DataType dt = type_for_format(schema->format);
    size_t length = static_cast<size_t>(array->length);
    std::string name = schema->name ? std::string(schema->name) : "";

    std::shared_ptr<Column> result_col;

    // Check for Dictionary-encoded / Categorical column
    if (schema->dictionary && array->dictionary) {
        auto dict_col = import_column_data(schema->dictionary, array->dictionary, device);
        std::vector<std::string> str_list;
        str_list.reserve(length);
        DataType idx_dt = type_for_format(schema->format);

        for (size_t i = 0; i < length; ++i) {
            int64_t code = 0;
            if (idx_dt == DataType::Int32) {
                code = static_cast<const int32_t*>(array->buffers[1])[i];
            } else if (idx_dt == DataType::Int64) {
                code = static_cast<const int64_t*>(array->buffers[1])[i];
            } else if (idx_dt == DataType::UInt8) {
                code = static_cast<const uint8_t*>(array->buffers[1])[i];
            }
            if (code >= 0 && dict_col && static_cast<size_t>(code) < dict_col->size()) {
                str_list.emplace_back(dict_col->get_string(static_cast<size_t>(code)));
            } else {
                str_list.emplace_back("");
            }
        }
        result_col = Column::from_strings(str_list, device, name);
    } else if ((std::strcmp(schema->format, "vu") == 0 || std::strcmp(schema->format, "vz") == 0) && array->n_buffers >= 2) {
        // Arrow StringView (16-byte descriptors)
        const uint8_t* desc_bytes = static_cast<const uint8_t*>(array->buffers[1]);
        std::vector<std::string> str_list;
        str_list.reserve(length);
        if (desc_bytes) {
            for (size_t i = 0; i < length; ++i) {
                const uint8_t* desc = desc_bytes + i * 16;
                int32_t len = *reinterpret_cast<const int32_t*>(desc);
                if (len <= 0) {
                    str_list.emplace_back("");
                } else if (len <= 12) {
                    str_list.emplace_back(reinterpret_cast<const char*>(desc + 4), static_cast<size_t>(len));
                } else {
                    int32_t buffer_idx = *reinterpret_cast<const int32_t*>(desc + 8);
                    int32_t offset = *reinterpret_cast<const int32_t*>(desc + 12);
                    if (array->n_buffers > static_cast<int64_t>(2 + buffer_idx) && array->buffers[2 + buffer_idx]) {
                        const char* data_buf = static_cast<const char*>(array->buffers[2 + buffer_idx]);
                        str_list.emplace_back(data_buf + offset, static_cast<size_t>(len));
                    } else {
                        str_list.emplace_back("");
                    }
                }
            }
        }
        result_col = Column::from_strings(str_list, device, name);
    } else if (dt == DataType::String && array->n_buffers >= 3) {
        std::vector<std::string> str_list;
        str_list.reserve(length);
        const char* bytes = static_cast<const char*>(array->buffers[2]);

        if (std::strcmp(schema->format, "U") == 0) {
            // 64-bit offsets (large_utf8)
            const int64_t* offsets = static_cast<const int64_t*>(array->buffers[1]);
            if (offsets && bytes) {
                for (size_t i = 0; i < length; ++i) {
                    int64_t start = offsets[i];
                    int64_t end = offsets[i + 1];
                    str_list.emplace_back(bytes + start, end - start);
                }
            }
        } else {
            // 32-bit offsets (utf8)
            const int32_t* offsets = static_cast<const int32_t*>(array->buffers[1]);
            if (offsets && bytes) {
                for (size_t i = 0; i < length; ++i) {
                    int32_t start = offsets[i];
                    int32_t end = offsets[i + 1];
                    str_list.emplace_back(bytes + start, end - start);
                }
            }
        }
        result_col = Column::from_strings(str_list, device, name);
    } else if (dt == DataType::Bool && array->n_buffers >= 2 && array->buffers[1]) {
        // Unpack bit-packed boolean buffer into uint8_t bytes
        result_col = Column::create(DataType::Bool, length, device, name);
        uint8_t* dst = result_col->data<uint8_t>();
        const uint8_t* src_bits = static_cast<const uint8_t*>(array->buffers[1]);
        if (dst && src_bits) {
            for (size_t i = 0; i < length; ++i) {
                dst[i] = (src_bits[i / 8] >> (i % 8)) & 1;
            }
        }
    } else if (dt == DataType::Timestamp && array->n_buffers >= 2 && array->buffers[1]) {
        // Timestamp handling (Arrow units: s, ms, us, ns)
        result_col = Column::create(DataType::Timestamp, length, device, name);
        int64_t* dst = result_col->data<int64_t>();
        const int64_t* src = static_cast<const int64_t*>(array->buffers[1]);
        if (dst && src) {
            int64_t multiplier = 1;
            if (std::strncmp(schema->format, "tss", 3) == 0) {
                multiplier = 1000000000LL;
            } else if (std::strncmp(schema->format, "tsm", 3) == 0) {
                multiplier = 1000000LL;
            } else if (std::strncmp(schema->format, "tsu", 3) == 0) {
                multiplier = 1000LL;
            }
            for (size_t i = 0; i < length; ++i) {
                dst[i] = src[i] * multiplier;
            }
        }
    } else if (dt == DataType::Decimal128 && array->n_buffers >= 2 && array->buffers[1]) {
        int32_t prec = 38, scale = 2;
        if (schema->format && std::strncmp(schema->format, "d:", 2) == 0) {
            std::sscanf(schema->format, "d:%d,%d", &prec, &scale);
        }
        result_col = Column::create(DataType::Decimal128, length, device, name);
        result_col->set_decimal_metadata(prec, scale);
        size_t byte_size = length * sizeof(__int128_t);
        if (result_col->buffer()) {
            std::memcpy(result_col->buffer()->data(), array->buffers[1], byte_size);
        }
    } else if (array->n_buffers >= 2 && array->buffers[1]) {
        result_col = Column::create(dt, length, device, name);
        size_t byte_size = length * data_type_size(dt);
        if (result_col->buffer()) {
            std::memcpy(result_col->buffer()->data(), array->buffers[1], byte_size);
        }
    } else {
        result_col = Column::create(dt, length, device, name);
    }

    // Import null bitmap if present in buffer 0
    if (result_col && array->n_buffers >= 1 && array->buffers[0]) {
        size_t bitmap_bytes = (length + 7) / 8;
        auto null_bm = Buffer::from_data(array->buffers[0], bitmap_bytes, device);
        result_col->set_null_bitmap(std::move(null_bm));
    }

    return result_col;
}

} // anonymous namespace

void export_column_to_c(const Column& col, ArrowSchema* out_schema, ArrowArray* out_array) {
    if (!out_schema || !out_array) return;

    // 1. Fill ArrowSchema
    if (col.type() == DataType::Decimal128) {
        std::string fmt = "d:" + std::to_string(col.decimal_precision()) + "," + std::to_string(col.decimal_scale());
        out_schema->format = duplicate_string(fmt);
        out_schema->private_data = const_cast<char*>(out_schema->format);
    } else {
        out_schema->format = format_for_type(col.type());
        out_schema->private_data = nullptr;
    }
    out_schema->name = duplicate_string(col.name());
    out_schema->metadata = nullptr;
    out_schema->flags = ARROW_FLAG_NULLABLE;
    out_schema->n_children = 0;
    out_schema->children = nullptr;
    out_schema->dictionary = nullptr;
    out_schema->release = &release_schema;

    // 2. Fill ArrowArray
    auto priv = new ArrayPrivateData();
    priv->col_ref = std::make_shared<Column>(col);

    out_array->length = static_cast<int64_t>(col.size());
    out_array->null_count = col.has_nulls() ? static_cast<int64_t>(nulls::null_count(col)) : 0;
    out_array->offset = 0;
    out_array->n_children = 0;
    out_array->children = nullptr;
    out_array->dictionary = nullptr;
    out_array->release = &release_array;
    out_array->private_data = priv;

    if (col.type() == DataType::String) {
        out_array->n_buffers = 3;
        priv->buffer_ptrs[0] = col.null_bitmap() ? col.null_bitmap()->data() : nullptr;
        priv->buffer_ptrs[1] = col.offsets_buffer() ? col.offsets_buffer()->data() : nullptr;
        priv->buffer_ptrs[2] = col.buffer() ? col.buffer()->data() : nullptr;
    } else if (col.type() == DataType::Bool) {
        out_array->n_buffers = 2;
        priv->buffer_ptrs[0] = col.null_bitmap() ? col.null_bitmap()->data() : nullptr;
        size_t nbytes = (col.size() + 7) / 8;
        priv->extra_buffer.assign(nbytes, 0);
        const uint8_t* raw = col.data<uint8_t>();
        if (raw) {
            for (size_t i = 0; i < col.size(); ++i) {
                if (raw[i]) {
                    priv->extra_buffer[i / 8] |= static_cast<uint8_t>(1 << (i % 8));
                }
            }
        }
        priv->buffer_ptrs[1] = priv->extra_buffer.data();
    } else {
        out_array->n_buffers = 2;
        priv->buffer_ptrs[0] = col.null_bitmap() ? col.null_bitmap()->data() : nullptr;
        priv->buffer_ptrs[1] = col.buffer() ? col.buffer()->data() : nullptr;
    }
    out_array->buffers = priv->buffer_ptrs;
}

std::shared_ptr<Column> import_column_from_c(ArrowSchema* schema, ArrowArray* array, DeviceType device) {
    if (!schema || !array) return nullptr;

    auto result_col = import_column_data(schema, array, device);

    if (schema->release) {
        schema->release(schema);
    }
    if (array->release) {
        array->release(array);
    }

    return result_col;
}

void export_table_to_c_array(const Table& tbl, ArrowSchema* out_schema, ArrowArray* out_array) {
    if (!out_schema || !out_array) return;

    size_t num_cols = tbl.num_columns();

    // 1. Schema: struct
    out_schema->format = "+s";
    out_schema->name = duplicate_string("");
    out_schema->metadata = nullptr;
    out_schema->flags = 0;
    out_schema->n_children = static_cast<int64_t>(num_cols);
    out_schema->children = new ArrowSchema*[num_cols];
    out_schema->dictionary = nullptr;
    out_schema->release = &release_schema;
    out_schema->private_data = nullptr;

    for (size_t c = 0; c < num_cols; ++c) {
        auto col = tbl.get_column(c);
        out_schema->children[c] = new ArrowSchema();
        if (col->type() == DataType::Decimal128) {
            std::string fmt = "d:" + std::to_string(col->decimal_precision()) + "," + std::to_string(col->decimal_scale());
            out_schema->children[c]->format = duplicate_string(fmt);
            out_schema->children[c]->private_data = const_cast<char*>(out_schema->children[c]->format);
        } else {
            out_schema->children[c]->format = format_for_type(col->type());
            out_schema->children[c]->private_data = nullptr;
        }
        out_schema->children[c]->name = duplicate_string(col->name());
        out_schema->children[c]->metadata = nullptr;
        out_schema->children[c]->flags = ARROW_FLAG_NULLABLE;
        out_schema->children[c]->n_children = 0;
        out_schema->children[c]->children = nullptr;
        out_schema->children[c]->dictionary = nullptr;
        out_schema->children[c]->release = &release_schema;
    }

    // 2. Array: struct array (record batch)
    auto priv = new ArrayPrivateData();
    priv->buffer_ptrs[0] = nullptr;

    out_array->length = static_cast<int64_t>(tbl.num_rows());
    out_array->null_count = 0;
    out_array->offset = 0;
    out_array->n_buffers = 1;
    out_array->buffers = priv->buffer_ptrs;
    out_array->n_children = static_cast<int64_t>(num_cols);
    out_array->children = new ArrowArray*[num_cols];
    out_array->dictionary = nullptr;
    out_array->release = &release_array;
    out_array->private_data = priv;

    for (size_t c = 0; c < num_cols; ++c) {
        auto col = tbl.get_column(c);
        out_array->children[c] = new ArrowArray();
        ArrowSchema dummy;
        export_column_to_c(*col, &dummy, out_array->children[c]);
        if (dummy.release) dummy.release(&dummy);
    }
}

std::shared_ptr<Table> import_table_from_c_array(ArrowSchema* schema, ArrowArray* array, DeviceType device) {
    if (!schema || !array) return nullptr;

    size_t num_cols = static_cast<size_t>(schema->n_children);
    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(num_cols);

    for (size_t c = 0; c < num_cols; ++c) {
        auto col = import_column_data(schema->children[c], array->children[c], device);
        columns.push_back(col);
    }

    if (schema->release) {
        schema->release(schema);
    }
    if (array->release) {
        array->release(array);
    }

    return std::make_shared<Table>(columns);
}

struct StreamPrivateData {
    std::shared_ptr<Table> table;
    bool batch_emitted = false;
};

static int stream_get_schema(ArrowArrayStream* stream, ArrowSchema* out) {
    if (!stream || !out || !stream->private_data) return -1;
    auto priv = static_cast<StreamPrivateData*>(stream->private_data);
    const auto& tbl = *priv->table;

    out->format = "+s"; // Struct
    out->name = duplicate_string("table");
    out->metadata = nullptr;
    out->flags = 0;
    out->n_children = static_cast<int64_t>(tbl.num_columns());
    out->children = new ArrowSchema*[tbl.num_columns()];
    out->dictionary = nullptr;
    out->release = &release_schema;
    out->private_data = nullptr;

    for (size_t c = 0; c < tbl.num_columns(); ++c) {
        auto col = tbl.get_column(c);
        out->children[c] = new ArrowSchema();
        if (col->type() == DataType::Decimal128) {
            std::string fmt = "d:" + std::to_string(col->decimal_precision()) + "," + std::to_string(col->decimal_scale());
            out->children[c]->format = duplicate_string(fmt);
            out->children[c]->private_data = const_cast<char*>(out->children[c]->format);
        } else {
            out->children[c]->format = format_for_type(col->type());
            out->children[c]->private_data = nullptr;
        }
        out->children[c]->name = duplicate_string(col->name());
        out->children[c]->metadata = nullptr;
        out->children[c]->flags = ARROW_FLAG_NULLABLE;
        out->children[c]->n_children = 0;
        out->children[c]->children = nullptr;
        out->children[c]->dictionary = nullptr;
        out->children[c]->release = &release_schema;
    }

    return 0;
}

static int stream_get_next(ArrowArrayStream* stream, ArrowArray* out) {
    if (!stream || !out || !stream->private_data) return -1;
    auto priv = static_cast<StreamPrivateData*>(stream->private_data);

    if (priv->batch_emitted) {
        // End of stream
        out->release = nullptr;
        out->length = 0;
        return 0;
    }

    const auto& tbl = *priv->table;
    auto batch_priv = new ArrayPrivateData();
    batch_priv->buffer_ptrs[0] = nullptr;

    out->length = static_cast<int64_t>(tbl.num_rows());
    out->null_count = 0;
    out->offset = 0;
    out->n_buffers = 1;
    out->buffers = batch_priv->buffer_ptrs;
    out->n_children = static_cast<int64_t>(tbl.num_columns());
    out->children = new ArrowArray*[tbl.num_columns()];
    out->dictionary = nullptr;
    out->release = &release_array;
    out->private_data = batch_priv;

    for (size_t c = 0; c < tbl.num_columns(); ++c) {
        auto col = tbl.get_column(c);
        out->children[c] = new ArrowArray();
        ArrowSchema dummy_schema;
        export_column_to_c(*col, &dummy_schema, out->children[c]);
        if (dummy_schema.release) dummy_schema.release(&dummy_schema);
    }

    priv->batch_emitted = true;
    return 0;
}

static const char* stream_get_last_error(ArrowArrayStream*) {
    return "";
}

static void stream_release(ArrowArrayStream* stream) {
    if (!stream || !stream->release) return;
    if (stream->private_data) {
        delete static_cast<StreamPrivateData*>(stream->private_data);
        stream->private_data = nullptr;
    }
    stream->release = nullptr;
}

void export_table_to_c_stream(const Table& table, ArrowArrayStream* out_stream) {
    if (!out_stream) return;
    auto priv = new StreamPrivateData();
    priv->table = std::make_shared<Table>(table);
    priv->batch_emitted = false;

    out_stream->get_schema = &stream_get_schema;
    out_stream->get_next = &stream_get_next;
    out_stream->get_last_error = &stream_get_last_error;
    out_stream->release = &stream_release;
    out_stream->private_data = priv;
}

std::shared_ptr<Table> import_table_from_c_stream(ArrowArrayStream* stream, DeviceType device) {
    if (!stream || !stream->get_schema || !stream->get_next) return nullptr;

    ArrowSchema schema;
    std::memset(&schema, 0, sizeof(ArrowSchema));
    if (stream->get_schema(stream, &schema) != 0) {
        throw std::runtime_error("Failed to get schema from ArrowArrayStream");
    }

    size_t num_cols = static_cast<size_t>(schema.n_children);
    std::vector<std::vector<std::shared_ptr<Column>>> all_batches;

    while (true) {
        ArrowArray array;
        std::memset(&array, 0, sizeof(ArrowArray));
        if (stream->get_next(stream, &array) != 0 || array.release == nullptr) {
            break;
        }
        if (array.length == 0) {
            if (array.release) array.release(&array);
            break;
        }
        std::vector<std::shared_ptr<Column>> batch_cols;
        batch_cols.reserve(num_cols);
        for (size_t c = 0; c < num_cols; ++c) {
            auto col = import_column_data(schema.children[c], array.children[c], device);
            batch_cols.push_back(col);
        }
        all_batches.push_back(std::move(batch_cols));
        if (array.release) array.release(&array);
    }

    if (schema.release) schema.release(&schema);
    if (stream->release) stream->release(stream);

    if (all_batches.empty()) {
        std::vector<std::shared_ptr<Column>> empty_cols;
        for (size_t c = 0; c < num_cols; ++c) {
            std::string name = schema.children[c]->name ? schema.children[c]->name : "";
            DataType dt = type_for_format(schema.children[c]->format);
            empty_cols.push_back(Column::create(dt, 0, device, name));
        }
        return std::make_shared<Table>(empty_cols);
    }

    std::vector<std::shared_ptr<Table>> tables;
    tables.reserve(all_batches.size());
    for (auto& b_cols : all_batches) {
        tables.push_back(std::make_shared<Table>(std::move(b_cols)));
    }

    if (tables.size() == 1) {
        return tables[0];
    }
    return Table::concat(tables);
}

} // namespace c_data
} // namespace openkl

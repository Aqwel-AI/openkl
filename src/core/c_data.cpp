#include "openkl/core/c_data.hpp"
#include "openkl/core/nulls.hpp"
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include <iostream>
#include <limits>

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
    if (!fmt) throw std::invalid_argument("Arrow schema has no format");
    if (std::strcmp(fmt, "f") == 0) return DataType::Float32;
    if (std::strcmp(fmt, "g") == 0) return DataType::Float64;
    if (std::strcmp(fmt, "c") == 0 || std::strcmp(fmt, "i") == 0 || std::strcmp(fmt, "s") == 0) return DataType::Int32;
    if (std::strcmp(fmt, "l") == 0 || std::strcmp(fmt, "L") == 0 || std::strcmp(fmt, "S") == 0 || std::strcmp(fmt, "I") == 0) return DataType::Int64;
    if (std::strcmp(fmt, "C") == 0) return DataType::UInt8;
    if (std::strcmp(fmt, "b") == 0) return DataType::Bool;
    if (std::strcmp(fmt, "u") == 0 || std::strcmp(fmt, "U") == 0 || std::strcmp(fmt, "z") == 0 ||
        std::strcmp(fmt, "Z") == 0 || std::strcmp(fmt, "vu") == 0 || std::strcmp(fmt, "vz") == 0) return DataType::String;
    if (std::strncmp(fmt, "ts", 2) == 0) return DataType::Timestamp;
    if (std::strncmp(fmt, "d:", 2) == 0) return DataType::Decimal128;
    if (std::strcmp(fmt, "n") == 0) return DataType::Float64;
    throw std::invalid_argument(std::string("Unsupported Arrow format: ") + fmt);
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

// Imported buffers are copied into OpenKL storage. Release producer-owned
// structures on both success and exceptions, after the final schema access.
template <class T> struct ReleaseGuard {
    T* value;
    ~ReleaseGuard() { if (value && value->release) value->release(value); }
};

int64_t integer_at(const char* format, const void* data, size_t index) {
    switch (format[0]) {
        case 'c': return static_cast<const int8_t*>(data)[index];
        case 's': return static_cast<const int16_t*>(data)[index];
        case 'i': return static_cast<const int32_t*>(data)[index];
        case 'l': return static_cast<const int64_t*>(data)[index];
        case 'C': return static_cast<const uint8_t*>(data)[index];
        case 'S': return static_cast<const uint16_t*>(data)[index];
        case 'I': return static_cast<const uint32_t*>(data)[index];
        case 'L': {
            const auto value = static_cast<const uint64_t*>(data)[index];
            if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                throw std::overflow_error("Arrow uint64 value exceeds OpenKL int64 range");
            return static_cast<int64_t>(value);
        }
        default: throw std::invalid_argument("Unsupported Arrow dictionary index type");
    }
}

std::shared_ptr<Column> import_column_data(const ArrowSchema* schema, const ArrowArray* array, DeviceType device) {
    if (!schema || !array || !schema->format || array->length < 0 || array->offset < 0 ||
        array->n_buffers < 0 || (array->n_buffers && !array->buffers))
        throw std::invalid_argument("Invalid Arrow column layout");
    const char* format = schema->format;
    DataType dt = type_for_format(format);
    const size_t length = static_cast<size_t>(array->length);
    const size_t offset = static_cast<size_t>(array->offset);
    const std::string name = schema->name ? schema->name : "";
    auto buffer = [&](size_t index) -> const void* {
        return index < static_cast<size_t>(array->n_buffers) ? array->buffers[index] : nullptr;
    };
    const auto* validity = static_cast<const uint8_t*>(buffer(0));
    auto valid = [&](size_t index) {
        return format[0] != 'n' && (!validity || ((validity[(offset + index) / 8] >> ((offset + index) % 8)) & 1));
    };
    std::shared_ptr<Column> result_col;
    std::vector<bool> dictionary_nulls(length, false);
    if (schema->dictionary && !length) {
        result_col = Column::from_strings({}, device, name);
    } else if (schema->dictionary) {
        if (!array->dictionary) throw std::invalid_argument("Missing Arrow dictionary");
        auto dictionary = import_column_data(schema->dictionary, array->dictionary, device);
        if (dictionary->type() != DataType::String)
            throw std::invalid_argument("Only string Arrow dictionaries are supported");
        std::vector<std::string> values(length);
        for (size_t i = 0; i < length; ++i) {
            if (!valid(i)) continue;
            if (!buffer(1)) throw std::invalid_argument("Missing Arrow index buffer");
            const auto code = integer_at(format, buffer(1), offset + i);
            if (code < 0 || static_cast<size_t>(code) >= dictionary->size())
                throw std::invalid_argument("Arrow dictionary index is out of range");
            dictionary_nulls[i] = nulls::is_null(*dictionary, static_cast<size_t>(code));
            if (!dictionary_nulls[i]) values[i] = dictionary->get_string(static_cast<size_t>(code));
        }
        result_col = Column::from_strings(values, device, name);
    } else if (dt == DataType::String) {
        std::vector<std::string> values(length);
        for (size_t i = 0; i < length; ++i) {
            if (!valid(i)) continue;
            if (!buffer(1)) throw std::invalid_argument("Missing Arrow string offsets or views");
            if (std::strcmp(format, "vu") == 0 || std::strcmp(format, "vz") == 0) {
                const auto* descriptor = static_cast<const uint8_t*>(buffer(1)) + (offset + i) * 16;
                int32_t size;
                std::memcpy(&size, descriptor, sizeof(size));
                if (size < 0) throw std::invalid_argument("Negative Arrow string view length");
                if (size <= 12) {
                    values[i].assign(reinterpret_cast<const char*>(descriptor + 4), static_cast<size_t>(size));
                } else {
                    int32_t block, start;
                    std::memcpy(&block, descriptor + 8, sizeof(block));
                    std::memcpy(&start, descriptor + 12, sizeof(start));
                    if (block < 0 || start < 0 || !buffer(static_cast<size_t>(block) + 2))
                        throw std::invalid_argument("Invalid Arrow string view buffer");
                    values[i].assign(static_cast<const char*>(buffer(static_cast<size_t>(block) + 2)) + start,
                                     static_cast<size_t>(size));
                }
            } else {
                const bool large = std::strcmp(format, "U") == 0 || std::strcmp(format, "Z") == 0;
                const int64_t start = large ? static_cast<const int64_t*>(buffer(1))[offset + i]
                                            : static_cast<const int32_t*>(buffer(1))[offset + i];
                const int64_t end = large ? static_cast<const int64_t*>(buffer(1))[offset + i + 1]
                                          : static_cast<const int32_t*>(buffer(1))[offset + i + 1];
                if (start < 0 || end < start || (end > start && !buffer(2)))
                    throw std::invalid_argument("Invalid Arrow string buffers");
                if (end > start) values[i].assign(static_cast<const char*>(buffer(2)) + start, static_cast<size_t>(end - start));
            }
        }
        result_col = Column::from_strings(values, device, name);
    } else {
        result_col = Column::create(dt, length, device, name);
        if (dt == DataType::Decimal128) {
            int32_t precision = 38, scale = 2;
            std::sscanf(format, "d:%d,%d", &precision, &scale);
            result_col->set_decimal_metadata(precision, scale);
        }
        if (length && format[0] != 'n') {
            if (!buffer(1)) throw std::invalid_argument("Missing Arrow value buffer");
            if (dt == DataType::Bool) {
                auto* output = result_col->data<uint8_t>();
                const auto* bits = static_cast<const uint8_t*>(buffer(1));
                for (size_t i = 0; i < length; ++i)
                    output[i] = (bits[(offset + i) / 8] >> ((offset + i) % 8)) & 1;
            } else if (format[0] == 'c' || format[0] == 's') {
                auto* output = result_col->data<int32_t>();
                for (size_t i = 0; i < length; ++i)
                    output[i] = valid(i) ? static_cast<int32_t>(integer_at(format, buffer(1), offset + i)) : 0;
            } else if (format[0] == 'S' || format[0] == 'I' || format[0] == 'L') {
                auto* output = result_col->data<int64_t>();
                for (size_t i = 0; i < length; ++i)
                    output[i] = valid(i) ? integer_at(format, buffer(1), offset + i) : 0;
            } else if (dt == DataType::Timestamp) {
                auto* output = result_col->data<int64_t>();
                const auto* input = static_cast<const int64_t*>(buffer(1));
                const int64_t multiplier = format[2] == 's' ? 1000000000LL : format[2] == 'm' ? 1000000LL : format[2] == 'u' ? 1000LL : 1;
                for (size_t i = 0; i < length; ++i) {
                    if (!valid(i)) { output[i] = 0; continue; }
                    const __int128 scaled = static_cast<__int128>(input[offset + i]) * multiplier;
                    if (scaled > std::numeric_limits<int64_t>::max() || scaled < std::numeric_limits<int64_t>::min())
                        throw std::overflow_error("Arrow timestamp exceeds nanosecond range");
                    output[i] = static_cast<int64_t>(scaled);
                }
            } else {
                const size_t width = data_type_size(dt);
                std::memcpy(result_col->buffer()->data(), static_cast<const uint8_t*>(buffer(1)) + offset * width, length * width);
            }
        }
    }
    if (validity || schema->dictionary || format[0] == 'n') {
        std::vector<uint8_t> bits((length + 7) / 8, 0);
        for (size_t i = 0; i < length; ++i) if (valid(i) && !dictionary_nulls[i]) bits[i / 8] |= static_cast<uint8_t>(1u << (i % 8));
        result_col->set_null_bitmap(Buffer::from_data(bits.data(), bits.size(), device));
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

    ReleaseGuard<ArrowSchema> schema_guard{schema};
    ReleaseGuard<ArrowArray> array_guard{array};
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

    ReleaseGuard<ArrowSchema> schema_guard{schema};
    ReleaseGuard<ArrowArray> array_guard{array};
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
    if (!stream || !stream->release || !stream->get_schema || !stream->get_next)
        throw std::invalid_argument("Invalid or already consumed Arrow stream");
    ReleaseGuard<ArrowArrayStream> stream_guard{stream};
    ArrowSchema schema{};
    ReleaseGuard<ArrowSchema> schema_guard{&schema};
    if (stream->get_schema(stream, &schema) != 0)
        throw std::runtime_error("Failed to get schema from ArrowArrayStream");
    const size_t num_cols = static_cast<size_t>(schema.n_children);
    std::vector<std::shared_ptr<Table>> batches;
    while (true) {
        ArrowArray array{};
        ReleaseGuard<ArrowArray> array_guard{&array};
        if (stream->get_next(stream, &array) != 0) {
            const char* error = stream->get_last_error ? stream->get_last_error(stream) : nullptr;
            throw std::runtime_error(std::string("Arrow stream read failed: ") + (error ? error : "unknown producer error"));
        }
        if (!array.release) break;  // Only a released/null batch signals end-of-stream.
        if (!array.length) continue;
        if (array.n_children != schema.n_children)
            throw std::invalid_argument("Arrow stream batch does not match its schema");
        std::vector<std::shared_ptr<Column>> columns;
        columns.reserve(num_cols);
        for (size_t c = 0; c < num_cols; ++c)
            columns.push_back(import_column_data(schema.children[c], array.children[c], device));
        batches.push_back(std::make_shared<Table>(std::move(columns)));
    }
    if (batches.empty()) {
        std::vector<std::shared_ptr<Column>> columns;
        for (size_t c = 0; c < num_cols; ++c) {
            // Import an empty array while the producer schema is still alive.
            ArrowArray empty{};
            columns.push_back(import_column_data(schema.children[c], &empty, device));
        }
        return std::make_shared<Table>(std::move(columns));
    }
    return batches.size() == 1 ? batches[0] : Table::concat(batches);
}

} // namespace c_data
} // namespace openkl

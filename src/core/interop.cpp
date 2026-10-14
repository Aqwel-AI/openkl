#include "openkl/core/interop.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace interop {

std::vector<BufferDescriptor> export_table_buffers(const Table& table) {
    std::vector<BufferDescriptor> desc;
    desc.reserve(table.num_columns());

    for (size_t i = 0; i < table.num_columns(); ++i) {
        auto col = table.get_column(i);
        BufferDescriptor bd;
        bd.column_name = col->name();
        bd.type = col->type();
        bd.num_elements = col->size();
        bd.element_size_bytes = data_type_size(col->type());
        bd.data_ptr = col->buffer() ? col->buffer()->data() : nullptr;
        bd.total_bytes = bd.num_elements * bd.element_size_bytes;
        desc.push_back(bd);
    }
    return desc;
}

static constexpr uint32_t OKIP_MAGIC = 0x4F4B4950; // 'OKIP'
static constexpr uint32_t OKIP_VERSION = 1;

std::vector<uint8_t> serialize_table_ipc(const Table& table) {
    std::vector<uint8_t> buffer;

    auto append_val = [&](const auto& val) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
        buffer.insert(buffer.end(), p, p + sizeof(val));
    };

    auto append_bytes = [&](const void* ptr, size_t size) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
        buffer.insert(buffer.end(), p, p + size);
    };

    append_val(OKIP_MAGIC);
    append_val(OKIP_VERSION);

    uint32_t num_cols = static_cast<uint32_t>(table.num_columns());
    uint64_t num_rows = static_cast<uint64_t>(table.num_rows());
    append_val(num_cols);
    append_val(num_rows);

    for (size_t c = 0; c < num_cols; ++c) {
        auto col = table.get_column(c);
        std::string name = col->name();
        uint32_t name_len = static_cast<uint32_t>(name.size());
        append_val(name_len);
        append_bytes(name.data(), name_len);

        uint32_t type_val = static_cast<uint32_t>(col->type());
        append_val(type_val);

        if (col->type() == DataType::String || col->type() == DataType::Categorical) {
            uint32_t count = static_cast<uint32_t>(col->size());
            append_val(count);
            for (size_t r = 0; r < count; ++r) {
                std::string_view s = col->get_string(r);
                uint32_t slen = static_cast<uint32_t>(s.size());
                append_val(slen);
                if (slen > 0) {
                    append_bytes(s.data(), slen);
                }
            }
        } else {
            size_t bytes = col->size() * data_type_size(col->type());
            uint64_t bytes_u64 = static_cast<uint64_t>(bytes);
            append_val(bytes_u64);
            const void* ptr = col->buffer() ? col->buffer()->data() : nullptr;
            if (bytes > 0 && ptr != nullptr) {
                append_bytes(ptr, bytes);
            }
        }
    }

    return buffer;
}

std::shared_ptr<Table> deserialize_table_ipc(const uint8_t* data, size_t size, DeviceType device) {
    if (!data || size < 20) {
        throw std::invalid_argument("Invalid IPC payload: too small");
    }

    size_t offset = 0;
    auto read_bytes = [&](void* dst, size_t n) {
        if (offset + n > size) throw std::runtime_error("Unexpected end of IPC stream");
        std::memcpy(dst, data + offset, n);
        offset += n;
    };

    uint32_t magic = 0;
    uint32_t version = 0;
    read_bytes(&magic, sizeof(magic));
    read_bytes(&version, sizeof(version));

    if (magic != OKIP_MAGIC || version != OKIP_VERSION) {
        throw std::runtime_error("Invalid or unsupported OpenKL IPC magic/version");
    }

    uint32_t num_cols = 0;
    uint64_t num_rows = 0;
    read_bytes(&num_cols, sizeof(num_cols));
    read_bytes(&num_rows, sizeof(num_rows));

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(num_cols);

    for (size_t c = 0; c < num_cols; ++c) {
        uint32_t name_len = 0;
        read_bytes(&name_len, sizeof(name_len));
        std::string col_name(name_len, '\0');
        if (name_len > 0) {
            read_bytes(col_name.data(), name_len);
        }

        uint32_t type_val = 0;
        read_bytes(&type_val, sizeof(type_val));
        DataType dt = static_cast<DataType>(type_val);

        if (dt == DataType::String || dt == DataType::Categorical) {
            uint32_t count = 0;
            read_bytes(&count, sizeof(count));
            std::vector<std::string> str_list;
            str_list.reserve(count);
            for (size_t r = 0; r < count; ++r) {
                uint32_t slen = 0;
                read_bytes(&slen, sizeof(slen));
                std::string s(slen, '\0');
                if (slen > 0) {
                    read_bytes(s.data(), slen);
                }
                str_list.push_back(std::move(s));
            }
            auto col = Column::from_strings(str_list, device, col_name);
            columns.push_back(col);
        } else {
            uint64_t bytes_u64 = 0;
            read_bytes(&bytes_u64, sizeof(bytes_u64));
            auto col = Column::create(dt, static_cast<size_t>(num_rows), device, col_name);
            if (bytes_u64 > 0 && col->buffer() && col->buffer()->data() != nullptr) {
                read_bytes(col->buffer()->data(), static_cast<size_t>(bytes_u64));
            }
            columns.push_back(col);
        }
    }

    return std::make_shared<Table>(columns);
}

void write_table_ipc_file(const Table& table, const std::string& filepath) {
    auto bytes = serialize_table_ipc(table);
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open file for writing IPC stream: " + filepath);
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::shared_ptr<Table> read_table_ipc_file(const std::string& filepath, DeviceType device) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open file for reading IPC stream: " + filepath);
    }
    std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);

    std::vector<uint8_t> buffer(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char*>(buffer.data()), size)) {
        throw std::runtime_error("Failed to read IPC file data: " + filepath);
    }

    return deserialize_table_ipc(buffer.data(), buffer.size(), device);
}

} // namespace interop
} // namespace openkl

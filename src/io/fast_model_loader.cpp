#include "openkl/io/fast_model_loader.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <fstream>

namespace openkl {
namespace io {

// GGUF Constants
static constexpr uint32_t GGUF_MAGIC = 0x46554747; // 'GGUF' little-endian

enum class GGUFValueType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12
};

enum class GGMLType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    I8 = 12,
    I16 = 13,
    I32 = 14,
    I64 = 15,
    F64 = 16,
    BF16 = 24
};

static DataType ggml_to_openkl_dtype(uint32_t type) {
    switch (static_cast<GGMLType>(type)) {
        case GGMLType::F32:  return DataType::Float32;
        case GGMLType::F16:  return DataType::Float16;
        case GGMLType::BF16: return DataType::BFloat16;
        case GGMLType::F64:  return DataType::Float64;
        case GGMLType::I8:   return DataType::Int8;
        case GGMLType::I16:  return DataType::Int16;
        case GGMLType::I32:  return DataType::Int32;
        case GGMLType::I64:  return DataType::Int64;
        case GGMLType::Q4_0:
        case GGMLType::Q4_1: return DataType::Int4;
        default:             return DataType::UInt8; // raw fallback
    }
}

static uint32_t openkl_dtype_to_ggml(DataType dtype) {
    switch (dtype) {
        case DataType::Float32:  return static_cast<uint32_t>(GGMLType::F32);
        case DataType::Float16:  return static_cast<uint32_t>(GGMLType::F16);
        case DataType::BFloat16: return static_cast<uint32_t>(GGMLType::BF16);
        case DataType::Float64:  return static_cast<uint32_t>(GGMLType::F64);
        case DataType::Int8:     return static_cast<uint32_t>(GGMLType::I8);
        case DataType::Int16:    return static_cast<uint32_t>(GGMLType::I16);
        case DataType::Int32:    return static_cast<uint32_t>(GGMLType::I32);
        case DataType::Int64:    return static_cast<uint32_t>(GGMLType::I64);
        case DataType::Int4:     return static_cast<uint32_t>(GGMLType::Q4_0);
        default:                 return static_cast<uint32_t>(GGMLType::F32);
    }
}

static DataType safetensors_to_openkl_dtype(const std::string& type_str) {
    if (type_str == "F32") return DataType::Float32;
    if (type_str == "F16") return DataType::Float16;
    if (type_str == "BF16") return DataType::BFloat16;
    if (type_str == "F64") return DataType::Float64;
    if (type_str == "I8") return DataType::Int8;
    if (type_str == "I16") return DataType::Int16;
    if (type_str == "I32") return DataType::Int32;
    if (type_str == "I64") return DataType::Int64;
    if (type_str == "U8") return DataType::UInt8;
    if (type_str == "U16") return DataType::UInt16;
    if (type_str == "U32") return DataType::UInt32;
    if (type_str == "U64") return DataType::UInt64;
    if (type_str == "BOOL") return DataType::Bool;
    return DataType::Float32;
}

static std::string openkl_dtype_to_safetensors(DataType dtype) {
    switch (dtype) {
        case DataType::Float32:  return "F32";
        case DataType::Float16:  return "F16";
        case DataType::BFloat16: return "BF16";
        case DataType::Float64:  return "F64";
        case DataType::Int8:     return "I8";
        case DataType::Int16:    return "I16";
        case DataType::Int32:    return "I32";
        case DataType::Int64:    return "I64";
        case DataType::UInt8:    return "U8";
        case DataType::UInt16:   return "U16";
        case DataType::UInt32:   return "U32";
        case DataType::UInt64:   return "U64";
        case DataType::Bool:     return "BOOL";
        default:                 return "F32";
    }
}

FastModelLoader::FastModelLoader() = default;

FastModelLoader::~FastModelLoader() {
    close();
}

FastModelLoader::FastModelLoader(FastModelLoader&& other) noexcept
    : filepath_(std::move(other.filepath_)),
      fd_(other.fd_),
      mmap_ptr_(std::move(other.mmap_ptr_)),
      file_size_(other.file_size_),
      format_(other.format_),
      tensors_(std::move(other.tensors_)),
      tensor_names_(std::move(other.tensor_names_)),
      metadata_(std::move(other.metadata_)) {
    other.fd_ = -1;
    other.mmap_ptr_ = nullptr;
    other.file_size_ = 0;
    other.format_ = ModelFileFormat::Unknown;
}

FastModelLoader& FastModelLoader::operator=(FastModelLoader&& other) noexcept {
    if (this != &other) {
        close();
        filepath_ = std::move(other.filepath_);
        fd_ = other.fd_;
        mmap_ptr_ = std::move(other.mmap_ptr_);
        file_size_ = other.file_size_;
        format_ = other.format_;
        tensors_ = std::move(other.tensors_);
        tensor_names_ = std::move(other.tensor_names_);
        metadata_ = std::move(other.metadata_);

        other.fd_ = -1;
        other.mmap_ptr_ = nullptr;
        other.file_size_ = 0;
        other.format_ = ModelFileFormat::Unknown;
    }
    return *this;
}

void FastModelLoader::close() {
    mmap_ptr_.reset();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    format_ = ModelFileFormat::Unknown;
    tensors_.clear();
    tensor_names_.clear();
    metadata_.clear();
}

std::string FastModelLoader::format_string() const {
    switch (format_) {
        case ModelFileFormat::GGUF_v1: return "GGUF_v1";
        case ModelFileFormat::GGUF_v2: return "GGUF_v2";
        case ModelFileFormat::GGUF_v3: return "GGUF_v3";
        case ModelFileFormat::Safetensors: return "Safetensors";
        default: return "Unknown";
    }
}

bool FastModelLoader::open(const std::string& filepath) {
    close();
    filepath_ = filepath;

    fd_ = ::open(filepath.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return false;
    }

    struct stat st;
    if (fstat(fd_, &st) < 0) {
        ::close(fd_);
        fd_ = -1;
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    if (file_size_ < 8) {
        ::close(fd_);
        fd_ = -1;
        return false;
    }

    void* mapping = mmap(nullptr, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (mapping == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        mmap_ptr_ = nullptr;
        return false;
    }

    mmap_ptr_ = std::shared_ptr<void>(mapping, [size = file_size_](void* ptr) {
        munmap(ptr, size);
    });

    // Check GGUF Magic ('GGUF' = 0x46554747)
    uint32_t magic = 0;
    std::memcpy(&magic, mmap_ptr_.get(), sizeof(uint32_t));
    if (magic == GGUF_MAGIC) {
        return parse_gguf();
    }

    // Otherwise test for Safetensors (first 8 bytes is uint64_t JSON header size)
    return parse_safetensors();
}

bool FastModelLoader::parse_gguf() {
    const uint8_t* base = static_cast<const uint8_t*>(mmap_ptr_.get());
    size_t cursor = 4; // after magic

    if (cursor + 4 > file_size_) return false;
    uint32_t version = 0;
    std::memcpy(&version, base + cursor, 4);
    cursor += 4;

    if (version == 1) {
        format_ = ModelFileFormat::GGUF_v1;
    } else if (version == 2) {
        format_ = ModelFileFormat::GGUF_v2;
    } else if (version == 3) {
        format_ = ModelFileFormat::GGUF_v3;
    } else {
        return false;
    }

    uint64_t tensor_count = 0;
    uint64_t metadata_kv_count = 0;

    if (version == 1) {
        if (cursor + 8 > file_size_) return false;
        uint32_t tc32, mc32;
        std::memcpy(&tc32, base + cursor, 4); cursor += 4;
        std::memcpy(&mc32, base + cursor, 4); cursor += 4;
        tensor_count = tc32;
        metadata_kv_count = mc32;
    } else {
        if (cursor + 16 > file_size_) return false;
        std::memcpy(&tensor_count, base + cursor, 8); cursor += 8;
        std::memcpy(&metadata_kv_count, base + cursor, 8); cursor += 8;
    }

    auto read_string = [&](std::string& out_str) -> bool {
        uint64_t len = 0;
        if (version == 1) {
            if (cursor + 4 > file_size_) return false;
            uint32_t l32;
            std::memcpy(&l32, base + cursor, 4); cursor += 4;
            len = l32;
        } else {
            if (cursor + 8 > file_size_) return false;
            std::memcpy(&len, base + cursor, 8); cursor += 8;
        }
        if (cursor + len > file_size_) return false;
        out_str.assign(reinterpret_cast<const char*>(base + cursor), len);
        cursor += len;
        return true;
    };

    uint32_t alignment = 32;

    // Parse Metadata KV Pairs
    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        std::string key;
        if (!read_string(key)) return false;

        if (cursor + 4 > file_size_) return false;
        uint32_t val_type = 0;
        std::memcpy(&val_type, base + cursor, 4); cursor += 4;

        switch (static_cast<GGUFValueType>(val_type)) {
            case GGUFValueType::UINT8: {
                if (cursor + 1 > file_size_) return false;
                metadata_[key] = static_cast<uint64_t>(base[cursor++]);
                break;
            }
            case GGUFValueType::INT8: {
                if (cursor + 1 > file_size_) return false;
                int8_t v = static_cast<int8_t>(base[cursor++]);
                metadata_[key] = static_cast<int64_t>(v);
                break;
            }
            case GGUFValueType::UINT16: {
                if (cursor + 2 > file_size_) return false;
                uint16_t v; std::memcpy(&v, base + cursor, 2); cursor += 2;
                metadata_[key] = static_cast<uint64_t>(v);
                break;
            }
            case GGUFValueType::INT16: {
                if (cursor + 2 > file_size_) return false;
                int16_t v; std::memcpy(&v, base + cursor, 2); cursor += 2;
                metadata_[key] = static_cast<int64_t>(v);
                break;
            }
            case GGUFValueType::UINT32: {
                if (cursor + 4 > file_size_) return false;
                uint32_t v; std::memcpy(&v, base + cursor, 4); cursor += 4;
                if (key == "general.alignment") alignment = v;
                metadata_[key] = static_cast<uint64_t>(v);
                break;
            }
            case GGUFValueType::INT32: {
                if (cursor + 4 > file_size_) return false;
                int32_t v; std::memcpy(&v, base + cursor, 4); cursor += 4;
                metadata_[key] = static_cast<int64_t>(v);
                break;
            }
            case GGUFValueType::FLOAT32: {
                if (cursor + 4 > file_size_) return false;
                float v; std::memcpy(&v, base + cursor, 4); cursor += 4;
                metadata_[key] = v;
                break;
            }
            case GGUFValueType::BOOL: {
                if (cursor + 1 > file_size_) return false;
                metadata_[key] = (base[cursor++] != 0);
                break;
            }
            case GGUFValueType::STRING: {
                std::string s;
                if (!read_string(s)) return false;
                metadata_[key] = s;
                break;
            }
            case GGUFValueType::UINT64: {
                if (cursor + 8 > file_size_) return false;
                uint64_t v; std::memcpy(&v, base + cursor, 8); cursor += 8;
                metadata_[key] = v;
                break;
            }
            case GGUFValueType::INT64: {
                if (cursor + 8 > file_size_) return false;
                int64_t v; std::memcpy(&v, base + cursor, 8); cursor += 8;
                metadata_[key] = v;
                break;
            }
            case GGUFValueType::FLOAT64: {
                if (cursor + 8 > file_size_) return false;
                double v; std::memcpy(&v, base + cursor, 8); cursor += 8;
                metadata_[key] = v;
                break;
            }
            case GGUFValueType::ARRAY: {
                if (cursor + 4 > file_size_) return false;
                uint32_t elem_type; std::memcpy(&elem_type, base + cursor, 4); cursor += 4;
                uint64_t count = 0;
                if (version == 1) {
                    if (cursor + 4 > file_size_) return false;
                    uint32_t c32; std::memcpy(&c32, base + cursor, 4); cursor += 4;
                    count = c32;
                } else {
                    if (cursor + 8 > file_size_) return false;
                    std::memcpy(&count, base + cursor, 8); cursor += 8;
                }
                if (elem_type == static_cast<uint32_t>(GGUFValueType::STRING)) {
                    std::vector<std::string> arr;
                    arr.reserve(count);
                    for (uint64_t k = 0; k < count; ++k) {
                        std::string s;
                        if (!read_string(s)) return false;
                        arr.push_back(s);
                    }
                    metadata_[key] = arr;
                } else if (elem_type == static_cast<uint32_t>(GGUFValueType::INT64) ||
                           elem_type == static_cast<uint32_t>(GGUFValueType::INT32)) {
                    std::vector<int64_t> arr;
                    arr.reserve(count);
                    size_t sz = (elem_type == static_cast<uint32_t>(GGUFValueType::INT32)) ? 4 : 8;
                    for (uint64_t k = 0; k < count; ++k) {
                        if (cursor + sz > file_size_) return false;
                        int64_t v = 0;
                        if (sz == 4) { int32_t v32; std::memcpy(&v32, base + cursor, 4); v = v32; }
                        else { std::memcpy(&v, base + cursor, 8); }
                        cursor += sz;
                        arr.push_back(v);
                    }
                    metadata_[key] = arr;
                } else {
                    // Skip unsupported array types
                    return false;
                }
                break;
            }
            default:
                return false;
        }
    }

    struct RawTensorInfo {
        std::string name;
        std::vector<int64_t> shape;
        DataType dtype;
        uint64_t offset;
        size_t nbytes;
    };
    std::vector<RawTensorInfo> raw_tensors;
    raw_tensors.reserve(tensor_count);

    // Parse Tensor Headers
    for (uint64_t i = 0; i < tensor_count; ++i) {
        std::string name;
        if (!read_string(name)) return false;

        if (cursor + 4 > file_size_) return false;
        uint32_t n_dims; std::memcpy(&n_dims, base + cursor, 4); cursor += 4;

        if (cursor + n_dims * 8 + 4 + 8 > file_size_) return false;
        std::vector<int64_t> shape(n_dims);
        size_t total_elements = 1;
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim_val;
            std::memcpy(&dim_val, base + cursor, 8); cursor += 8;
            shape[d] = static_cast<int64_t>(dim_val);
            total_elements *= shape[d];
        }

        uint32_t ggml_type;
        std::memcpy(&ggml_type, base + cursor, 4); cursor += 4;
        DataType dtype = ggml_to_openkl_dtype(ggml_type);

        uint64_t offset;
        std::memcpy(&offset, base + cursor, 8); cursor += 8;

        size_t nbytes = total_elements * data_type_size(dtype);
        raw_tensors.push_back({name, shape, dtype, offset, nbytes});
    }

    // Align cursor to general.alignment for tensor payload start
    size_t tensor_data_offset = (cursor + alignment - 1) & ~(alignment - 1);
    for (const auto& raw : raw_tensors) {
        TensorMeta meta;
        meta.name = raw.name;
        meta.shape = raw.shape;
        meta.dtype = raw.dtype;
        meta.byte_offset = tensor_data_offset + raw.offset;
        meta.size_in_bytes = raw.nbytes;

        tensors_[raw.name] = meta;
        tensor_names_.push_back(raw.name);
    }

    return true;
}

bool FastModelLoader::parse_safetensors() {
    const uint8_t* base = static_cast<const uint8_t*>(mmap_ptr_.get());
    if (file_size_ < 8) return false;

    uint64_t header_len = 0;
    std::memcpy(&header_len, base, 8);
    if (8 + header_len > file_size_) return false;

    format_ = ModelFileFormat::Safetensors;
    std::string json_str(reinterpret_cast<const char*>(base + 8), header_len);
    size_t payload_base = 8 + header_len;

    // Fast, lightweight JSON Parser tailored for Safetensors metadata
    // Format: { "name": { "dtype": "...", "shape": [...], "data_offsets": [b, e] }, ... }
    size_t pos = 0;
    auto skip_whitespace = [&]() {
        while (pos < json_str.size() && (json_str[pos] == ' ' || json_str[pos] == '\t' ||
                                         json_str[pos] == '\n' || json_str[pos] == '\r')) {
            pos++;
        }
    };

    auto read_json_string = [&](std::string& out) -> bool {
        skip_whitespace();
        if (pos >= json_str.size() || json_str[pos] != '"') return false;
        pos++;
        size_t start = pos;
        while (pos < json_str.size() && json_str[pos] != '"') {
            if (json_str[pos] == '\\') pos += 2;
            else pos++;
        }
        if (pos >= json_str.size()) return false;
        out = json_str.substr(start, pos - start);
        pos++;
        return true;
    };

    skip_whitespace();
    if (pos >= json_str.size() || json_str[pos] != '{') return false;
    pos++;

    while (pos < json_str.size()) {
        skip_whitespace();
        if (pos < json_str.size() && json_str[pos] == '}') {
            pos++;
            break;
        }

        std::string key;
        if (!read_json_string(key)) break;

        skip_whitespace();
        if (pos >= json_str.size() || json_str[pos] != ':') break;
        pos++; // skip ':'
        skip_whitespace();

        if (key == "__metadata__") {
            // Read __metadata__ sub-object
            if (pos < json_str.size() && json_str[pos] == '{') {
                pos++;
                while (pos < json_str.size()) {
                    skip_whitespace();
                    if (pos < json_str.size() && json_str[pos] == '}') { pos++; break; }
                    std::string mkey, mval;
                    if (!read_json_string(mkey)) break;
                    skip_whitespace();
                    if (pos < json_str.size() && json_str[pos] == ':') pos++;
                    if (!read_json_string(mval)) break;
                    metadata_[mkey] = mval;
                    skip_whitespace();
                    if (pos < json_str.size() && json_str[pos] == ',') pos++;
                }
            }
        } else {
            // Tensor entry: { "dtype": "...", "shape": [...], "data_offsets": [...] }
            if (pos < json_str.size() && json_str[pos] == '{') {
                pos++;
                TensorMeta meta;
                meta.name = key;
                size_t offset_begin = 0, offset_end = 0;

                while (pos < json_str.size()) {
                    skip_whitespace();
                    if (pos < json_str.size() && json_str[pos] == '}') { pos++; break; }
                    std::string prop;
                    if (!read_json_string(prop)) break;
                    skip_whitespace();
                    if (pos < json_str.size() && json_str[pos] == ':') pos++;
                    skip_whitespace();

                    if (prop == "dtype") {
                        std::string dt_str;
                        if (read_json_string(dt_str)) {
                            meta.dtype = safetensors_to_openkl_dtype(dt_str);
                        }
                    } else if (prop == "shape") {
                        if (pos < json_str.size() && json_str[pos] == '[') {
                            pos++;
                            while (pos < json_str.size()) {
                                skip_whitespace();
                                if (pos < json_str.size() && json_str[pos] == ']') { pos++; break; }
                                char* endptr = nullptr;
                                int64_t dim = std::strtoll(&json_str[pos], &endptr, 10);
                                if (endptr == &json_str[pos]) break;
                                meta.shape.push_back(dim);
                                pos = endptr - &json_str[0];
                                skip_whitespace();
                                if (pos < json_str.size() && json_str[pos] == ',') pos++;
                            }
                        }
                    } else if (prop == "data_offsets") {
                        if (pos < json_str.size() && json_str[pos] == '[') {
                            pos++;
                            skip_whitespace();
                            char* endptr = nullptr;
                            offset_begin = std::strtoull(&json_str[pos], &endptr, 10);
                            pos = endptr - &json_str[0];
                            skip_whitespace();
                            if (pos < json_str.size() && json_str[pos] == ',') pos++;
                            skip_whitespace();
                            offset_end = std::strtoull(&json_str[pos], &endptr, 10);
                            pos = endptr - &json_str[0];
                            skip_whitespace();
                            if (pos < json_str.size() && json_str[pos] == ']') pos++;
                        }
                    } else {
                        // Skip unknown property
                        while (pos < json_str.size() && json_str[pos] != ',' && json_str[pos] != '}') pos++;
                    }

                    skip_whitespace();
                    if (pos < json_str.size() && json_str[pos] == ',') pos++;
                }

                meta.byte_offset = payload_base + offset_begin;
                meta.size_in_bytes = offset_end - offset_begin;
                tensors_[key] = meta;
                tensor_names_.push_back(key);
            }
        }

        skip_whitespace();
        if (pos < json_str.size() && json_str[pos] == ',') pos++;
    }

    return true;
}

bool FastModelLoader::has_tensor(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

TensorMeta FastModelLoader::get_tensor_meta(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Tensor not found in model file: " + name);
    }
    return it->second;
}

std::shared_ptr<NDArray> FastModelLoader::get_tensor(const std::string& name, DeviceType device) const {
    auto meta = get_tensor_meta(name);
    if (!mmap_ptr_) {
        throw std::runtime_error("Model file is not open");
    }

    if (meta.byte_offset > file_size_ || meta.size_in_bytes > file_size_ - meta.byte_offset) {
        throw std::runtime_error("Tensor byte offset exceeds file boundary");
    }

    void* tensor_ptr = static_cast<char*>(mmap_ptr_.get()) + meta.byte_offset;

    // Safetensors offsets are byte offsets and may not permit typed loads.
    std::shared_ptr<Buffer> buffer;
    const size_t width = data_type_size(meta.dtype);
    if (width && reinterpret_cast<uintptr_t>(tensor_ptr) % width != 0) {
        buffer = Buffer::create(meta.size_in_bytes, device);
        if (meta.size_in_bytes) std::memcpy(buffer->data(), tensor_ptr, meta.size_in_bytes);
    } else {
        buffer = Buffer::from_unowned(tensor_ptr, meta.size_in_bytes, device,
                                      [mapping = mmap_ptr_]() mutable { mapping.reset(); });
    }

    // Compute standard contiguous row-major strides (in bytes)
    std::vector<int64_t> strides(meta.shape.size(), 0);
    int64_t current_stride = static_cast<int64_t>(data_type_size(meta.dtype));
    for (int i = static_cast<int>(meta.shape.size()) - 1; i >= 0; --i) {
        strides[i] = current_stride;
        current_stride *= (meta.shape[i] == 0 ? 1 : meta.shape[i]);
    }

    return NDArray::from_buffer(buffer, meta.shape, strides, 0, meta.dtype);
}

bool FastModelLoader::has_metadata(const std::string& key) const {
    return metadata_.find(key) != metadata_.end();
}

MetadataValue FastModelLoader::get_metadata(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) {
        throw std::runtime_error("Metadata key not found: " + key);
    }
    return it->second;
}

std::shared_ptr<FastModelLoader> FastModelLoader::load(const std::string& filepath) {
    auto loader = std::make_shared<FastModelLoader>();
    if (!loader->open(filepath)) {
        throw std::runtime_error("Failed to open or parse model file: " + filepath);
    }
    return loader;
}

std::shared_ptr<FastModelLoader> FastModelLoader::load_gguf(const std::string& filepath) {
    auto loader = load(filepath);
    if (loader->format() != ModelFileFormat::GGUF_v1 &&
        loader->format() != ModelFileFormat::GGUF_v2 &&
        loader->format() != ModelFileFormat::GGUF_v3) {
        throw std::runtime_error("File is not a valid GGUF file: " + filepath);
    }
    return loader;
}

std::shared_ptr<FastModelLoader> FastModelLoader::load_safetensors(const std::string& filepath) {
    auto loader = load(filepath);
    if (loader->format() != ModelFileFormat::Safetensors) {
        throw std::runtime_error("File is not a valid Safetensors file: " + filepath);
    }
    return loader;
}

// Helpers for creating synthetic GGUF and Safetensors files
bool FastModelLoader::save_dummy_gguf(const std::string& filepath,
                                      uint32_t version,
                                      const std::unordered_map<std::string, std::shared_ptr<NDArray>>& tensors,
                                      const std::unordered_map<std::string, std::string>& metadata) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    // Magic: 'GGUF'
    out.write(reinterpret_cast<const char*>(&GGUF_MAGIC), 4);
    out.write(reinterpret_cast<const char*>(&version), 4);

    uint64_t tensor_count = tensors.size();
    uint64_t meta_count = metadata.size();

    if (version == 1) {
        uint32_t tc32 = static_cast<uint32_t>(tensor_count);
        uint32_t mc32 = static_cast<uint32_t>(meta_count);
        out.write(reinterpret_cast<const char*>(&tc32), 4);
        out.write(reinterpret_cast<const char*>(&mc32), 4);
    } else {
        out.write(reinterpret_cast<const char*>(&tensor_count), 8);
        out.write(reinterpret_cast<const char*>(&meta_count), 8);
    }

    auto write_string = [&](const std::string& str) {
        if (version == 1) {
            uint32_t l32 = static_cast<uint32_t>(str.size());
            out.write(reinterpret_cast<const char*>(&l32), 4);
        } else {
            uint64_t l64 = str.size();
            out.write(reinterpret_cast<const char*>(&l64), 8);
        }
        out.write(str.data(), str.size());
    };

    // Write Metadata
    for (const auto& [k, v] : metadata) {
        write_string(k);
        uint32_t str_type = static_cast<uint32_t>(GGUFValueType::STRING);
        out.write(reinterpret_cast<const char*>(&str_type), 4);
        write_string(v);
    }

    // Prepare Tensor Infos
    uint32_t alignment = 32;
    uint64_t current_offset = 0;

    struct PreparedTensor {
        std::string name;
        std::vector<int64_t> shape;
        uint32_t ggml_type;
        uint64_t offset;
        std::shared_ptr<NDArray> arr;
    };
    std::vector<PreparedTensor> prep;
    prep.reserve(tensors.size());

    for (const auto& [name, arr] : tensors) {
        uint32_t ggml_type = openkl_dtype_to_ggml(arr->dtype());
        prep.push_back({name, arr->shape(), ggml_type, current_offset, arr});
        current_offset += arr->nbytes();
    }

    // Write Tensor Headers
    for (const auto& pt : prep) {
        write_string(pt.name);
        uint32_t n_dims = static_cast<uint32_t>(pt.shape.size());
        out.write(reinterpret_cast<const char*>(&n_dims), 4);
        for (auto d : pt.shape) {
            uint64_t d64 = static_cast<uint64_t>(d);
            out.write(reinterpret_cast<const char*>(&d64), 8);
        }
        out.write(reinterpret_cast<const char*>(&pt.ggml_type), 4);
        out.write(reinterpret_cast<const char*>(&pt.offset), 8);
    }

    // Padding to alignment
    size_t header_pos = out.tellp();
    size_t aligned_pos = (header_pos + alignment - 1) & ~(alignment - 1);
    size_t pad = aligned_pos - header_pos;
    if (pad > 0) {
        std::vector<char> zeros(pad, 0);
        out.write(zeros.data(), pad);
    }

    // Write Tensor Data
    for (const auto& pt : prep) {
        out.write(static_cast<const char*>(pt.arr->raw_data()), pt.arr->nbytes());
    }

    return true;
}

bool FastModelLoader::save_dummy_safetensors(const std::string& filepath,
                                             const std::unordered_map<std::string, std::shared_ptr<NDArray>>& tensors,
                                             const std::unordered_map<std::string, std::string>& metadata) {
    std::ostringstream json;
    json << "{";

    if (!metadata.empty()) {
        json << "\"__metadata__\":{";
        bool first = true;
        for (const auto& [k, v] : metadata) {
            if (!first) json << ",";
            json << "\"" << k << "\":\"" << v << "\"";
            first = false;
        }
        json << "},";
    }

    size_t current_offset = 0;
    bool first_t = true;
    for (const auto& [name, arr] : tensors) {
        if (!first_t) json << ",";
        first_t = false;
        json << "\"" << name << "\":{";
        json << "\"dtype\":\"" << openkl_dtype_to_safetensors(arr->dtype()) << "\",";
        json << "\"shape\":[";
        for (size_t i = 0; i < arr->shape().size(); ++i) {
            if (i > 0) json << ",";
            json << arr->shape()[i];
        }
        json << "],";
        size_t next_offset = current_offset + arr->nbytes();
        json << "\"data_offsets\":[" << current_offset << "," << next_offset << "]";
        json << "}";
        current_offset = next_offset;
    }
    json << "}";

    std::string json_str = json.str();
    uint64_t header_len = json_str.size();

    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    out.write(reinterpret_cast<const char*>(&header_len), 8);
    out.write(json_str.data(), header_len);

    for (const auto& [name, arr] : tensors) {
        out.write(static_cast<const char*>(arr->raw_data()), arr->nbytes());
    }

    return true;
}

} // namespace io
} // namespace openkl

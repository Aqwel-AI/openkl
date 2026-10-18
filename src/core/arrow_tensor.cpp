#include "openkl/storage/arrow_tensor.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <sstream>

namespace openkl {
namespace storage {

// Arrow IPC stream constants
static const uint32_t ARROW_CONTINUATION_MARKER = 0xFFFFFFFF;
static const uint32_t ARROW_TENSOR_MAGIC = 0x4152544E; // "ARTN"

static inline size_t align8(size_t n) {
    return (n + 7) & ~size_t(7);
}

static inline size_t align64(size_t n) {
    return (n + 63) & ~size_t(63);
}

std::vector<uint8_t> ArrowTensorBridge::to_arrow_ipc(const NDArray& arr,
                                                    const std::vector<std::string>& dim_names) {
    // Construct serialized Arrow IPC Tensor message
    // 1. Metadata payload:
    //    magic (4) + dtype (4) + ndim (4) + shape (ndim * 8) + strides (ndim * 8) +
    //    dim_names_count (4) + [dim_name_len (4) + dim_name]* + body_bytes (8)
    std::vector<uint8_t> meta_buf;
    auto append_meta = [&meta_buf](const void* src, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        meta_buf.insert(meta_buf.end(), p, p + bytes);
    };

    uint32_t magic = ARROW_TENSOR_MAGIC;
    append_meta(&magic, sizeof(magic));

    uint32_t dt = static_cast<uint32_t>(arr.dtype());
    append_meta(&dt, sizeof(dt));

    uint32_t ndim = static_cast<uint32_t>(arr.ndim());
    append_meta(&ndim, sizeof(ndim));

    for (int64_t d : arr.shape()) {
        uint64_t val = static_cast<uint64_t>(d);
        append_meta(&val, sizeof(val));
    }

    for (int64_t s : arr.strides()) {
        uint64_t val = static_cast<uint64_t>(s);
        append_meta(&val, sizeof(val));
    }

    uint32_t num_names = static_cast<uint32_t>(dim_names.size());
    append_meta(&num_names, sizeof(num_names));
    for (const auto& name : dim_names) {
        uint32_t len = static_cast<uint32_t>(name.size());
        append_meta(&len, sizeof(len));
        append_meta(name.data(), len);
    }

    uint64_t body_bytes = static_cast<uint64_t>(arr.nbytes());
    append_meta(&body_bytes, sizeof(body_bytes));

    // Pad metadata to 8-byte boundary
    size_t unpadded_meta_size = meta_buf.size();
    size_t padded_meta_size = align8(unpadded_meta_size);
    if (padded_meta_size > unpadded_meta_size) {
        meta_buf.resize(padded_meta_size, 0);
    }

    // Now assemble full IPC stream message:
    // Continuation (4) + meta_size (4) + meta_buf + body_pad + body_bytes + EOS
    std::vector<uint8_t> out;
    size_t total_est = 8 + padded_meta_size + align64(body_bytes) + 8;
    out.reserve(total_est);

    uint32_t continuation = ARROW_CONTINUATION_MARKER;
    uint32_t meta_size_i32 = static_cast<uint32_t>(padded_meta_size);

    auto append_out = [&out](const void* src, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(src);
        out.insert(out.end(), p, p + bytes);
    };

    append_out(&continuation, sizeof(continuation));
    append_out(&meta_size_i32, sizeof(meta_size_i32));
    append_out(meta_buf.data(), meta_buf.size());

    // Pad up to 64-byte alignment before body
    size_t current_len = out.size();
    size_t aligned_len = align64(current_len);
    if (aligned_len > current_len) {
        out.resize(aligned_len, 0);
    }

    // Append tensor body data
    if (body_bytes > 0 && arr.raw_data() != nullptr) {
        append_out(arr.raw_data(), body_bytes);
    }

    // Pad body to 8-byte alignment
    size_t body_cur = out.size();
    size_t body_aligned = align8(body_cur);
    if (body_aligned > body_cur) {
        out.resize(body_aligned, 0);
    }

    // Write EOS (End of Stream) message
    uint32_t eos_continuation = ARROW_CONTINUATION_MARKER;
    uint32_t eos_meta_size = 0;
    append_out(&eos_continuation, sizeof(eos_continuation));
    append_out(&eos_meta_size, sizeof(eos_meta_size));

    return out;
}

void ArrowTensorBridge::to_arrow_ipc_file(const std::string& filepath,
                                         const NDArray& arr,
                                         const std::vector<std::string>& dim_names) {
    auto bytes = to_arrow_ipc(arr, dim_names);
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("ArrowTensorBridge: Failed to open file for writing: " + filepath);
    }
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

ArrowTensorMetadata ArrowTensorBridge::inspect_arrow_ipc(const void* data, size_t size) {
    if (size < 8) {
        throw std::runtime_error("ArrowTensorBridge: Buffer too small for Arrow IPC stream");
    }

    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t continuation = 0;
    uint32_t meta_size = 0;
    std::memcpy(&continuation, p, 4);
    std::memcpy(&meta_size, p + 4, 4);

    if (continuation != ARROW_CONTINUATION_MARKER) {
        throw std::runtime_error("ArrowTensorBridge: Missing Arrow continuation marker");
    }

    if (size < 8 + meta_size) {
        throw std::runtime_error("ArrowTensorBridge: Incomplete Arrow IPC metadata");
    }

    const uint8_t* meta = p + 8;
    size_t pos = 0;
    auto read_field = [meta, meta_size, &pos](void* dst, size_t bytes) {
        if (pos + bytes > meta_size) {
            throw std::runtime_error("ArrowTensorBridge: Corrupted Arrow metadata payload");
        }
        std::memcpy(dst, meta + pos, bytes);
        pos += bytes;
    };

    uint32_t magic = 0, dt_val = 0, ndim = 0;
    read_field(&magic, sizeof(magic));
    if (magic != ARROW_TENSOR_MAGIC) {
        throw std::runtime_error("ArrowTensorBridge: Invalid Arrow Tensor IPC magic marker");
    }

    read_field(&dt_val, sizeof(dt_val));
    read_field(&ndim, sizeof(ndim));

    ArrowTensorMetadata info;
    info.dtype = static_cast<DataType>(dt_val);
    info.shape.resize(ndim);
    info.strides.resize(ndim);

    for (uint32_t i = 0; i < ndim; ++i) {
        uint64_t d = 0;
        read_field(&d, sizeof(d));
        info.shape[i] = static_cast<int64_t>(d);
    }

    for (uint32_t i = 0; i < ndim; ++i) {
        uint64_t s = 0;
        read_field(&s, sizeof(s));
        info.strides[i] = static_cast<int64_t>(s);
    }

    uint32_t num_names = 0;
    read_field(&num_names, sizeof(num_names));
    info.dim_names.resize(num_names);
    for (uint32_t i = 0; i < num_names; ++i) {
        uint32_t len = 0;
        read_field(&len, sizeof(len));
        if (pos + len > meta_size) throw std::runtime_error("ArrowTensorBridge: Corrupted dim_name");
        info.dim_names[i] = std::string(reinterpret_cast<const char*>(meta + pos), len);
        pos += len;
    }

    read_field(&info.body_bytes, sizeof(info.body_bytes));
    return info;
}

std::shared_ptr<NDArray> ArrowTensorBridge::from_arrow_ipc(const void* data, size_t size) {
    auto meta = inspect_arrow_ipc(data, size);

    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t meta_size = 0;
    std::memcpy(&meta_size, p + 4, 4);

    size_t header_len = 8 + meta_size;
    size_t body_offset = align64(header_len);

    if (body_offset + meta.body_bytes > size) {
        throw std::runtime_error("ArrowTensorBridge: Truncated Arrow Tensor body buffer");
    }

    return NDArray::from_raw_data(p + body_offset, meta.shape, meta.dtype, DeviceType::CPU, true);
}

std::shared_ptr<NDArray> ArrowTensorBridge::from_arrow_ipc_file(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("ArrowTensorBridge: Failed to open file: " + filepath);
    }
    size_t size = in.tellg();
    in.seekg(0);

    std::vector<uint8_t> buffer(size);
    in.read(reinterpret_cast<char*>(buffer.data()), size);
    return from_arrow_ipc(buffer.data(), size);
}

} // namespace storage
} // namespace openkl

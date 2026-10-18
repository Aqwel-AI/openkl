#include "openkl/storage/zstd_array.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <algorithm>

namespace openkl {
namespace storage {

static const uint8_t ZSTD_MAGIC[8] = { 'K', 'N', 'P', 'Z', 'S', 'T', 'D', 0x01 };
static const uint32_t DEFAULT_BLOCK_SIZE = 65536;

void ZstdArrayConnector::byte_shuffle(const uint8_t* src, uint8_t* dst, size_t num_elements, size_t element_size) {
    if (element_size <= 1 || num_elements == 0) {
        std::memcpy(dst, src, num_elements * element_size);
        return;
    }

    for (size_t b = 0; b < element_size; ++b) {
        uint8_t* out_plane = dst + b * num_elements;
        for (size_t i = 0; i < num_elements; ++i) {
            out_plane[i] = src[i * element_size + b];
        }
    }
}

void ZstdArrayConnector::byte_unshuffle(const uint8_t* src, uint8_t* dst, size_t num_elements, size_t element_size) {
    if (element_size <= 1 || num_elements == 0) {
        std::memcpy(dst, src, num_elements * element_size);
        return;
    }

    for (size_t b = 0; b < element_size; ++b) {
        const uint8_t* in_plane = src + b * num_elements;
        for (size_t i = 0; i < num_elements; ++i) {
            dst[i * element_size + b] = in_plane[i];
        }
    }
}

// Fast LZ-based block compression
static std::vector<uint8_t> compress_lz_block(const uint8_t* src, size_t src_len) {
    if (src_len == 0) return {};

    std::vector<uint8_t> out;
    out.reserve(src_len);

    const size_t HASH_SIZE = 4096;
    int32_t hash_table[HASH_SIZE];
    std::fill(hash_table, hash_table + HASH_SIZE, -1);

    auto hash_func = [](uint32_t val) -> size_t {
        return ((val * 2654435761U) >> 20) & 0xFFF;
    };

    size_t ip = 0;
    size_t anchor = 0;

    while (ip + 4 < src_len) {
        uint32_t val;
        std::memcpy(&val, src + ip, sizeof(val));
        size_t h = hash_func(val);
        int32_t ref = hash_table[h];
        hash_table[h] = static_cast<int32_t>(ip);

        if (ref >= 0 && (ip - ref) < 65535 && std::memcmp(src + ip, src + ref, 4) == 0) {
            // Found match! Emit literals from anchor to ip
            size_t lit_len = ip - anchor;
            // Match length extension
            size_t match_len = 4;
            while (ip + match_len < src_len && src[ip + match_len] == src[ref + match_len]) {
                match_len++;
            }

            // Encode token: if lit_len < 15, low 4 bits lit_len; high 4 bits min(match_len - 4, 15)
            uint8_t token = static_cast<uint8_t>((std::min<size_t>(lit_len, 15) << 4) |
                                                 (std::min<size_t>(match_len - 4, 15)));
            out.push_back(token);
            if (lit_len >= 15) {
                size_t rem = lit_len - 15;
                while (rem >= 255) { out.push_back(255); rem -= 255; }
                out.push_back(static_cast<uint8_t>(rem));
            }
            if (lit_len > 0) {
                out.insert(out.end(), src + anchor, src + anchor + lit_len);
            }

            // Offset
            uint16_t offset = static_cast<uint16_t>(ip - ref);
            out.push_back(static_cast<uint8_t>(offset & 0xFF));
            out.push_back(static_cast<uint8_t>((offset >> 8) & 0xFF));

            if ((match_len - 4) >= 15) {
                size_t rem = (match_len - 4) - 15;
                while (rem >= 255) { out.push_back(255); rem -= 255; }
                out.push_back(static_cast<uint8_t>(rem));
            }

            ip += match_len;
            anchor = ip;
        } else {
            ip++;
        }
    }

    // Emit remaining literals
    if (anchor < src_len) {
        size_t lit_len = src_len - anchor;
        uint8_t token = static_cast<uint8_t>(std::min<size_t>(lit_len, 15) << 4);
        out.push_back(token);
        if (lit_len >= 15) {
            size_t rem = lit_len - 15;
            while (rem >= 255) { out.push_back(255); rem -= 255; }
            out.push_back(static_cast<uint8_t>(rem));
        }
        out.insert(out.end(), src + anchor, src + anchor + lit_len);
    }

    // If compressed size is larger than uncompressed, return raw
    if (out.size() >= src_len) {
        return {};
    }
    return out;
}

static void decompress_lz_block(const uint8_t* comp, size_t comp_len, uint8_t* dst, size_t expected_len) {
    size_t ip = 0;
    size_t op = 0;

    while (ip < comp_len && op < expected_len) {
        uint8_t token = comp[ip++];
        size_t lit_len = (token >> 4) & 0x0F;
        size_t match_len_code = token & 0x0F;

        if (lit_len == 15) {
            while (ip < comp_len) {
                uint8_t extra = comp[ip++];
                lit_len += extra;
                if (extra != 255) break;
            }
        }

        if (lit_len > 0) {
            if (op + lit_len > expected_len || ip + lit_len > comp_len) {
                throw std::runtime_error("ZstdArray: Corrupted compressed block (literal overflow)");
            }
            std::memcpy(dst + op, comp + ip, lit_len);
            op += lit_len;
            ip += lit_len;
        }

        if (op >= expected_len || ip >= comp_len) {
            break;
        }

        if (ip + 2 > comp_len) {
            throw std::runtime_error("ZstdArray: Unexpected EOF reading match offset");
        }
        uint16_t offset = static_cast<uint16_t>(comp[ip]) | (static_cast<uint16_t>(comp[ip + 1]) << 8);
        ip += 2;

        size_t match_len = match_len_code + 4;
        if (match_len_code == 15) {
            while (ip < comp_len) {
                uint8_t extra = comp[ip++];
                match_len += extra;
                if (extra != 255) break;
            }
        }

        if (offset == 0 || offset > op) {
            throw std::runtime_error("ZstdArray: Invalid backreference offset");
        }

        for (size_t k = 0; k < match_len && op < expected_len; ++k) {
            dst[op] = dst[op - offset];
            op++;
        }
    }
}

std::vector<uint8_t> ZstdArrayConnector::compress_to_buffer(const NDArray& arr,
                                                           int /*compression_level*/,
                                                           bool use_byte_shuffle) {
    size_t total_bytes = arr.nbytes();
    size_t num_elements = arr.size();
    size_t itemsize = arr.itemsize();

    // 1. Prepare buffer (optional byte-shuffle transpose)
    std::vector<uint8_t> stage_buf;
    const uint8_t* src_ptr = static_cast<const uint8_t*>(arr.raw_data());

    if (use_byte_shuffle && itemsize > 1 && num_elements > 0) {
        stage_buf.resize(total_bytes);
        byte_shuffle(src_ptr, stage_buf.data(), num_elements, itemsize);
        src_ptr = stage_buf.data();
    }

    // 2. Output buffer
    std::vector<uint8_t> out;
    out.reserve(sizeof(ZSTD_MAGIC) + 128 + total_bytes);

    // Magic
    out.insert(out.end(), ZSTD_MAGIC, ZSTD_MAGIC + 8);

    // Header: version (4), flags (4), block_size (4), dtype (4), ndim (4), shape (ndim * 8), uncomp_bytes (8), comp_bytes (8)
    uint32_t version = 1;
    uint32_t flags = use_byte_shuffle ? 1 : 0;
    uint32_t block_size = DEFAULT_BLOCK_SIZE;
    uint32_t dt = static_cast<uint32_t>(arr.dtype());
    uint32_t ndim = static_cast<uint32_t>(arr.ndim());

    auto append_val = [&out](const auto& val) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
        out.insert(out.end(), p, p + sizeof(val));
    };

    append_val(version);
    append_val(flags);
    append_val(block_size);
    append_val(dt);
    append_val(ndim);

    for (int64_t dim : arr.shape()) {
        uint64_t d = static_cast<uint64_t>(dim);
        append_val(d);
    }

    uint64_t uncomp_bytes = static_cast<uint64_t>(total_bytes);
    append_val(uncomp_bytes);

    size_t comp_bytes_pos = out.size();
    uint64_t comp_bytes_placeholder = 0;
    append_val(comp_bytes_placeholder);

    // 3. Compress blocks
    size_t offset = 0;
    while (offset < total_bytes) {
        size_t chunk_len = std::min<size_t>(block_size, total_bytes - offset);
        auto compressed_chunk = compress_lz_block(src_ptr + offset, chunk_len);

        uint32_t raw_len = static_cast<uint32_t>(chunk_len);
        uint32_t comp_len = 0;

        if (compressed_chunk.empty()) {
            // Store uncompressed
            comp_len = raw_len;
            append_val(raw_len);
            append_val(comp_len);
            out.insert(out.end(), src_ptr + offset, src_ptr + offset + chunk_len);
        } else {
            comp_len = static_cast<uint32_t>(compressed_chunk.size());
            append_val(raw_len);
            append_val(comp_len);
            out.insert(out.end(), compressed_chunk.begin(), compressed_chunk.end());
        }

        offset += chunk_len;
    }

    // Patch total compressed bytes
    uint64_t total_payload_bytes = static_cast<uint64_t>(out.size() - (comp_bytes_pos + 8));
    std::memcpy(&out[comp_bytes_pos], &total_payload_bytes, sizeof(total_payload_bytes));

    return out;
}

std::shared_ptr<NDArray> ZstdArrayConnector::decompress_from_buffer(const uint8_t* data, size_t size) {
    if (size < 8 + 20) {
        throw std::runtime_error("ZstdArray: Buffer too small to contain valid header");
    }

    if (std::memcmp(data, ZSTD_MAGIC, 8) != 0) {
        throw std::runtime_error("ZstdArray: Invalid ZSTD tensor archive magic");
    }

    size_t pos = 8;
    auto read_val = [&data, &pos, size](auto& val) {
        if (pos + sizeof(val) > size) throw std::runtime_error("ZstdArray: Unexpected EOF in header");
        std::memcpy(&val, data + pos, sizeof(val));
        pos += sizeof(val);
    };

    uint32_t version = 0, flags = 0, block_size = 0, dt = 0, ndim = 0;
    read_val(version);
    read_val(flags);
    read_val(block_size);
    read_val(dt);
    read_val(ndim);

    std::vector<int64_t> shape(ndim);
    for (uint32_t d = 0; d < ndim; ++d) {
        uint64_t dim = 0;
        read_val(dim);
        shape[d] = static_cast<int64_t>(dim);
    }

    uint64_t uncomp_bytes = 0;
    uint64_t comp_bytes = 0;
    read_val(uncomp_bytes);
    read_val(comp_bytes);

    DataType dtype = static_cast<DataType>(dt);
    bool use_byte_shuffle = (flags & 1) != 0;

    auto arr = NDArray::create(shape, dtype);
    uint8_t* target_ptr = static_cast<uint8_t*>(arr->raw_data());

    std::vector<uint8_t> intermediate;
    uint8_t* decode_dst = target_ptr;
    if (use_byte_shuffle && arr->itemsize() > 1) {
        intermediate.resize(uncomp_bytes);
        decode_dst = intermediate.data();
    }

    size_t bytes_decompressed = 0;
    while (bytes_decompressed < uncomp_bytes && pos < size) {
        uint32_t raw_len = 0;
        uint32_t comp_len = 0;
        read_val(raw_len);
        read_val(comp_len);

        if (pos + comp_len > size) {
            throw std::runtime_error("ZstdArray: Block compressed payload truncated");
        }

        if (comp_len == raw_len) {
            // Uncompressed block
            std::memcpy(decode_dst + bytes_decompressed, data + pos, raw_len);
        } else {
            // LZ block
            decompress_lz_block(data + pos, comp_len, decode_dst + bytes_decompressed, raw_len);
        }

        pos += comp_len;
        bytes_decompressed += raw_len;
    }

    // Apply inverse byte-shuffle transpose if needed
    if (use_byte_shuffle && arr->itemsize() > 1 && arr->size() > 0) {
        byte_unshuffle(decode_dst, target_ptr, arr->size(), arr->itemsize());
    }

    return arr;
}

void ZstdArrayConnector::save_zstd(const std::string& filepath,
                                   const NDArray& arr,
                                   int compression_level,
                                   bool use_byte_shuffle) {
    auto buf = compress_to_buffer(arr, compression_level, use_byte_shuffle);
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("ZstdArray: Failed to open file for writing: " + filepath);
    }
    out.write(reinterpret_cast<const char*>(buf.data()), buf.size());
}

std::shared_ptr<NDArray> ZstdArrayConnector::load_zstd(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("ZstdArray: Failed to open file: " + filepath);
    }
    size_t size = in.tellg();
    in.seekg(0);

    std::vector<uint8_t> buf(size);
    in.read(reinterpret_cast<char*>(buf.data()), size);
    return decompress_from_buffer(buf.data(), size);
}

ZstdHeaderInfo ZstdArrayConnector::inspect_zstd(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("ZstdArray: Failed to open file: " + filepath);
    }

    uint8_t sig[8];
    in.read(reinterpret_cast<char*>(sig), 8);
    if (std::memcmp(sig, ZSTD_MAGIC, 8) != 0) {
        throw std::runtime_error("ZstdArray: Invalid ZSTD tensor archive magic in " + filepath);
    }

    uint32_t version = 0, flags = 0, block_size = 0, dt = 0, ndim = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&flags), sizeof(flags));
    in.read(reinterpret_cast<char*>(&block_size), sizeof(block_size));
    in.read(reinterpret_cast<char*>(&dt), sizeof(dt));
    in.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));

    ZstdHeaderInfo info;
    info.shape.resize(ndim);
    for (uint32_t d = 0; d < ndim; ++d) {
        uint64_t dim = 0;
        in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
        info.shape[d] = static_cast<int64_t>(dim);
    }

    in.read(reinterpret_cast<char*>(&info.uncompressed_bytes), sizeof(info.uncompressed_bytes));
    in.read(reinterpret_cast<char*>(&info.compressed_bytes), sizeof(info.compressed_bytes));
    info.dtype = static_cast<DataType>(dt);
    info.byte_shuffled = (flags & 1) != 0;
    info.block_size = block_size;

    return info;
}

} // namespace storage
} // namespace openkl

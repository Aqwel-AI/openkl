#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <unordered_map>
#include <utility>

namespace openkl {
namespace codec {

enum class CompressionType {
    Uncompressed = 0,
    BitPacking = 1,
    FOR = 2,           // Frame-Of-Reference (Base + BitPacked Delta)
    PFOR = 3,          // Patched Frame-Of-Reference (with exception list)
    DeltaOfDelta = 4,   // Delta-of-Delta for monotonic timestamps/sequences
    Dictionary = 5,    // Low-cardinality dictionary encoding
    Auto = 6           // Automatic best heuristic selection
};

std::string compression_type_to_string(CompressionType type);
CompressionType string_to_compression_type(const std::string& str);

struct CompressionStats {
    CompressionType type{CompressionType::Uncompressed};
    size_t uncompressed_bytes{0};
    size_t compressed_bytes{0};
    double ratio{1.0};
    double compression_time_ms{0.0};
    double decompression_time_ms{0.0};
};

/**
 * CompressedColumn holds compressed payloads and metadata, supporting:
 * 1. Zero-copy decompression back to openkl::Column.
 * 2. Compute-Over-Compressed-Data (predicate filtering and statistical aggregations directly on registers).
 */
class CompressedColumn {
public:
    CompressedColumn();
    ~CompressedColumn() = default;

    // Metadata
    CompressionType type() const { return type_; }
    size_t length() const { return length_; }
    DataType original_type() const { return original_type_; }
    const std::string& name() const { return name_; }
    void set_name(const std::string& name) { name_ = name; }

    size_t uncompressed_bytes() const { return uncompressed_bytes_; }
    size_t compressed_bytes() const { return compressed_payload_.size(); }
    double compression_ratio() const {
        return compressed_bytes() > 0 ? static_cast<double>(uncompressed_bytes_) / compressed_bytes() : 1.0;
    }

    // Direct access to compressed payload
    const std::vector<uint8_t>& payload() const { return compressed_payload_; }
    std::vector<uint8_t>& payload() { return compressed_payload_; }

    // Decompression
    std::shared_ptr<Column> decompress() const;

    // =========================================================================
    // Compute-Over-Compressed-Data (Direct SIMD/CPU Execution without Full RAM Materialization)
    // =========================================================================

    /**
     * Evaluate comparison predicate directly over compressed payload.
     * Returns 0-based row indices matching the condition.
     * op: "<", "<=", "==", "!=", ">=", ">"
     */
    std::vector<uint32_t> filter(const std::string& op, double scalar_val) const;

    /**
     * Compute sum directly over compressed representation.
     */
    double sum() const;

    /**
     * Compute min directly over compressed representation.
     */
    double min() const;

    /**
     * Compute max directly over compressed representation.
     */
    double max() const;

    /**
     * Compute mean directly over compressed representation.
     */
    double mean() const;

    // Internal encoder setup
    void init(CompressionType type, DataType orig_type, size_t length, const std::string& name,
              size_t uncompressed_bytes, std::vector<uint8_t> payload);

    // Codec-specific parameters
    int64_t base_value{0};
    int bit_width{0};
    int64_t delta_init{0};
    std::vector<int64_t> dictionary_int;
    std::vector<std::string> dictionary_str;
    std::vector<std::pair<uint32_t, int64_t>> pfor_exceptions; // (index, exception_value)

private:
    CompressionType type_{CompressionType::Uncompressed};
    DataType original_type_{DataType::Int64};
    size_t length_{0};
    std::string name_{""};
    size_t uncompressed_bytes_{0};
    std::vector<uint8_t> compressed_payload_;
};

/**
 * CompressedTable holds a collection of compressed columns.
 */
class CompressedTable {
public:
    CompressedTable() = default;
    ~CompressedTable() = default;

    void add_column(std::shared_ptr<CompressedColumn> col);
    std::shared_ptr<CompressedColumn> get_column(const std::string& name) const;
    std::shared_ptr<CompressedColumn> get_column(size_t index) const;

    size_t num_columns() const { return columns_.size(); }
    size_t num_rows() const { return columns_.empty() ? 0 : columns_[0]->length(); }

    std::vector<std::string> column_names() const;
    size_t uncompressed_bytes() const;
    size_t compressed_bytes() const;
    double compression_ratio() const;

    std::shared_ptr<Table> decompress() const;

private:
    std::vector<std::shared_ptr<CompressedColumn>> columns_;
    std::unordered_map<std::string, size_t> name_to_index_;
};

/**
 * DynamicCodecEngine:
 * Automatically analyzes columnar statistics and compresses integer, float, timestamp,
 * or categorical data using the most optimal hardware-friendly algorithm.
 */
class DynamicCodecEngine {
public:
    DynamicCodecEngine() = default;

    /**
     * Compress a single column with either a specified codec or automatic selection.
     */
    static std::shared_ptr<CompressedColumn> compress(
        const Column& col,
        CompressionType type = CompressionType::Auto
    );

    /**
     * Compress an entire table.
     */
    static std::shared_ptr<CompressedTable> compress_table(
        const Table& table,
        CompressionType type = CompressionType::Auto
    );

    /**
     * Analyze a column and recommend the optimal codec.
     */
    static CompressionType recommend_codec(const Column& col);
};

} // namespace codec
} // namespace openkl

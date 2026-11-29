#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <mutex>
#include <future>
#include <chrono>

namespace openkl {
namespace cloud {

// ==============================================================================
// Object Store URI
// ==============================================================================
struct ObjectStoreURI {
    std::string scheme; // "s3", "gs", "gcs", "https", "mock"
    std::string bucket;
    std::string key;
    std::string raw_uri;

    static ObjectStoreURI parse(const std::string& uri_str);
    std::string to_string() const;
};

// ==============================================================================
// Byte Range Specification & Coalescing
// ==============================================================================
struct ByteRange {
    uint64_t offset = 0;
    uint64_t length = 0;

    uint64_t end() const noexcept { return offset + length; }
    bool empty() const noexcept { return length == 0; }

    bool overlaps_or_adjacent(const ByteRange& other, uint64_t max_gap = 65536) const noexcept {
        uint64_t min_off = std::min(offset, other.offset);
        uint64_t max_end = std::max(end(), other.end());
        return (max_end - min_off) <= (length + other.length + max_gap);
    }
};

// Coalesce overlapping or adjacent ranges within max_gap bytes to reduce HTTP/2 roundtrips
std::vector<ByteRange> coalesce_ranges(const std::vector<ByteRange>& ranges, uint64_t max_gap = 65536);

// ==============================================================================
// Cloud I/O Performance Telemetry
// ==============================================================================
struct CloudReadStats {
    uint64_t total_requests = 0;
    uint64_t total_bytes_downloaded = 0;
    uint64_t ranges_requested = 0;
    uint64_t ranges_coalesced = 0;
    uint64_t disk_writes_bypassed_bytes = 0;
    double total_time_ms = 0.0;
    double throughput_mb_per_sec = 0.0;
};

// ==============================================================================
// Cloud Storage Client Interface
// ==============================================================================
class CloudStorageClient {
public:
    virtual ~CloudStorageClient() = default;

    virtual uint64_t get_object_size(const ObjectStoreURI& uri) = 0;
    virtual std::shared_ptr<Buffer> read_range(const ObjectStoreURI& uri, const ByteRange& range) = 0;
    virtual std::vector<std::shared_ptr<Buffer>> read_ranges_async(
        const ObjectStoreURI& uri,
        const std::vector<ByteRange>& ranges) = 0;
};

// ==============================================================================
// Multi-Part Asynchronous Range Reader
// ==============================================================================
class MultiPartRangeReader {
public:
    explicit MultiPartRangeReader(
        std::shared_ptr<CloudStorageClient> client,
        size_t concurrency = 8,
        uint64_t coalesce_gap = 65536
    );
    ~MultiPartRangeReader() = default;

    std::shared_ptr<Buffer> read_range(const ObjectStoreURI& uri, const ByteRange& range);
    std::vector<std::shared_ptr<Buffer>> read_ranges(const ObjectStoreURI& uri, const std::vector<ByteRange>& ranges);

    // Direct cloud Parquet projection reader: inspects footer and downloads only projected columns
    std::shared_ptr<Table> read_parquet_cloud(
        const ObjectStoreURI& uri,
        const std::vector<std::string>& projection_columns = {}
    );

    CloudReadStats get_stats() const;
    void reset_stats();

    size_t concurrency() const noexcept { return concurrency_; }
    uint64_t coalesce_gap() const noexcept { return coalesce_gap_; }

private:
    std::shared_ptr<CloudStorageClient> client_;
    size_t concurrency_;
    uint64_t coalesce_gap_;
    mutable std::mutex mutex_;
    CloudReadStats stats_;
};

// ==============================================================================
// In-Memory Cloud Storage Mock & Registry for Testing
// ==============================================================================
class MockCloudStorage : public CloudStorageClient {
public:
    static MockCloudStorage& instance();

    void put_object(const std::string& uri_str, const uint8_t* data, size_t size);
    void put_table(const std::string& uri_str, std::shared_ptr<Table> table);

    uint64_t get_object_size(const ObjectStoreURI& uri) override;
    std::shared_ptr<Buffer> read_range(const ObjectStoreURI& uri, const ByteRange& range) override;
    std::vector<std::shared_ptr<Buffer>> read_ranges_async(
        const ObjectStoreURI& uri,
        const std::vector<ByteRange>& ranges
    ) override;

    std::shared_ptr<Table> get_table(const std::string& uri_str);
    void clear();

private:
    std::mutex mutex_;
    std::unordered_map<std::string, std::vector<uint8_t>> objects_;
    std::unordered_map<std::string, std::shared_ptr<Table>> mock_tables_;
};

} // namespace cloud
} // namespace openkl

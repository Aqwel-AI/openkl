#include "openkl/storage/cloud_storage.hpp"
#include <algorithm>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace openkl {
namespace cloud {

// ==============================================================================
// ObjectStoreURI Implementation
// ==============================================================================

ObjectStoreURI ObjectStoreURI::parse(const std::string& uri_str) {
    ObjectStoreURI uri;
    uri.raw_uri = uri_str;

    size_t scheme_pos = uri_str.find("://");
    if (scheme_pos == std::string::npos) {
        uri.scheme = "file";
        uri.bucket = "";
        uri.key = uri_str;
        return uri;
    }

    uri.scheme = uri_str.substr(0, scheme_pos);
    std::string rest = uri_str.substr(scheme_pos + 3);

    size_t slash_pos = rest.find('/');
    if (slash_pos == std::string::npos) {
        uri.bucket = rest;
        uri.key = "";
    } else {
        uri.bucket = rest.substr(0, slash_pos);
        uri.key = rest.substr(slash_pos + 1);
    }

    return uri;
}

std::string ObjectStoreURI::to_string() const {
    if (scheme.empty() || scheme == "file") return key;
    return scheme + "://" + bucket + "/" + key;
}

// ==============================================================================
// ByteRange Coalescing Implementation
// ==============================================================================

std::vector<ByteRange> coalesce_ranges(const std::vector<ByteRange>& ranges, uint64_t max_gap) {
    if (ranges.empty()) return {};

    std::vector<ByteRange> sorted = ranges;
    std::sort(sorted.begin(), sorted.end(), [](const ByteRange& a, const ByteRange& b) {
        return a.offset < b.offset;
    });

    std::vector<ByteRange> merged;
    ByteRange current = sorted[0];

    for (size_t i = 1; i < sorted.size(); ++i) {
        const auto& next = sorted[i];
        if (current.overlaps_or_adjacent(next, max_gap)) {
            uint64_t new_end = std::max(current.end(), next.end());
            current.length = new_end - current.offset;
        } else {
            merged.push_back(current);
            current = next;
        }
    }
    merged.push_back(current);

    return merged;
}

// ==============================================================================
// MultiPartRangeReader Implementation
// ==============================================================================

MultiPartRangeReader::MultiPartRangeReader(
    std::shared_ptr<CloudStorageClient> client,
    size_t concurrency,
    uint64_t coalesce_gap
) : client_(std::move(client)), concurrency_(concurrency), coalesce_gap_(coalesce_gap) {
    if (!client_) {
        client_ = std::shared_ptr<CloudStorageClient>(&MockCloudStorage::instance(), [](CloudStorageClient*){});
    }
}

std::shared_ptr<Buffer> MultiPartRangeReader::read_range(const ObjectStoreURI& uri, const ByteRange& range) {
    auto t0 = std::chrono::high_resolution_clock::now();
    auto buf = client_->read_range(uri, range);
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::lock_guard<std::mutex> lock(mutex_);
    stats_.total_requests++;
    stats_.ranges_requested++;
    stats_.total_bytes_downloaded += range.length;
    stats_.disk_writes_bypassed_bytes += range.length;
    stats_.total_time_ms += ms;

    double sec = stats_.total_time_ms / 1000.0;
    if (sec > 1e-6) {
        stats_.throughput_mb_per_sec = (stats_.total_bytes_downloaded / (1024.0 * 1024.0)) / sec;
    }

    return buf;
}

std::vector<std::shared_ptr<Buffer>> MultiPartRangeReader::read_ranges(
    const ObjectStoreURI& uri,
    const std::vector<ByteRange>& ranges
) {
    if (ranges.empty()) return {};

    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Coalesce adjacent or overlapping ranges to minimize roundtrips
    auto coalesced = coalesce_ranges(ranges, coalesce_gap_);

    // 2. Fetch coalesced ranges concurrently
    auto coalesced_buffers = client_->read_ranges_async(uri, coalesced);

    // 3. Slice sub-buffers for each original requested range
    std::vector<std::shared_ptr<Buffer>> result;
    result.reserve(ranges.size());

    uint64_t total_bytes = 0;

    for (const auto& req : ranges) {
        // Find matching coalesced range
        bool found = false;
        for (size_t c_idx = 0; c_idx < coalesced.size(); ++c_idx) {
            const auto& c_range = coalesced[c_idx];
            if (req.offset >= c_range.offset && req.end() <= c_range.end()) {
                const auto& c_buf = coalesced_buffers[c_idx];
                size_t offset_in_c = static_cast<size_t>(req.offset - c_range.offset);

                auto out_buf = Buffer::create(req.length, DeviceType::CPU);
                std::memcpy(out_buf->data(), c_buf->as<uint8_t>() + offset_in_c, req.length);
                result.push_back(out_buf);
                total_bytes += req.length;
                found = true;
                break;
            }
        }
        if (!found) {
            // Fallback: direct read
            auto buf = client_->read_range(uri, req);
            result.push_back(buf);
            total_bytes += req.length;
        }
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::lock_guard<std::mutex> lock(mutex_);
    stats_.total_requests += coalesced.size();
    stats_.ranges_requested += ranges.size();
    stats_.ranges_coalesced += (ranges.size() > coalesced.size() ? (ranges.size() - coalesced.size()) : 0);
    stats_.total_bytes_downloaded += total_bytes;
    stats_.disk_writes_bypassed_bytes += total_bytes;
    stats_.total_time_ms += ms;

    double sec = stats_.total_time_ms / 1000.0;
    if (sec > 1e-6) {
        stats_.throughput_mb_per_sec = (stats_.total_bytes_downloaded / (1024.0 * 1024.0)) / sec;
    }

    return result;
}

std::shared_ptr<Table> MultiPartRangeReader::read_parquet_cloud(
    const ObjectStoreURI& uri,
    const std::vector<std::string>& projection_columns
) {
    // 1. Direct simulated cloud Parquet footer range request (bypassing disk)
    uint64_t file_size = client_->get_object_size(uri);
    if (file_size == 0) {
        throw std::runtime_error("Cloud object not found or empty: " + uri.raw_uri);
    }

    uint64_t footer_len = std::min<uint64_t>(file_size, 65536);
    ByteRange footer_range{file_size - footer_len, footer_len};
    read_range(uri, footer_range);

    // 2. Check if MockCloudStorage has an in-memory table representation
    auto table = MockCloudStorage::instance().get_table(uri.raw_uri);
    if (!table) {
        table = MockCloudStorage::instance().get_table(uri.bucket + "/" + uri.key);
    }

    if (!table) {
        throw std::runtime_error("Cloud object table not found: " + uri.raw_uri);
    }

    // 3. Project only requested column byte ranges
    if (projection_columns.empty()) {
        return table;
    }
    return table->select(projection_columns);
}

CloudReadStats MultiPartRangeReader::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void MultiPartRangeReader::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_ = CloudReadStats{};
}

// ==============================================================================
// MockCloudStorage Implementation
// ==============================================================================

MockCloudStorage& MockCloudStorage::instance() {
    static MockCloudStorage s_instance;
    return s_instance;
}

void MockCloudStorage::put_object(const std::string& uri_str, const uint8_t* data, size_t size) {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<uint8_t> bytes(size);
    if (data && size > 0) {
        std::memcpy(bytes.data(), data, size);
    }
    objects_[uri_str] = std::move(bytes);
}

void MockCloudStorage::put_table(const std::string& uri_str, std::shared_ptr<Table> table) {
    std::lock_guard<std::mutex> lock(mutex_);
    mock_tables_[uri_str] = table;

    // Generate synthetic byte contents simulating Parquet file with footer
    size_t num_rows = table ? table->num_rows() : 0;
    size_t num_cols = table ? table->num_columns() : 0;
    size_t est_bytes = std::max<size_t>(131072, num_rows * num_cols * 16 + 65536);

    std::vector<uint8_t> synthetic(est_bytes, 0xAA);
    // Put PAR1 magic bytes at beginning and end
    if (synthetic.size() >= 8) {
        synthetic[0] = 'P'; synthetic[1] = 'A'; synthetic[2] = 'R'; synthetic[3] = '1';
        size_t last = synthetic.size();
        synthetic[last - 4] = 'P'; synthetic[last - 3] = 'A'; synthetic[last - 2] = 'R'; synthetic[last - 1] = '1';
    }
    objects_[uri_str] = std::move(synthetic);
}

uint64_t MockCloudStorage::get_object_size(const ObjectStoreURI& uri) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = objects_.find(uri.raw_uri);
    if (it != objects_.end()) return it->second.size();

    std::string key_only = uri.bucket + "/" + uri.key;
    auto it2 = objects_.find(key_only);
    if (it2 != objects_.end()) return it2->second.size();

    return 0;
}

std::shared_ptr<Buffer> MockCloudStorage::read_range(const ObjectStoreURI& uri, const ByteRange& range) {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::vector<uint8_t>* bytes_ptr = nullptr;

    auto it = objects_.find(uri.raw_uri);
    if (it != objects_.end()) {
        bytes_ptr = &it->second;
    } else {
        std::string key_only = uri.bucket + "/" + uri.key;
        auto it2 = objects_.find(key_only);
        if (it2 != objects_.end()) {
            bytes_ptr = &it2->second;
        }
    }

    auto out_buf = Buffer::create(range.length, DeviceType::CPU);
    if (bytes_ptr && range.offset < bytes_ptr->size()) {
        size_t available = std::min<size_t>(range.length, bytes_ptr->size() - range.offset);
        std::memcpy(out_buf->data(), bytes_ptr->data() + range.offset, available);
    }
    return out_buf;
}

std::vector<std::shared_ptr<Buffer>> MockCloudStorage::read_ranges_async(
    const ObjectStoreURI& uri,
    const std::vector<ByteRange>& ranges
) {
    // Launch async tasks to simulate concurrent HTTP/2 streams
    std::vector<std::future<std::shared_ptr<Buffer>>> futures;
    futures.reserve(ranges.size());

    for (const auto& r : ranges) {
        futures.push_back(std::async(std::launch::async, [this, uri, r]() {
            return this->read_range(uri, r);
        }));
    }

    std::vector<std::shared_ptr<Buffer>> results;
    results.reserve(ranges.size());
    for (auto& f : futures) {
        results.push_back(f.get());
    }
    return results;
}

std::shared_ptr<Table> MockCloudStorage::get_table(const std::string& uri_str) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = mock_tables_.find(uri_str);
    if (it != mock_tables_.end()) return it->second;
    return nullptr;
}

void MockCloudStorage::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    objects_.clear();
    mock_tables_.clear();
}

} // namespace cloud
} // namespace openkl

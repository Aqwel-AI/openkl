#include "openkl/storage/cloud_tensor.hpp"
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <chrono>

namespace openkl {
namespace storage {

static const uint8_t CLOUD_TENSOR_MAGIC[8] = { 'K', 'N', 'P', 'C', 'L', 'O', 'U', 'D' };
static const size_t CLOUD_HEADER_SIZE = 256;

static cloud::CloudReadStats g_cloud_stats;

cloud::CloudReadStats CloudTensorIO::get_last_stats() {
    return g_cloud_stats;
}

void CloudTensorIO::reset_stats() {
    g_cloud_stats = cloud::CloudReadStats{};
}

static std::shared_ptr<cloud::CloudStorageClient> get_client_for_uri(const cloud::ObjectStoreURI& uri) {
    // Default to MockCloudStorage instance for testing and in-memory mock protocols
    return std::shared_ptr<cloud::CloudStorageClient>(&cloud::MockCloudStorage::instance(), [](auto*){});
}

void CloudTensorIO::upload_tensor(const std::string& uri_str,
                                 const NDArray& arr,
                                 size_t chunk_size) {
    (void)chunk_size;
    auto uri = cloud::ObjectStoreURI::parse(uri_str);

    size_t payload_bytes = arr.nbytes();
    size_t total_size = CLOUD_HEADER_SIZE + payload_bytes;

    std::vector<uint8_t> buffer(total_size, 0);

    // 1. Magic
    std::memcpy(buffer.data(), CLOUD_TENSOR_MAGIC, 8);

    // 2. Version
    uint32_t version = 1;
    std::memcpy(buffer.data() + 8, &version, sizeof(version));

    // 3. Dtype
    uint32_t dt = static_cast<uint32_t>(arr.dtype());
    std::memcpy(buffer.data() + 12, &dt, sizeof(dt));

    // 4. Ndim
    uint32_t ndim = static_cast<uint32_t>(arr.ndim());
    std::memcpy(buffer.data() + 16, &ndim, sizeof(ndim));

    // 5. Shape (up to 8 dimensions)
    size_t shape_offset = 24;
    for (size_t i = 0; i < arr.shape().size() && i < 8; ++i) {
        uint64_t dim = static_cast<uint64_t>(arr.shape()[i]);
        std::memcpy(buffer.data() + shape_offset + i * 8, &dim, sizeof(dim));
    }

    // 6. Data offset and total bytes
    uint64_t data_offset = CLOUD_HEADER_SIZE;
    uint64_t total_bytes_u64 = payload_bytes;
    std::memcpy(buffer.data() + 88, &data_offset, sizeof(data_offset));
    std::memcpy(buffer.data() + 96, &total_bytes_u64, sizeof(total_bytes_u64));

    // 7. Payload
    if (payload_bytes > 0 && arr.raw_data() != nullptr) {
        std::memcpy(buffer.data() + CLOUD_HEADER_SIZE, arr.raw_data(), payload_bytes);
    }

    if (uri.scheme == "file") {
        std::ofstream out(uri.key, std::ios::binary);
        if (!out.is_open()) {
            throw std::runtime_error("CloudTensorIO: Failed to open local file for upload: " + uri.key);
        }
        out.write(reinterpret_cast<const char*>(buffer.data()), buffer.size());
    } else {
        cloud::MockCloudStorage::instance().put_object(uri_str, buffer.data(), buffer.size());
    }
}

CloudTensorMetadata CloudTensorIO::inspect_tensor(const std::string& uri_str) {
    auto uri = cloud::ObjectStoreURI::parse(uri_str);
    std::shared_ptr<Buffer> header_buf;

    auto start_time = std::chrono::high_resolution_clock::now();

    if (uri.scheme == "file") {
        std::ifstream in(uri.key, std::ios::binary);
        if (!in.is_open()) {
            throw std::runtime_error("CloudTensorIO: File not found: " + uri.key);
        }
        header_buf = Buffer::create(CLOUD_HEADER_SIZE, DeviceType::CPU);
        in.read(static_cast<char*>(header_buf->data()), CLOUD_HEADER_SIZE);
    } else {
        auto client = get_client_for_uri(uri);
        header_buf = client->read_range(uri, { 0, CLOUD_HEADER_SIZE });
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    g_cloud_stats.total_requests++;
    g_cloud_stats.ranges_requested++;
    g_cloud_stats.total_bytes_downloaded += CLOUD_HEADER_SIZE;
    g_cloud_stats.total_time_ms += duration_ms;

    const uint8_t* hdr = static_cast<const uint8_t*>(header_buf->data());
    if (std::memcmp(hdr, CLOUD_TENSOR_MAGIC, 8) != 0) {
        throw std::runtime_error("CloudTensorIO: Invalid cloud tensor signature at: " + uri_str);
    }

    uint32_t dt = 0, ndim = 0;
    std::memcpy(&dt, hdr + 12, sizeof(dt));
    std::memcpy(&ndim, hdr + 16, sizeof(ndim));

    CloudTensorMetadata meta;
    meta.dtype = static_cast<DataType>(dt);
    meta.shape.resize(ndim);

    size_t shape_offset = 24;
    for (uint32_t i = 0; i < ndim && i < 8; ++i) {
        uint64_t dim = 0;
        std::memcpy(&dim, hdr + shape_offset + i * 8, sizeof(dim));
        meta.shape[i] = static_cast<int64_t>(dim);
    }

    std::memcpy(&meta.data_offset, hdr + 88, sizeof(meta.data_offset));
    std::memcpy(&meta.total_bytes, hdr + 96, sizeof(meta.total_bytes));

    return meta;
}

std::shared_ptr<NDArray> CloudTensorIO::download_tensor(const std::string& uri_str) {
    auto meta = inspect_tensor(uri_str);
    auto uri = cloud::ObjectStoreURI::parse(uri_str);

    auto start_time = std::chrono::high_resolution_clock::now();
    std::shared_ptr<Buffer> data_buf;

    if (uri.scheme == "file") {
        std::ifstream in(uri.key, std::ios::binary);
        if (!in.is_open()) {
            throw std::runtime_error("CloudTensorIO: File not found: " + uri.key);
        }
        in.seekg(meta.data_offset);
        data_buf = Buffer::create(meta.total_bytes, DeviceType::CPU);
        in.read(static_cast<char*>(data_buf->data()), meta.total_bytes);
    } else {
        auto client = get_client_for_uri(uri);
        data_buf = client->read_range(uri, { meta.data_offset, meta.total_bytes });
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    g_cloud_stats.total_requests++;
    g_cloud_stats.ranges_requested++;
    g_cloud_stats.total_bytes_downloaded += meta.total_bytes;
    g_cloud_stats.total_time_ms += duration_ms;
    if (duration_ms > 0) {
        g_cloud_stats.throughput_mb_per_sec = (g_cloud_stats.total_bytes_downloaded / (1024.0 * 1024.0)) / (g_cloud_stats.total_time_ms / 1000.0);
    }

    return NDArray::from_raw_data(data_buf->data(), meta.shape, meta.dtype, DeviceType::CPU, true);
}

std::shared_ptr<NDArray> CloudTensorIO::download_tensor_slice(const std::string& uri_str,
                                                            int64_t row_start,
                                                            int64_t row_end) {
    // 1. Inspect header via single range request
    auto meta = inspect_tensor(uri_str);

    if (meta.shape.empty()) {
        throw std::runtime_error("CloudTensorIO: Cannot slice 0-dimensional tensor at: " + uri_str);
    }

    int64_t total_rows = meta.shape[0];
    if (row_start < 0) row_start += total_rows;
    if (row_end < 0) row_end += total_rows;
    row_start = std::max<int64_t>(0, std::min(row_start, total_rows));
    row_end = std::max<int64_t>(row_start, std::min(row_end, total_rows));

    int64_t num_sliced_rows = row_end - row_start;
    std::vector<int64_t> slice_shape = meta.shape;
    slice_shape[0] = num_sliced_rows;

    int64_t row_elements = 1;
    for (size_t i = 1; i < meta.shape.size(); ++i) {
        row_elements *= meta.shape[i];
    }
    size_t itemsize = data_type_size(meta.dtype);
    size_t row_bytes = row_elements * itemsize;
    size_t slice_bytes = num_sliced_rows * row_bytes;
    uint64_t slice_offset = meta.data_offset + static_cast<uint64_t>(row_start * row_bytes);

    auto start_time = std::chrono::high_resolution_clock::now();
    std::shared_ptr<Buffer> slice_buf;

    auto uri = cloud::ObjectStoreURI::parse(uri_str);
    if (uri.scheme == "file") {
        std::ifstream in(uri.key, std::ios::binary);
        if (!in.is_open()) {
            throw std::runtime_error("CloudTensorIO: File not found: " + uri.key);
        }
        in.seekg(slice_offset);
        slice_buf = Buffer::create(slice_bytes, DeviceType::CPU);
        in.read(static_cast<char*>(slice_buf->data()), slice_bytes);
    } else {
        auto client = get_client_for_uri(uri);
        // Only download the exact byte range requested for the hyperslab
        slice_buf = client->read_range(uri, { slice_offset, slice_bytes });
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double duration_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    g_cloud_stats.total_requests++;
    g_cloud_stats.ranges_requested++;
    g_cloud_stats.total_bytes_downloaded += slice_bytes;
    g_cloud_stats.total_time_ms += duration_ms;
    if (duration_ms > 0) {
        g_cloud_stats.throughput_mb_per_sec = (g_cloud_stats.total_bytes_downloaded / (1024.0 * 1024.0)) / (g_cloud_stats.total_time_ms / 1000.0);
    }

    return NDArray::from_raw_data(slice_buf->data(), slice_shape, meta.dtype, DeviceType::CPU, true);
}

} // namespace storage
} // namespace openkl

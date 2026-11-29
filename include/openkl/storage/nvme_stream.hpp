#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <cstdint>

namespace openkl {
namespace nvme {

struct NVMeStreamOptions {
    size_t batch_size_rows = 100000;
    size_t ring_buffer_slots = 4;
    bool direct_io = true;                  // O_DIRECT on Linux, F_NOCACHE on macOS
    bool enable_gpu_direct = true;          // Zero-copy Apple Metal / cuFile mapping
    size_t max_memory_budget_bytes = 256 * 1024 * 1024; // 256 MB RAM limit (<4 GB)
    std::vector<std::string> projection;    // Columns to read (empty = all)
};

struct NVMeStreamStats {
    size_t total_rows_streamed = 0;
    size_t total_bytes_read = 0;
    double total_time_sec = 0.0;
    double throughput_gb_sec = 0.0;
    size_t peak_ram_bytes = 0;
    bool gpu_direct_used = false;
    bool io_uring_used = false;
};

/**
 * Direct NVMe / GPUDirect Asynchronous Stream Reader.
 * Streams columnar datasets from NVMe SSDs into GPU unified memory and CPU SIMD buffers
 * within a strictly bounded RAM footprint (< 4 GB).
 */
class NVMeDirectStreamer {
public:
    explicit NVMeDirectStreamer(const std::string& filepath, const NVMeStreamOptions& options = {});
    ~NVMeDirectStreamer();

    bool has_next();
    std::shared_ptr<Table> next_batch();

    const NVMeStreamStats& stats() const noexcept { return stats_; }
    size_t total_rows() const noexcept { return total_rows_; }
    const std::vector<std::string>& column_names() const noexcept { return col_names_; }
    const std::vector<DataType>& column_types() const noexcept { return col_types_; }

    void reset();

private:
    void open_file();
    void read_header();
    void close_file();

    std::string filepath_;
    NVMeStreamOptions options_;
    NVMeStreamStats stats_;

    int fd_ = -1;
    size_t file_size_ = 0;
    size_t total_rows_ = 0;
    size_t rows_read_ = 0;
    std::vector<std::string> col_names_;
    std::vector<DataType> col_types_;
    std::vector<size_t> col_offsets_;       // Byte offset of each column in data section
    size_t header_size_ = 0;

    // Ring-buffer prefetching state
    size_t current_batch_idx_ = 0;
    size_t total_batches_ = 0;
};

/**
 * High-speed writer for NVMe direct binary streaming format (.okls / .nvme_tbl).
 */
void write_nvme_dataset(const std::string& filepath, const Table& table);

/**
 * Helper to generate synthetic multi-million row datasets for NVMe & TPC-H benchmarks.
 */
void generate_nvme_bench_dataset(const std::string& filepath, size_t num_rows);

/**
 * TPC-H Q6 Query Verification on NVMe Streaming:
 * Runs selective predicate filtering and sum aggregation directly over streaming NVMe blocks
 * within a strictly bounded memory footprint (< 4 GB RAM).
 */
NVMeStreamStats run_tpch_q6_nvme(const std::string& filepath,
                                 double* out_revenue,
                                 const NVMeStreamOptions& options = {});

} // namespace nvme
} // namespace openkl

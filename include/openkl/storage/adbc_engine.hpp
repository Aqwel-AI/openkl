#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>

namespace openkl {
namespace adbc {

enum class AdbcDriverType {
    Memory,
    SQLite,
    DuckDB,
    PostgreSQL
};

enum class AdbcIngestMode {
    Create,
    Append,
    Replace
};

inline std::string driver_type_to_string(AdbcDriverType driver) {
    switch (driver) {
        case AdbcDriverType::Memory:     return "memory";
        case AdbcDriverType::SQLite:     return "sqlite";
        case AdbcDriverType::DuckDB:     return "duckdb";
        case AdbcDriverType::PostgreSQL: return "postgresql";
    }
    return "unknown";
}

inline AdbcDriverType string_to_driver_type(const std::string& str) {
    if (str == "sqlite" || str.rfind("sqlite:", 0) == 0 || str.rfind("sqlite3:", 0) == 0) return AdbcDriverType::SQLite;
    if (str == "duckdb" || str.rfind("duckdb:", 0) == 0) return AdbcDriverType::DuckDB;
    if (str == "postgres" || str == "postgresql" || str.rfind("postgres:", 0) == 0 || str.rfind("postgresql:", 0) == 0) return AdbcDriverType::PostgreSQL;
    return AdbcDriverType::Memory;
}

inline std::string ingest_mode_to_string(AdbcIngestMode mode) {
    switch (mode) {
        case AdbcIngestMode::Create:  return "create";
        case AdbcIngestMode::Append:  return "append";
        case AdbcIngestMode::Replace: return "replace";
    }
    return "create";
}

inline AdbcIngestMode string_to_ingest_mode(const std::string& str) {
    if (str == "append") return AdbcIngestMode::Append;
    if (str == "replace" || str == "overwrite") return AdbcIngestMode::Replace;
    return AdbcIngestMode::Create;
}

struct AdbcOptions {
    AdbcDriverType driver = AdbcDriverType::Memory;
    std::string uri;
    std::string database;
    std::string user;
    std::string password;
    size_t batch_size = 65536;
    bool read_only = false;
};

struct AdbcTableStats {
    size_t rows_read = 0;
    size_t bytes_read = 0;
    size_t batches_read = 0;
    double duration_ms = 0.0;
    double throughput_mb_s = 0.0;
};

// ==============================================================================
// ADBC RecordBatch Streaming Reader
// ==============================================================================
class AdbcRecordBatchReader {
public:
    AdbcRecordBatchReader(std::vector<std::shared_ptr<Table>> batches);
    virtual ~AdbcRecordBatchReader() = default;

    bool has_next() const noexcept;
    std::shared_ptr<Table> next_batch();
    std::shared_ptr<Table> read_all();

    size_t total_rows_read() const noexcept { return stats_.rows_read; }
    size_t total_batches_read() const noexcept { return stats_.batches_read; }
    const AdbcTableStats& stats() const noexcept { return stats_; }
    size_t remaining_batches() const noexcept;

private:
    std::vector<std::shared_ptr<Table>> batches_;
    size_t cursor_ = 0;
    AdbcTableStats stats_;
};

// ==============================================================================
// ADBC Database Connection & Driver Manager
// ==============================================================================
class AdbcConnection {
public:
    AdbcConnection(const std::string& uri, const AdbcOptions& options = {});
    virtual ~AdbcConnection() = default;

    const std::string& uri() const noexcept { return uri_; }
    AdbcDriverType driver_type() const noexcept { return driver_type_; }
    const AdbcOptions& options() const noexcept { return options_; }

    std::shared_ptr<AdbcRecordBatchReader> execute_query(const std::string& sql, size_t batch_size = 65536);
    size_t execute_update(const std::string& sql);

    size_t write_table(const std::string& table_name,
                       const Table& table,
                       AdbcIngestMode mode = AdbcIngestMode::Create);

    bool has_table(const std::string& table_name) const;
    std::vector<std::string> list_tables() const;
    std::shared_ptr<Table> get_table(const std::string& table_name) const;
    void drop_table(const std::string& table_name);

private:
    std::string uri_;
    AdbcOptions options_;
    AdbcDriverType driver_type_;
    std::unordered_map<std::string, std::shared_ptr<Table>> tables_;
};

// ==============================================================================
// High-Level ADBC Engine Interface
// ==============================================================================
class AdbcEngine {
public:
    static std::shared_ptr<AdbcConnection> connect(const std::string& uri,
                                                   const AdbcOptions& options = {});

    static std::shared_ptr<Table> read_adbc(const std::string& uri,
                                            const std::string& query,
                                            const AdbcOptions& options = {});

    static size_t to_adbc(const std::string& uri,
                          const std::string& table_name,
                          const Table& table,
                          AdbcIngestMode mode = AdbcIngestMode::Create,
                          const AdbcOptions& options = {});
};

} // namespace adbc
} // namespace openkl

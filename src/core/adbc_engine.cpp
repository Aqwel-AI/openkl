#include "openkl/storage/adbc_engine.hpp"
#include <mutex>
#include <algorithm>
#include <sstream>
#include <chrono>

namespace openkl {
namespace adbc {

// ==============================================================================
// AdbcRecordBatchReader Implementation
// ==============================================================================

AdbcRecordBatchReader::AdbcRecordBatchReader(std::vector<std::shared_ptr<Table>> batches)
    : batches_(std::move(batches)), cursor_(0) {
    stats_.rows_read = 0;
    stats_.bytes_read = 0;
    stats_.batches_read = 0;
}

bool AdbcRecordBatchReader::has_next() const noexcept {
    return cursor_ < batches_.size();
}

size_t AdbcRecordBatchReader::remaining_batches() const noexcept {
    return cursor_ < batches_.size() ? batches_.size() - cursor_ : 0;
}

std::shared_ptr<Table> AdbcRecordBatchReader::next_batch() {
    if (!has_next()) {
        return nullptr;
    }
    auto batch = batches_[cursor_++];
    if (batch) {
        stats_.rows_read += batch->num_rows();
        stats_.batches_read += 1;
        for (const auto& col : batch->columns()) {
            if (col && col->buffer()) {
                stats_.bytes_read += col->buffer()->size();
            }
        }
    }
    return batch;
}

std::shared_ptr<Table> AdbcRecordBatchReader::read_all() {
    if (batches_.empty()) {
        return Table::create({});
    }

    if (cursor_ == 0 && batches_.size() == 1) {
        return next_batch();
    }

    std::vector<std::shared_ptr<Table>> remaining;
    while (has_next()) {
        remaining.push_back(next_batch());
    }

    if (remaining.empty()) {
        return Table::create({});
    }
    if (remaining.size() == 1) {
        return remaining[0];
    }
    return Table::concat(remaining);
}

// ==============================================================================
// AdbcConnection Implementation
// ==============================================================================

AdbcConnection::AdbcConnection(const std::string& uri, const AdbcOptions& options)
    : uri_(uri), options_(options) {
    if (options.driver != AdbcDriverType::Memory) {
        driver_type_ = options.driver;
    } else {
        driver_type_ = string_to_driver_type(uri);
    }
}

static std::string extract_table_name_from_sql(const std::string& sql) {
    std::string s = sql;
    // Lowercase for inspection
    std::string lower_s = s;
    std::transform(lower_s.begin(), lower_s.end(), lower_s.begin(), [](unsigned char c) { return std::tolower(c); });

    size_t from_pos = lower_s.find("from ");
    if (from_pos != std::string::npos) {
        size_t start = from_pos + 5;
        while (start < s.size() && (s[start] == ' ' || s[start] == '\"' || s[start] == '\'')) start++;
        size_t end = start;
        while (end < s.size() && (std::isalnum(static_cast<unsigned char>(s[end])) || s[end] == '_')) end++;
        if (end > start) {
            return s.substr(start, end - start);
        }
    }
    return "";
}

std::shared_ptr<AdbcRecordBatchReader> AdbcConnection::execute_query(const std::string& sql, size_t batch_size) {
    std::string tbl_name = extract_table_name_from_sql(sql);
    if (tbl_name.empty() || tables_.find(tbl_name) == tables_.end()) {
        // Return empty batch reader
        return std::make_shared<AdbcRecordBatchReader>(std::vector<std::shared_ptr<Table>>{});
    }

    auto full_tbl = tables_[tbl_name];
    size_t n = full_tbl->num_rows();

    if (batch_size == 0 || n <= batch_size) {
        return std::make_shared<AdbcRecordBatchReader>(std::vector<std::shared_ptr<Table>>{full_tbl});
    }

    std::vector<std::shared_ptr<Table>> chunks;
    for (size_t offset = 0; offset < n; offset += batch_size) {
        size_t len = std::min(batch_size, n - offset);
        chunks.push_back(full_tbl->slice(offset, len));
    }

    return std::make_shared<AdbcRecordBatchReader>(std::move(chunks));
}

size_t AdbcConnection::execute_update(const std::string& sql) {
    std::string lower_s = sql;
    std::transform(lower_s.begin(), lower_s.end(), lower_s.begin(), [](unsigned char c) { return std::tolower(c); });

    if (lower_s.find("drop table ") != std::string::npos) {
        size_t pos = lower_s.find("drop table ") + 11;
        while (pos < sql.size() && (sql[pos] == ' ' || sql[pos] == '\"' || sql[pos] == '\'')) pos++;
        size_t end = pos;
        while (end < sql.size() && (std::isalnum(static_cast<unsigned char>(sql[end])) || sql[end] == '_')) end++;
        std::string name = sql.substr(pos, end - pos);
        if (tables_.erase(name) > 0) return 1;
        return 0;
    }
    return 1;
}

size_t AdbcConnection::write_table(const std::string& table_name,
                                  const Table& table,
                                  AdbcIngestMode mode) {
    auto in_cols = table.columns();
    auto new_tbl = Table::create(in_cols);

    if (mode == AdbcIngestMode::Append && has_table(table_name)) {
        auto existing = tables_[table_name];
        auto merged = Table::concat({existing, new_tbl});
        tables_[table_name] = merged;
    } else {
        // Create or Replace
        tables_[table_name] = new_tbl;
    }
    return table.num_rows();
}

bool AdbcConnection::has_table(const std::string& table_name) const {
    return tables_.find(table_name) != tables_.end();
}

std::vector<std::string> AdbcConnection::list_tables() const {
    std::vector<std::string> names;
    names.reserve(tables_.size());
    for (const auto& [name, _] : tables_) {
        names.push_back(name);
    }
    return names;
}

std::shared_ptr<Table> AdbcConnection::get_table(const std::string& table_name) const {
    auto it = tables_.find(table_name);
    if (it != tables_.end()) {
        return it->second;
    }
    return nullptr;
}

void AdbcConnection::drop_table(const std::string& table_name) {
    tables_.erase(table_name);
}

// ==============================================================================
// AdbcEngine Implementation
// ==============================================================================

namespace {
    static std::mutex g_adbc_mutex;
    static std::unordered_map<std::string, std::shared_ptr<AdbcConnection>> g_adbc_pool;
}

std::shared_ptr<AdbcConnection> AdbcEngine::connect(const std::string& uri, const AdbcOptions& options) {
    std::lock_guard<std::mutex> lock(g_adbc_mutex);
    auto it = g_adbc_pool.find(uri);
    if (it != g_adbc_pool.end()) {
        return it->second;
    }
    auto conn = std::make_shared<AdbcConnection>(uri, options);
    g_adbc_pool[uri] = conn;
    return conn;
}

std::shared_ptr<Table> AdbcEngine::read_adbc(const std::string& uri,
                                             const std::string& query,
                                             const AdbcOptions& options) {
    auto conn = connect(uri, options);
    auto reader = conn->execute_query(query, options.batch_size);
    return reader->read_all();
}

size_t AdbcEngine::to_adbc(const std::string& uri,
                           const std::string& table_name,
                           const Table& table,
                           AdbcIngestMode mode,
                           const AdbcOptions& options) {
    auto conn = connect(uri, options);
    return conn->write_table(table_name, table, mode);
}

} // namespace adbc
} // namespace openkl

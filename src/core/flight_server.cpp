#include "openkl/storage/flight_server.hpp"
#include <stdexcept>
#include <algorithm>

namespace openkl {

// ==============================================================================
// MemoryGovernor Implementation
// ==============================================================================

MemoryGovernor::MemoryGovernor(size_t max_memory_bytes, size_t max_concurrent_queries)
    : max_memory_bytes_(max_memory_bytes),
      max_concurrent_queries_(max_concurrent_queries) {}

bool MemoryGovernor::acquire_query_slot(const std::string& query_id, const std::string& tenant_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_queries_.size() >= max_concurrent_queries_) {
        return false; // Concurrency queue full
    }
    active_queries_[query_id] = tenant_id;
    query_memory_[query_id] = 0;
    cancelled_queries_[query_id] = false;
    return true;
}

void MemoryGovernor::release_query_slot(const std::string& query_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = query_memory_.find(query_id);
    if (it != query_memory_.end()) {
        size_t bytes = it->second;
        if (current_memory_ >= bytes) {
            current_memory_ -= bytes;
        } else {
            current_memory_ = 0;
        }
        query_memory_.erase(it);
    }
    active_queries_.erase(query_id);
    cancelled_queries_.erase(query_id);
}

bool MemoryGovernor::track_allocation(const std::string& query_id, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cancelled_queries_[query_id]) {
        return false;
    }
    if (current_memory_ + bytes > max_memory_bytes_) {
        // Exceeds global/tenant memory cap -> trigger kill switch / reject
        cancelled_queries_[query_id] = true;
        return false;
    }
    current_memory_ += bytes;
    query_memory_[query_id] += bytes;
    if (current_memory_ > peak_memory_) {
        peak_memory_ = current_memory_.load();
    }
    return true;
}

void MemoryGovernor::release_allocation(const std::string& query_id, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = query_memory_.find(query_id);
    if (it != query_memory_.end()) {
        size_t to_release = std::min(it->second, bytes);
        it->second -= to_release;
        if (current_memory_ >= to_release) {
            current_memory_ -= to_release;
        } else {
            current_memory_ = 0;
        }
    }
}

void MemoryGovernor::cancel_query(const std::string& query_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_queries_[query_id] = true;
}

bool MemoryGovernor::is_cancelled(const std::string& query_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = cancelled_queries_.find(query_id);
    if (it != cancelled_queries_.end()) {
        return it->second;
    }
    return false;
}

size_t MemoryGovernor::current_memory_usage() const {
    return current_memory_.load();
}

size_t MemoryGovernor::peak_memory_usage() const {
    return peak_memory_.load();
}

size_t MemoryGovernor::active_query_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_queries_.size();
}

size_t MemoryGovernor::max_memory_limit() const {
    return max_memory_bytes_;
}

void MemoryGovernor::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    active_queries_.clear();
    query_memory_.clear();
    cancelled_queries_.clear();
    current_memory_ = 0;
    peak_memory_ = 0;
}

// ==============================================================================
// FlightCatalogRegistry Implementation
// ==============================================================================

void FlightCatalogRegistry::register_table(const std::string& name, std::shared_ptr<Table> table) {
    std::lock_guard<std::mutex> lock(mutex_);
    tables_[name] = std::move(table);
}

std::shared_ptr<Table> FlightCatalogRegistry::get_table(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tables_.find(name);
    if (it != tables_.end()) {
        return it->second;
    }
    return nullptr;
}

bool FlightCatalogRegistry::has_table(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tables_.find(name) != tables_.end();
}

std::vector<std::string> FlightCatalogRegistry::list_tables() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> names;
    names.reserve(tables_.size());
    for (const auto& kv : tables_) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

bool FlightCatalogRegistry::drop_table(const std::string& name) {
    std::lock_guard<std::mutex> lock(mutex_);
    return tables_.erase(name) > 0;
}

void FlightCatalogRegistry::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    tables_.clear();
}

size_t FlightCatalogRegistry::table_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tables_.size();
}

// ==============================================================================
// FlightServer Implementation
// ==============================================================================

FlightServer::FlightServer(const FlightServerConfig& config)
    : config_(config),
      governor_(config.max_memory_bytes, config.max_concurrent_queries) {}

FlightInfo FlightServer::prepare_query(const std::string& query_id,
                                      const std::string& sql_query,
                                      const std::string& tenant_id) {
    if (!governor_.acquire_query_slot(query_id, tenant_id)) {
        throw std::runtime_error("Server query capacity exceeded (max concurrent queries reached)");
    }

    FlightInfo info;
    info.ticket_id = query_id;
    info.schema_description = "FlightSQLSchema";
    info.endpoints.push_back("grpc://" + config_.host + ":" + std::to_string(config_.port));

    // Simple schema / table discovery if query is "SELECT * FROM <table>"
    std::string tbl_name = "";
    auto pos = sql_query.find("FROM ");
    if (pos != std::string::npos) {
        tbl_name = sql_query.substr(pos + 5);
        // trim whitespace/semicolon
        tbl_name.erase(tbl_name.find_last_not_of(" \t\n\r;") + 1);
        auto space_pos = tbl_name.find(' ');
        if (space_pos != std::string::npos) {
            tbl_name = tbl_name.substr(0, space_pos);
        }
    }

    if (!tbl_name.empty() && catalog_.has_table(tbl_name)) {
        auto tbl = catalog_.get_table(tbl_name);
        info.total_records = tbl->num_rows();
        // Compute approximate bytes
        size_t bytes = 0;
        for (const auto& col : tbl->columns()) {
            bytes += col->buffer()->size();
        }
        info.total_bytes = bytes;
    }

    return info;
}

std::shared_ptr<Table> FlightServer::execute_ticket(const FlightTicket& ticket) {
    if (governor_.is_cancelled(ticket.ticket_id)) {
        throw std::runtime_error("Query was cancelled by administrator or client kill switch");
    }

    // Resolve table
    std::shared_ptr<Table> tbl = nullptr;
    if (!ticket.table_name.empty()) {
        tbl = catalog_.get_table(ticket.table_name);
    } else {
        // Parse from query
        auto pos = ticket.sql_query.find("FROM ");
        if (pos != std::string::npos) {
            std::string tbl_name = ticket.sql_query.substr(pos + 5);
            tbl_name.erase(tbl_name.find_last_not_of(" \t\n\r;") + 1);
            auto space_pos = tbl_name.find(' ');
            if (space_pos != std::string::npos) {
                tbl_name = tbl_name.substr(0, space_pos);
            }
            tbl = catalog_.get_table(tbl_name);
        }
    }

    if (!tbl) {
        throw std::runtime_error("Table not found in Flight in-memory catalog");
    }

    // Calculate memory footprint and register with governor
    size_t result_bytes = 0;
    for (const auto& col : tbl->columns()) {
        result_bytes += col->buffer()->size();
    }

    if (!governor_.track_allocation(ticket.ticket_id, result_bytes)) {
        throw std::runtime_error("Query aborted: Out of memory (exceeded multi-tenant memory quota)");
    }

    return tbl;
}

} // namespace openkl

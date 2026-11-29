#pragma once

#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <chrono>
#include <functional>

namespace openkl {

// ==============================================================================
// Flight Server Configuration & Options
// ==============================================================================
struct FlightServerConfig {
    std::string host = "0.0.0.0";
    int port = 8815;
    size_t max_memory_bytes = 4ULL * 1024 * 1024 * 1024; // 4 GB default tenant cap
    size_t max_concurrent_queries = 64;
    double query_timeout_seconds = 30.0;
};

// ==============================================================================
// Multi-Tenant Memory Governor & Query Kill Switch
// ==============================================================================
class MemoryGovernor {
public:
    explicit MemoryGovernor(size_t max_memory_bytes = 4ULL * 1024 * 1024 * 1024,
                            size_t max_concurrent_queries = 64);
    ~MemoryGovernor() = default;

    // Acquire and release query execution slots
    bool acquire_query_slot(const std::string& query_id, const std::string& tenant_id = "default");
    void release_query_slot(const std::string& query_id);

    // Track dynamic memory allocation per query / tenant
    bool track_allocation(const std::string& query_id, size_t bytes);
    void release_allocation(const std::string& query_id, size_t bytes);

    // Query kill switches & cancellation
    void cancel_query(const std::string& query_id);
    bool is_cancelled(const std::string& query_id) const;

    // Diagnostics & Metrics
    size_t current_memory_usage() const;
    size_t peak_memory_usage() const;
    size_t active_query_count() const;
    size_t max_memory_limit() const;
    void reset();

private:
    size_t max_memory_bytes_;
    size_t max_concurrent_queries_;

    mutable std::mutex mutex_;
    std::atomic<size_t> current_memory_{0};
    std::atomic<size_t> peak_memory_{0};

    std::unordered_map<std::string, std::string> active_queries_; // query_id -> tenant_id
    std::unordered_map<std::string, size_t> query_memory_;        // query_id -> bytes
    std::unordered_map<std::string, bool> cancelled_queries_;     // query_id -> bool
};

// ==============================================================================
// Flight In-Memory Catalog Registry
// ==============================================================================
class FlightCatalogRegistry {
public:
    FlightCatalogRegistry() = default;
    ~FlightCatalogRegistry() = default;

    void register_table(const std::string& name, std::shared_ptr<Table> table);
    std::shared_ptr<Table> get_table(const std::string& name) const;
    bool has_table(const std::string& name) const;
    std::vector<std::string> list_tables() const;
    bool drop_table(const std::string& name);
    void clear();
    size_t table_count() const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<Table>> tables_;
};

// ==============================================================================
// Flight SQL Protocol Data Transfer Objects
// ==============================================================================
struct FlightTicket {
    std::string ticket_id;
    std::string sql_query;
    std::string table_name;
    std::string tenant_id = "default";
};

struct FlightInfo {
    std::string ticket_id;
    std::string schema_description;
    size_t total_records = 0;
    size_t total_bytes = 0;
    std::vector<std::string> endpoints;
};

// ==============================================================================
// Standalone Flight SQL Orchestration Core
// ==============================================================================
class FlightServer {
public:
    explicit FlightServer(const FlightServerConfig& config = FlightServerConfig{});
    ~FlightServer() = default;

    const FlightServerConfig& config() const { return config_; }
    MemoryGovernor& governor() { return governor_; }
    FlightCatalogRegistry& catalog() { return catalog_; }

    // Prepare query plan and issue Flight ticket
    FlightInfo prepare_query(const std::string& query_id,
                             const std::string& sql_query,
                             const std::string& tenant_id = "default");

    // Execute flight ticket against in-memory catalog
    std::shared_ptr<Table> execute_ticket(const FlightTicket& ticket);

private:
    FlightServerConfig config_;
    MemoryGovernor governor_;
    FlightCatalogRegistry catalog_;
};

} // namespace openkl

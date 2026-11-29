#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include "openkl/storage/stream_engine.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <functional>

namespace openkl {
namespace federated {

enum class SourceType {
    LocalMemory,
    LakehouseDelta,
    StreamingStream,
    NVMeDirect
};

struct FederatedSource {
    std::string name;
    SourceType type;
    std::shared_ptr<Table> table_data{nullptr};
    std::string path;
    std::function<std::shared_ptr<Table>()> fetch_fn{nullptr};
};

class FederatedCatalog {
public:
    FederatedCatalog() = default;
    ~FederatedCatalog() = default;

    void register_table(const std::string& name, std::shared_ptr<Table> table);
    void register_lakehouse(const std::string& name, const std::string& path, std::shared_ptr<Table> snapshot);
    void register_stream(const std::string& name, std::function<std::shared_ptr<Table>()> stream_provider);
    void register_nvme(const std::string& name, const std::string& nvme_path, std::shared_ptr<Table> cache);

    bool has_source(const std::string& name) const;
    std::shared_ptr<Table> resolve_source(const std::string& name);
    std::vector<std::string> list_sources() const;

private:
    std::unordered_map<std::string, FederatedSource> sources_;
};

class FederatedQueryCoordinator {
public:
    explicit FederatedQueryCoordinator(std::shared_ptr<FederatedCatalog> catalog)
        : catalog_(catalog) {}
    ~FederatedQueryCoordinator() = default;

    // Cross-source federated join: Stream ticks x Delta dimensions x NVMe benchmarks
    std::shared_ptr<Table> execute_three_way_join(
        const std::string& stream_src,
        const std::string& lakehouse_src,
        const std::string& nvme_src,
        const std::string& join_key,
        double stream_price_threshold = 0.0
    );

    std::shared_ptr<Table> execute_federated_query(
        const std::string& primary_src,
        const std::string& secondary_src,
        const std::string& join_key,
        const std::string& filter_col = "",
        double filter_val = 0.0
    );

private:
    std::shared_ptr<FederatedCatalog> catalog_;
};

} // namespace federated
} // namespace openkl

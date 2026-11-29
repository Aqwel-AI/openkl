#include "openkl/distributed/federated_engine.hpp"
#include "openkl/analytics/relational.hpp"
#include "openkl/compute/engine.hpp"
#include <stdexcept>
#include <iostream>
#include <unordered_map>

namespace openkl {
namespace federated {

void FederatedCatalog::register_table(const std::string& name, std::shared_ptr<Table> table) {
    FederatedSource src;
    src.name = name;
    src.type = SourceType::LocalMemory;
    src.table_data = table;
    sources_[name] = src;
}

void FederatedCatalog::register_lakehouse(const std::string& name, const std::string& path, std::shared_ptr<Table> snapshot) {
    FederatedSource src;
    src.name = name;
    src.type = SourceType::LakehouseDelta;
    src.path = path;
    src.table_data = snapshot;
    sources_[name] = src;
}

void FederatedCatalog::register_stream(const std::string& name, std::function<std::shared_ptr<Table>()> stream_provider) {
    FederatedSource src;
    src.name = name;
    src.type = SourceType::StreamingStream;
    src.fetch_fn = stream_provider;
    sources_[name] = src;
}

void FederatedCatalog::register_nvme(const std::string& name, const std::string& nvme_path, std::shared_ptr<Table> cache) {
    FederatedSource src;
    src.name = name;
    src.type = SourceType::NVMeDirect;
    src.path = nvme_path;
    src.table_data = cache;
    sources_[name] = src;
}

bool FederatedCatalog::has_source(const std::string& name) const {
    return sources_.find(name) != sources_.end();
}

std::shared_ptr<Table> FederatedCatalog::resolve_source(const std::string& name) {
    auto it = sources_.find(name);
    if (it == sources_.end()) {
        throw std::invalid_argument("Federated source '" + name + "' not found in catalog");
    }
    if (it->second.fetch_fn) {
        return it->second.fetch_fn();
    }
    return it->second.table_data;
}

std::vector<std::string> FederatedCatalog::list_sources() const {
    std::vector<std::string> names;
    for (const auto& pair : sources_) {
        names.push_back(pair.first);
    }
    return names;
}

// ==============================================================================
// Query Coordinator
// ==============================================================================

std::shared_ptr<Table> FederatedQueryCoordinator::execute_three_way_join(
    const std::string& stream_src,
    const std::string& lakehouse_src,
    const std::string& nvme_src,
    const std::string& join_key,
    double stream_price_threshold
) {
    auto stream_tbl = catalog_->resolve_source(stream_src);
    auto lakehouse_tbl = catalog_->resolve_source(lakehouse_src);
    auto nvme_tbl = catalog_->resolve_source(nvme_src);

    if (!stream_tbl || !lakehouse_tbl || !nvme_tbl) {
        throw std::runtime_error("Failed to resolve one or more federated sources");
    }

    // Step 1: Optional predicate pushdown on stream
    std::shared_ptr<Table> active_stream = stream_tbl;
    if (stream_price_threshold > 0.0 && stream_tbl->has_column("price")) {
        auto p_col = stream_tbl->get_column("price");
        auto mask = Engine::greater_than(*p_col, static_cast<float>(stream_price_threshold));
        active_stream = stream_tbl->filter(*mask);
    }

    if (active_stream->num_rows() == 0) {
        return Table::create({});
    }

    // Step 2: Hash join between Stream (probe) and Lakehouse dimension (build)
    // Build lookup map from Lakehouse on join_key
    auto lk_key_col = lakehouse_tbl->get_column(join_key);
    if (!lk_key_col) {
        throw std::invalid_argument("Lakehouse table missing join key: " + join_key);
    }

    std::unordered_map<std::string, size_t> lk_map;
    for (size_t i = 0; i < lakehouse_tbl->num_rows(); ++i) {
        std::string k = std::string(lk_key_col->get_string(i));
        lk_map[k] = i;
    }

    // Build lookup map from NVMe table on join_key
    auto nvme_key_col = nvme_tbl->get_column(join_key);
    if (!nvme_key_col) {
        throw std::invalid_argument("NVMe table missing join key: " + join_key);
    }

    std::unordered_map<std::string, size_t> nvme_map;
    for (size_t i = 0; i < nvme_tbl->num_rows(); ++i) {
        std::string k = std::string(nvme_key_col->get_string(i));
        nvme_map[k] = i;
    }

    // Step 3: Match Stream rows against Lakehouse and NVMe
    auto stream_key_col = active_stream->get_column(join_key);
    if (!stream_key_col) {
        throw std::invalid_argument("Stream table missing join key: " + join_key);
    }

    std::vector<size_t> matched_stream_idx;
    std::vector<size_t> matched_lk_idx;
    std::vector<size_t> matched_nvme_idx;

    for (size_t i = 0; i < active_stream->num_rows(); ++i) {
        std::string k = std::string(stream_key_col->get_string(i));
        auto it_lk = lk_map.find(k);
        auto it_nvme = nvme_map.find(k);

        if (it_lk != lk_map.end() && it_nvme != nvme_map.end()) {
            matched_stream_idx.push_back(i);
            matched_lk_idx.push_back(it_lk->second);
            matched_nvme_idx.push_back(it_nvme->second);
        }
    }

    if (matched_stream_idx.empty()) {
        return Table::create({});
    }

    // Construct unified result table columns
    std::vector<std::shared_ptr<Column>> out_columns;
    size_t out_n = matched_stream_idx.size();

    // Stream columns (e.g. symbol, price, volume)
    for (size_t c = 0; c < active_stream->num_columns(); ++c) {
        auto col = active_stream->get_column(c);
        std::string c_name = col->name();
        if (col->type() == DataType::String) {
            std::vector<std::string> s_vals(out_n);
            for (size_t i = 0; i < out_n; ++i) s_vals[i] = std::string(col->get_string(matched_stream_idx[i]));
            out_columns.push_back(Column::from_strings(s_vals, DeviceType::CPU, c_name));
        } else if (col->type() == DataType::Float32) {
            std::vector<float> f_vals(out_n);
            const float* p = col->data<float>();
            for (size_t i = 0; i < out_n; ++i) f_vals[i] = p[matched_stream_idx[i]];
            out_columns.push_back(Column::from_vector<float>(f_vals, DeviceType::CPU, c_name));
        } else if (col->type() == DataType::Float64) {
            std::vector<double> d_vals(out_n);
            const double* p = col->data<double>();
            for (size_t i = 0; i < out_n; ++i) d_vals[i] = p[matched_stream_idx[i]];
            out_columns.push_back(Column::from_vector<double>(d_vals, DeviceType::CPU, c_name));
        } else if (col->type() == DataType::Int64) {
            std::vector<int64_t> i_vals(out_n);
            const int64_t* p = col->data<int64_t>();
            for (size_t i = 0; i < out_n; ++i) i_vals[i] = p[matched_stream_idx[i]];
            out_columns.push_back(Column::from_vector<int64_t>(i_vals, DeviceType::CPU, c_name));
        }
    }

    // Lakehouse columns (exclude duplicate join_key)
    for (size_t c = 0; c < lakehouse_tbl->num_columns(); ++c) {
        auto col = lakehouse_tbl->get_column(c);
        if (col->name() == join_key) continue;
        std::string c_name = col->name();
        if (col->type() == DataType::String) {
            std::vector<std::string> s_vals(out_n);
            for (size_t i = 0; i < out_n; ++i) s_vals[i] = std::string(col->get_string(matched_lk_idx[i]));
            out_columns.push_back(Column::from_strings(s_vals, DeviceType::CPU, c_name));
        } else if (col->type() == DataType::Float64) {
            std::vector<double> d_vals(out_n);
            const double* p = col->data<double>();
            for (size_t i = 0; i < out_n; ++i) d_vals[i] = p[matched_lk_idx[i]];
            out_columns.push_back(Column::from_vector<double>(d_vals, DeviceType::CPU, c_name));
        }
    }

    // NVMe columns (exclude duplicate join_key)
    for (size_t c = 0; c < nvme_tbl->num_columns(); ++c) {
        auto col = nvme_tbl->get_column(c);
        if (col->name() == join_key) continue;
        std::string c_name = col->name();
        if (col->type() == DataType::Float64) {
            std::vector<double> d_vals(out_n);
            const double* p = col->data<double>();
            for (size_t i = 0; i < out_n; ++i) d_vals[i] = p[matched_nvme_idx[i]];
            out_columns.push_back(Column::from_vector<double>(d_vals, DeviceType::CPU, c_name));
        } else if (col->type() == DataType::Float32) {
            std::vector<float> f_vals(out_n);
            const float* p = col->data<float>();
            for (size_t i = 0; i < out_n; ++i) f_vals[i] = p[matched_nvme_idx[i]];
            out_columns.push_back(Column::from_vector<float>(f_vals, DeviceType::CPU, c_name));
        }
    }

    return Table::create(out_columns);
}

std::shared_ptr<Table> FederatedQueryCoordinator::execute_federated_query(
    const std::string& primary_src,
    const std::string& secondary_src,
    const std::string& join_key,
    const std::string& filter_col,
    double filter_val
) {
    auto t1 = catalog_->resolve_source(primary_src);
    auto t2 = catalog_->resolve_source(secondary_src);

    if (!t1 || !t2) {
        throw std::runtime_error("Failed to resolve federated source");
    }

    std::shared_ptr<Table> active_t1 = t1;
    if (!filter_col.empty() && t1->has_column(filter_col)) {
        auto col = t1->get_column(filter_col);
        auto mask = Engine::greater_than(*col, static_cast<float>(filter_val));
        active_t1 = t1->filter(*mask);
    }

    return openkl::relational::merge(*active_t1, *t2, join_key, join_key, openkl::JoinType::Inner);
}

} // namespace federated
} // namespace openkl

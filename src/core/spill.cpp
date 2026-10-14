#include "openkl/storage/spill.hpp"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <queue>
#include <random>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace openkl {
namespace spill {

namespace {

static std::string get_default_temp_dir() {
    const char* tmp = std::getenv("TMPDIR");
    if (!tmp) tmp = std::getenv("TEMP");
    if (!tmp) tmp = std::getenv("TMP");
    if (tmp) return std::string(tmp);
#ifdef _WIN32
    return ".";
#else
    return "/tmp";
#endif
}

static std::string generate_temp_filename(const std::string& prefix, const std::string& temp_dir) {
    static std::random_device rd;
    static std::mt19937_64 gen(rd());
    std::uniform_int_distribution<uint64_t> dis;

    std::string dir = temp_dir.empty() ? get_default_temp_dir() : temp_dir;
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') {
        dir += "/";
    }
    return dir + prefix + "_" + std::to_string(dis(gen)) + ".okls";
}

int compare_cross_rows(const Column& col_a, uint64_t row_a, const Column& col_b, uint64_t row_b) {
    switch (col_a.type()) {
        case DataType::Float32: {
            float va = col_a.data<float>()[row_a];
            float vb = col_b.data<float>()[row_b];
            bool na = std::isnan(va);
            bool nb = std::isnan(vb);
            if (na && nb) return 0;
            if (na) return 1;
            if (nb) return -1;
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Float64: {
            double va = col_a.data<double>()[row_a];
            double vb = col_b.data<double>()[row_b];
            bool na = std::isnan(va);
            bool nb = std::isnan(vb);
            if (na && nb) return 0;
            if (na) return 1;
            if (nb) return -1;
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Int32: {
            int32_t va = col_a.data<int32_t>()[row_a];
            int32_t vb = col_b.data<int32_t>()[row_b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Int64:
        case DataType::Timestamp: {
            int64_t va = col_a.data<int64_t>()[row_a];
            int64_t vb = col_b.data<int64_t>()[row_b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::UInt8:
        case DataType::Bool: {
            uint8_t va = col_a.data<uint8_t>()[row_a];
            uint8_t vb = col_b.data<uint8_t>()[row_b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::String:
        case DataType::Categorical: {
            auto sa = col_a.get_string(row_a);
            auto sb = col_b.get_string(row_b);
            int cmp = sa.compare(sb);
            return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
        }
        case DataType::Decimal128: {
            __int128_t va = col_a.data<__int128_t>()[row_a];
            __int128_t vb = col_b.data<__int128_t>()[row_b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Vector:
            return 0;
    }
    return 0;
}

uint64_t hash_cell(const Column& col, uint64_t row) {
    switch (col.type()) {
        case DataType::Float32: {
            float v = col.data<float>()[row];
            uint32_t u;
            std::memcpy(&u, &v, sizeof(u));
            return std::hash<uint32_t>{}(u);
        }
        case DataType::Float64: {
            double v = col.data<double>()[row];
            uint64_t u;
            std::memcpy(&u, &v, sizeof(u));
            return std::hash<uint64_t>{}(u);
        }
        case DataType::Int32:
            return std::hash<int32_t>{}(col.data<int32_t>()[row]);
        case DataType::Int64:
        case DataType::Timestamp:
            return std::hash<int64_t>{}(col.data<int64_t>()[row]);
        case DataType::UInt8:
        case DataType::Bool:
            return std::hash<uint8_t>{}(col.data<uint8_t>()[row]);
        case DataType::String:
        case DataType::Categorical:
            return std::hash<std::string_view>{}(col.get_string(row));
        case DataType::Decimal128: {
            __int128_t val = col.data<__int128_t>()[row];
            uint64_t low = static_cast<uint64_t>(val);
            uint64_t high = static_cast<uint64_t>(val >> 64);
            return std::hash<uint64_t>{}(low) ^ (std::hash<uint64_t>{}(high) << 1);
        }
        case DataType::Vector:
            return 0;
    }
    return 0;
}

} // anonymous namespace

// ==============================================================================
// 1. Zero-Copy Binary Table Serialization & Disk Storage (.okls)
// ==============================================================================
void write_table(const Table& table, const std::string& filepath) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open file for writing spill table: " + filepath);
    }

    const char magic[4] = {'O', 'K', 'L', 'S'};
    out.write(magic, 4);

    uint32_t version = 1;
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));

    uint32_t num_cols = static_cast<uint32_t>(table.num_columns());
    out.write(reinterpret_cast<const char*>(&num_cols), sizeof(num_cols));

    uint64_t num_rows = table.num_rows();
    out.write(reinterpret_cast<const char*>(&num_rows), sizeof(num_rows));

    for (size_t c = 0; c < num_cols; ++c) {
        auto col = table.get_column(c);
        std::string name = col->name();
        uint32_t name_len = static_cast<uint32_t>(name.size());
        out.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        out.write(name.data(), name_len);

        uint32_t dt = static_cast<uint32_t>(col->type());
        out.write(reinterpret_cast<const char*>(&dt), sizeof(dt));

        if (col->type() == DataType::String) {
            uint64_t count = num_rows;
            out.write(reinterpret_cast<const char*>(&count), sizeof(count));
            for (size_t r = 0; r < num_rows; ++r) {
                auto sv = col->get_string(r);
                uint32_t slen = static_cast<uint32_t>(sv.size());
                out.write(reinterpret_cast<const char*>(&slen), sizeof(slen));
                out.write(sv.data(), slen);
            }
        } else if (col->type() == DataType::Categorical) {
            const auto& cats = col->categories();
            uint32_t num_cats = static_cast<uint32_t>(cats.size());
            out.write(reinterpret_cast<const char*>(&num_cats), sizeof(num_cats));
            for (const auto& cat : cats) {
                uint32_t clen = static_cast<uint32_t>(cat.size());
                out.write(reinterpret_cast<const char*>(&clen), sizeof(clen));
                out.write(cat.data(), clen);
            }
            uint64_t byte_size = num_rows * sizeof(int32_t);
            out.write(reinterpret_cast<const char*>(&byte_size), sizeof(byte_size));
            if (byte_size > 0 && col->buffer() && col->buffer()->data()) {
                out.write(reinterpret_cast<const char*>(col->buffer()->data()), byte_size);
            }
        } else {
            // Numeric and boolean types
            size_t elem_size = data_type_size(col->type());
            uint64_t byte_size = num_rows * elem_size;
            out.write(reinterpret_cast<const char*>(&byte_size), sizeof(byte_size));
            if (byte_size > 0 && col->buffer() && col->buffer()->data()) {
                out.write(reinterpret_cast<const char*>(col->buffer()->data()), byte_size);
            }
        }
    }
}

std::shared_ptr<Table> read_table(const std::string& filepath, DeviceType device) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open spill table file: " + filepath);
    }

    char magic[4];
    in.read(magic, 4);
    if (std::memcmp(magic, "OKLS", 4) != 0) {
        throw std::runtime_error("Invalid magic identifier in spill file: " + filepath);
    }

    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if (version != 1) {
        throw std::runtime_error("Unsupported spill format version: " + std::to_string(version));
    }

    uint32_t num_cols = 0;
    in.read(reinterpret_cast<char*>(&num_cols), sizeof(num_cols));

    uint64_t num_rows = 0;
    in.read(reinterpret_cast<char*>(&num_rows), sizeof(num_rows));

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(num_cols);

    for (size_t c = 0; c < num_cols; ++c) {
        uint32_t name_len = 0;
        in.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        std::string name(name_len, '\0');
        in.read(&name[0], name_len);

        uint32_t dt_raw = 0;
        in.read(reinterpret_cast<char*>(&dt_raw), sizeof(dt_raw));
        DataType dt = static_cast<DataType>(dt_raw);

        if (dt == DataType::String) {
            uint64_t count = 0;
            in.read(reinterpret_cast<char*>(&count), sizeof(count));
            std::vector<std::string> strs;
            strs.reserve(count);
            for (size_t r = 0; r < count; ++r) {
                uint32_t slen = 0;
                in.read(reinterpret_cast<char*>(&slen), sizeof(slen));
                std::string s(slen, '\0');
                if (slen > 0) in.read(&s[0], slen);
                strs.emplace_back(std::move(s));
            }
            columns.push_back(Column::from_strings(strs, device, name));
        } else if (dt == DataType::Categorical) {
            uint32_t num_cats = 0;
            in.read(reinterpret_cast<char*>(&num_cats), sizeof(num_cats));
            std::vector<std::string> cats;
            cats.reserve(num_cats);
            for (size_t i = 0; i < num_cats; ++i) {
                uint32_t clen = 0;
                in.read(reinterpret_cast<char*>(&clen), sizeof(clen));
                std::string cat(clen, '\0');
                if (clen > 0) in.read(&cat[0], clen);
                cats.emplace_back(std::move(cat));
            }
            uint64_t byte_size = 0;
            in.read(reinterpret_cast<char*>(&byte_size), sizeof(byte_size));
            auto buf = Buffer::create(byte_size, device);
            if (byte_size > 0) {
                in.read(reinterpret_cast<char*>(buf->data()), byte_size);
            }
            // Reconstruct categorical from categories and codes
            std::vector<std::string> materialized_strings(num_rows);
            const int32_t* codes = reinterpret_cast<const int32_t*>(buf->data());
            for (size_t r = 0; r < num_rows; ++r) {
                int32_t code = codes[r];
                if (code >= 0 && static_cast<size_t>(code) < cats.size()) {
                    materialized_strings[r] = cats[code];
                }
            }
            columns.push_back(Column::from_categorical(materialized_strings, device, name));
        } else {
            uint64_t byte_size = 0;
            in.read(reinterpret_cast<char*>(&byte_size), sizeof(byte_size));
            auto buf = Buffer::create(byte_size, device);
            if (byte_size > 0) {
                in.read(reinterpret_cast<char*>(buf->data()), byte_size);
            }
            columns.push_back(std::make_shared<Column>(dt, num_rows, std::move(buf), nullptr, name));
        }
    }

    return std::make_shared<Table>(std::move(columns));
}

// ==============================================================================
// 2. Disk-Backed External Merge Sort
// ==============================================================================
std::shared_ptr<Table> external_sort(const Table& table,
                                    const std::vector<std::string>& by_columns,
                                    const std::vector<bool>& ascending,
                                    const ExternalSortOptions& options) {
    size_t n = table.num_rows();
    if (n == 0) return std::make_shared<Table>();
    if (n <= options.max_chunk_rows) {
        return relational::sort(table, by_columns, ascending);
    }

    size_t chunk_size = options.max_chunk_rows > 0 ? options.max_chunk_rows : 100000;
    size_t num_chunks = (n + chunk_size - 1) / chunk_size;

    std::vector<std::string> chunk_files;
    chunk_files.reserve(num_chunks);

    // Phase 1: Generate sorted runs on disk
    for (size_t c = 0; c < num_chunks; ++c) {
        size_t start = c * chunk_size;
        size_t len = std::min(chunk_size, n - start);

        std::vector<uint64_t> indices(len);
        std::iota(indices.begin(), indices.end(), start);
        auto chunk = relational::take(table, indices.data(), len);
        auto sorted_chunk = relational::sort(*chunk, by_columns, ascending);

        std::string fname = generate_temp_filename("openkl_sort_run_" + std::to_string(c), options.temp_dir);
        write_table(*sorted_chunk, fname);
        chunk_files.push_back(fname);
    }

    // Phase 2: K-Way External Merge
    // Load runs and merge
    std::vector<std::shared_ptr<Table>> runs(num_chunks);
    for (size_t c = 0; c < num_chunks; ++c) {
        runs[c] = read_table(chunk_files[c]);
    }

    struct Cursor {
        size_t run_idx;
        uint64_t row_idx;
    };

    auto comp = [&](const Cursor& a, const Cursor& b) {
        const auto& t_a = *runs[a.run_idx];
        const auto& t_b = *runs[b.run_idx];
        for (size_t i = 0; i < by_columns.size(); ++i) {
            const auto& col_a = *t_a.get_column(by_columns[i]);
            const auto& col_b = *t_b.get_column(by_columns[i]);
            int cmp = compare_cross_rows(col_a, a.row_idx, col_b, b.row_idx);
            if (cmp != 0) {
                // Priority queue is max-heap, so invert for ascending
                return ascending[i] ? (cmp > 0) : (cmp < 0);
            }
        }
        return false;
    };

    std::priority_queue<Cursor, std::vector<Cursor>, decltype(comp)> pq(comp);

    for (size_t c = 0; c < num_chunks; ++c) {
        if (runs[c]->num_rows() > 0) {
            pq.push(Cursor{c, 0});
        }
    }

    // Allocate result columns
    size_t num_cols = table.num_columns();
    std::vector<std::shared_ptr<Column>> merged_cols;
    merged_cols.reserve(num_cols);

    // Track merged sequence
    std::vector<Cursor> merge_order;
    merge_order.reserve(n);

    while (!pq.empty()) {
        Cursor top = pq.top();
        pq.pop();
        merge_order.push_back(top);

        if (top.row_idx + 1 < runs[top.run_idx]->num_rows()) {
            pq.push(Cursor{top.run_idx, top.row_idx + 1});
        }
    }

    // Materialize columns from merge_order
    for (size_t c = 0; c < num_cols; ++c) {
        auto sample_col = table.get_column(c);
        DataType dt = sample_col->type();
        std::string name = sample_col->name();

        if (dt == DataType::String || dt == DataType::Categorical) {
            std::vector<std::string> out_strings;
            out_strings.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const auto& item = merge_order[i];
                out_strings.emplace_back(runs[item.run_idx]->get_column(c)->get_string(item.row_idx));
            }
            if (dt == DataType::Categorical) {
                merged_cols.push_back(Column::from_categorical(out_strings, sample_col->device(), name));
            } else {
                merged_cols.push_back(Column::from_strings(out_strings, sample_col->device(), name));
            }
        } else {
            auto out_col = Column::create(dt, n, sample_col->device(), name);
            auto scatter_typed = [&](auto tag) {
                using T = decltype(tag);
                T* dst = out_col->data<T>();
                for (size_t i = 0; i < n; ++i) {
                    const auto& item = merge_order[i];
                    dst[i] = runs[item.run_idx]->get_column(c)->template data<T>()[item.row_idx];
                }
            };
            if (dt == DataType::Float32) scatter_typed(float{});
            else if (dt == DataType::Float64) scatter_typed(double{});
            else if (dt == DataType::Int32) scatter_typed(int32_t{});
            else if (dt == DataType::Int64) scatter_typed(int64_t{});
            else if (dt == DataType::UInt8 || dt == DataType::Bool) scatter_typed(uint8_t{});
            merged_cols.push_back(out_col);
        }
    }

    // Cleanup temporary files
    if (options.cleanup_temp) {
        for (const auto& fname : chunk_files) {
            std::remove(fname.c_str());
        }
    }

    return std::make_shared<Table>(std::move(merged_cols));
}

// ==============================================================================
// 3. Disk-Backed Partitioned Hash Join (Grace Hash Join)
// ==============================================================================
std::shared_ptr<Table> external_merge(const Table& left,
                                      const Table& right,
                                      const std::string& left_on,
                                      const std::string& right_on,
                                      JoinType type,
                                      const std::string& suffix_left,
                                      const std::string& suffix_right,
                                      const ExternalJoinOptions& options) {
    size_t B = options.num_partitions > 0 ? options.num_partitions : 8;

    auto left_key = left.get_column(left_on);
    auto right_key = right.get_column(right_on);

    // Partition Left Table
    std::vector<std::vector<uint64_t>> left_partitions(B);
    for (uint64_t r = 0; r < left.num_rows(); ++r) {
        uint64_t h = hash_cell(*left_key, r);
        left_partitions[h % B].push_back(r);
    }

    std::vector<std::string> left_files(B);
    for (size_t b = 0; b < B; ++b) {
        auto sub = relational::take(left, left_partitions[b].data(), left_partitions[b].size());
        left_files[b] = generate_temp_filename("openkl_left_part_" + std::to_string(b), options.temp_dir);
        write_table(*sub, left_files[b]);
    }

    // Partition Right Table
    std::vector<std::vector<uint64_t>> right_partitions(B);
    for (uint64_t r = 0; r < right.num_rows(); ++r) {
        uint64_t h = hash_cell(*right_key, r);
        right_partitions[h % B].push_back(r);
    }

    std::vector<std::string> right_files(B);
    for (size_t b = 0; b < B; ++b) {
        auto sub = relational::take(right, right_partitions[b].data(), right_partitions[b].size());
        right_files[b] = generate_temp_filename("openkl_right_part_" + std::to_string(b), options.temp_dir);
        write_table(*sub, right_files[b]);
    }

    // Join bucket-by-bucket in RAM
    std::vector<std::shared_ptr<Table>> joined_partitions;
    for (size_t b = 0; b < B; ++b) {
        auto left_part = read_table(left_files[b]);
        auto right_part = read_table(right_files[b]);

        if (left_part->num_rows() > 0 || right_part->num_rows() > 0) {
            auto joined = relational::merge(*left_part, *right_part, left_on, right_on, type, suffix_left, suffix_right);
            if (joined && joined->num_rows() > 0) {
                joined_partitions.push_back(joined);
            }
        }

        if (options.cleanup_temp) {
            std::remove(left_files[b].c_str());
            std::remove(right_files[b].c_str());
        }
    }

    if (joined_partitions.empty()) {
        // Return empty schema-matching table
        return relational::merge(left, right, left_on, right_on, type, suffix_left, suffix_right);
    }

    return Table::concat(joined_partitions);
}

// ==============================================================================
// 4. Chunked Batch Stream Processing
// ==============================================================================
void stream_table_batches(const Table& table, size_t batch_size, BatchCallback callback) {
    size_t n = table.num_rows();
    if (batch_size == 0) batch_size = 10000;
    for (size_t start = 0; start < n; start += batch_size) {
        size_t len = std::min(batch_size, n - start);
        std::vector<uint64_t> indices(len);
        std::iota(indices.begin(), indices.end(), start);
        auto batch = relational::take(table, indices.data(), len);
        if (!callback(batch)) {
            break;
        }
    }
}

} // namespace spill
} // namespace openkl

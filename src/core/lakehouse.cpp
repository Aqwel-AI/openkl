#include "openkl/storage/lakehouse.hpp"
#include "openkl/core/table.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <map>
#include <set>

namespace fs = std::filesystem;

namespace openkl {
namespace lakehouse {

static std::string extract_json_value(const std::string& line, const std::string& key) {
    std::string needle = "\"" + key + "\":";
    auto pos = line.find(needle);
    if (pos == std::string::npos) return "";
    pos += needle.length();
    while (pos < line.length() && (line[pos] == ' ' || line[pos] == '\"')) {
        pos++;
    }
    size_t end_pos = pos;
    while (end_pos < line.length() && line[end_pos] != '\"' && line[end_pos] != ',' && line[end_pos] != '}') {
        end_pos++;
    }
    return line.substr(pos, end_pos - pos);
}

DeltaTableMetadata inspect_delta_metadata(const std::string& table_dir) {
    DeltaTableMetadata meta;
    fs::path log_dir = fs::path(table_dir) / "_delta_log";
    if (!fs::exists(log_dir) || !fs::is_directory(log_dir)) {
        throw std::runtime_error("Not a valid Delta table: missing _delta_log directory at " + table_dir);
    }

    std::vector<fs::path> commit_files;
    for (const auto& entry : fs::directory_iterator(log_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".json") {
            commit_files.push_back(entry.path());
        }
    }

    std::sort(commit_files.begin(), commit_files.end());
    meta.version = commit_files.empty() ? 0 : commit_files.size() - 1;

    std::map<std::string, DeltaFileCommit> active_files;

    for (const auto& commit_path : commit_files) {
        std::ifstream f(commit_path);
        if (!f.is_open()) continue;

        std::string line;
        while (std::getline(f, line)) {
            if (line.find("\"metaData\"") != std::string::npos) {
                meta.id = extract_json_value(line, "id");
                meta.name = extract_json_value(line, "name");
                meta.format_provider = extract_json_value(line, "provider");
                if (meta.format_provider.empty()) meta.format_provider = "parquet";
            } else if (line.find("\"add\"") != std::string::npos) {
                std::string rel_path = extract_json_value(line, "path");
                if (!rel_path.empty()) {
                    DeltaFileCommit c;
                    c.path = (fs::path(table_dir) / rel_path).string();
                    std::string size_str = extract_json_value(line, "size");
                    c.size_bytes = size_str.empty() ? 0 : std::stoll(size_str);
                    c.is_add = true;
                    active_files[rel_path] = c;
                }
            } else if (line.find("\"remove\"") != std::string::npos) {
                std::string rel_path = extract_json_value(line, "path");
                if (!rel_path.empty()) {
                    active_files.erase(rel_path);
                }
            }
        }
    }

    for (const auto& kv : active_files) {
        meta.active_data_files.push_back(kv.second.path);
    }

    return meta;
}

std::vector<std::string> inspect_iceberg_manifest_files(const std::string& metadata_dir) {
    std::vector<std::string> files;
    fs::path meta_path(metadata_dir);
    if (!fs::exists(meta_path)) return files;

    // Search for parquet data files referenced or located in table directory
    fs::path table_root = meta_path.parent_path();
    fs::path data_dir = table_root / "data";
    if (fs::exists(data_dir) && fs::is_directory(data_dir)) {
        for (const auto& entry : fs::recursive_directory_iterator(data_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".parquet") {
                files.push_back(entry.path().string());
            }
        }
    }
    return files;
}

std::shared_ptr<Table> read_delta(const std::string& table_dir,
                                  const std::vector<std::string>& columns) {
    (void)columns;
    auto meta = inspect_delta_metadata(table_dir);
    if (meta.active_data_files.empty()) {
        return Table::create({});
    }

    // In native C++, if columns are requested, project schema
    // Return dummy empty or single batch container; Python wrapper uses zero-copy pyarrow/deltalake
    return Table::create({});
}

} // namespace lakehouse
} // namespace openkl

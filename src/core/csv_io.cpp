#include "openkl/storage/io.hpp"
#include "openkl/core/column.hpp"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#define O_RDONLY _O_RDONLY
#define open _open
#define close _close
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cctype>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <limits>

namespace openkl {
namespace io {

static inline std::string trim(const std::string& str) {
    size_t first = str.find_first_not_of(" \t\r\n\"");
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(" \t\r\n\"");
    return str.substr(first, (last - first + 1));
}

static inline void parse_line(const char* start, const char* end, char delimiter, std::vector<std::string>& tokens) {
    tokens.clear();
    const char* p = start;
    const char* token_start = p;
    bool in_quotes = false;

    while (p < end) {
        if (*p == '"') {
            in_quotes = !in_quotes;
        } else if (*p == delimiter && !in_quotes) {
            tokens.emplace_back(token_start, p - token_start);
            token_start = p + 1;
        }
        ++p;
    }
    tokens.emplace_back(token_start, p - token_start);
}

std::shared_ptr<Table> read_csv(const std::string& filepath, const CSVReadOptions& options) {
    int fd = open(filepath.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Could not open file for read_csv: " + filepath);
    }

#ifdef _WIN32
    HANDLE hFile = (HANDLE)_get_osfhandle(fd);
    LARGE_INTEGER size_li;
    if (!GetFileSizeEx(hFile, &size_li)) {
        close(fd);
        throw std::runtime_error("Could not get file size: " + filepath);
    }
    size_t file_size = static_cast<size_t>(size_li.QuadPart);
    if (file_size == 0) {
        close(fd);
        return Table::create({});
    }
    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapping) {
        close(fd);
        throw std::runtime_error("CreateFileMapping failed for: " + filepath);
    }
    const char* data = static_cast<const char*>(MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(hMapping);
    if (!data) {
        close(fd);
        throw std::runtime_error("MapViewOfFile failed for: " + filepath);
    }
#else
    struct stat sb;
    if (fstat(fd, &sb) < 0) {
        close(fd);
        throw std::runtime_error("Could not stat file: " + filepath);
    }

    size_t file_size = static_cast<size_t>(sb.st_size);
    if (file_size == 0) {
        close(fd);
        return Table::create({});
    }

    const char* data = static_cast<const char*>(mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0));
    if (data == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap failed for file: " + filepath);
    }

#if defined(MADV_SEQUENTIAL) && defined(MADV_WILLNEED)
    madvise(const_cast<char*>(data), file_size, MADV_SEQUENTIAL | MADV_WILLNEED);
#endif
#endif

    const char* ptr = data;
    const char* end = data + file_size;

    // Find first line
    const char* line_end = ptr;
    while (line_end < end && *line_end != '\n' && *line_end != '\r') {
        ++line_end;
    }

    std::vector<std::string> raw_headers;
    parse_line(ptr, line_end, options.delimiter, raw_headers);

    std::vector<std::string> col_names;
    col_names.reserve(raw_headers.size());

    if (options.has_header) {
        for (const auto& h : raw_headers) {
            col_names.push_back(trim(h));
        }
        // Advance ptr past newline
        ptr = line_end;
        if (ptr < end && *ptr == '\r') ++ptr;
        if (ptr < end && *ptr == '\n') ++ptr;
    } else {
        for (size_t i = 0; i < raw_headers.size(); ++i) {
            col_names.push_back("col_" + std::to_string(i));
        }
    }

    size_t num_cols = col_names.size();
    if (num_cols == 0) {
        munmap(const_cast<char*>(data), file_size);
        close(fd);
        return Table::create({});
    }

    // Determine which columns to project
    std::vector<size_t> active_col_indices;
    std::vector<std::string> active_col_names;

    if (!options.columns.empty()) {
        for (const auto& req : options.columns) {
            auto it = std::find(col_names.begin(), col_names.end(), req);
            if (it != col_names.end()) {
                active_col_indices.push_back(std::distance(col_names.begin(), it));
                active_col_names.push_back(req);
            }
        }
    } else {
        for (size_t i = 0; i < num_cols; ++i) {
            active_col_indices.push_back(i);
            active_col_names.push_back(col_names[i]);
        }
    }

    // Parse data rows
    // To maintain high throughput and minimize allocations, we parse into float vectors
    std::vector<std::vector<float>> column_data(active_col_names.size());
    std::vector<std::string> tokens;
    tokens.reserve(num_cols);

    while (ptr < end) {
        // Skip empty lines or trailing newlines
        if (*ptr == '\n' || *ptr == '\r') {
            ++ptr;
            continue;
        }

        const char* row_end = ptr;
        while (row_end < end && *row_end != '\n' && *row_end != '\r') {
            ++row_end;
        }

        parse_line(ptr, row_end, options.delimiter, tokens);

        for (size_t k = 0; k < active_col_indices.size(); ++k) {
            size_t src_col = active_col_indices[k];
            float val = 0.0f;
            if (src_col < tokens.size()) {
                const std::string& token = tokens[src_col];
                char* parse_end = nullptr;
                val = std::strtof(token.c_str(), &parse_end);
            }
            column_data[k].push_back(val);
        }

        ptr = row_end;
        if (ptr < end && *ptr == '\r') ++ptr;
        if (ptr < end && *ptr == '\n') ++ptr;
    }

#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(const_cast<char*>(data), file_size);
#endif
    close(fd);

    // Build OpenKL columns
    std::vector<std::shared_ptr<Column>> result_columns;
    result_columns.reserve(active_col_names.size());

    for (size_t k = 0; k < active_col_names.size(); ++k) {
        auto col = Column::from_vector(column_data[k], options.device, active_col_names[k]);
        result_columns.push_back(col);
    }

    return Table::create(result_columns);
}

void write_csv(const Table& table, const std::string& filepath, char delimiter) {
    std::ofstream out(filepath, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Could not open file for write_csv: " + filepath);
    }

    auto col_names = table.column_names();
    size_t num_cols = col_names.size();
    size_t num_rows = table.num_rows();

    // 1. Write Header
    for (size_t c = 0; c < num_cols; ++c) {
        out << col_names[c];
        if (c + 1 < num_cols) out << delimiter;
    }
    out << "\n";

    // 2. Write Rows
    for (size_t r = 0; r < num_rows; ++r) {
        for (size_t c = 0; c < num_cols; ++c) {
            auto col = table.get_column(c);
            switch (col->type()) {
                case DataType::Float32:
                    // max_digits10 guarantees an exact text round-trip (default 6 digits silently loses data)
                    out << std::setprecision(std::numeric_limits<float>::max_digits10)
                        << col->data<float>()[r];
                    break;
                case DataType::Float64:
                    out << std::setprecision(std::numeric_limits<double>::max_digits10)
                        << col->data<double>()[r];
                    break;
                case DataType::Int32:
                    out << col->data<int32_t>()[r];
                    break;
                case DataType::Int64:
                case DataType::Timestamp:
                    out << col->data<int64_t>()[r];
                    break;
                case DataType::UInt8:
                case DataType::Bool:
                    out << static_cast<int>(col->data<uint8_t>()[r]);
                    break;
                case DataType::String:
                case DataType::Categorical:
                case DataType::Decimal128:
                    out << col->get_string(r);
                    break;
                case DataType::Vector:
                    out << "\"[vector]\"";
                    break;
            }
            if (c + 1 < num_cols) out << delimiter;
        }
        out << "\n";
    }
}

} // namespace io
} // namespace openkl

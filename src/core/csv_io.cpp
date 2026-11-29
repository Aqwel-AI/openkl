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
#include <charconv>
#include <future>
#include <thread>
#include <system_error>
#include <locale.h>
#include "openkl/core/nulls.hpp"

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

// ----------------------------------------------------------------------------
// Typed, parallel CSV parsing
// ----------------------------------------------------------------------------
// Each column is inferred as int64, then float64, then string (pandas order).
// Empty fields are missing: NaN in numeric columns (an int column with a
// missing value becomes float64, as in pandas) and null in text columns.
// Quoted fields follow RFC 4180 ("" is an escaped quote; newlines allowed).

enum class ColumnKind : uint8_t { Int = 0, Float = 1, String = 2 };

struct ChunkColumn {
    std::vector<int64_t> ints;
    std::vector<double> doubles;
    std::vector<std::string> strings;
    std::vector<uint8_t> valid;  // strings only
};

struct ChunkResult {
    std::vector<ChunkColumn> cols;
    std::vector<ColumnKind> kinds;
    size_t rows = 0;
};

static void unmap_file(const char* data, size_t file_size, int fd) {
#ifdef _WIN32
    (void)file_size;
    UnmapViewOfFile(data);
#else
    munmap(const_cast<char*>(data), file_size);
#endif
    close(fd);
}

template <typename F>
static void run_parallel(size_t count, F&& body) {
    if (count <= 1) {
        for (size_t i = 0; i < count; ++i) body(i);
        return;
    }
    std::vector<std::future<void>> tasks;
    tasks.reserve(count);
    for (size_t i = 0; i < count; ++i) tasks.push_back(std::async(std::launch::async, body, i));
    for (auto& t : tasks) t.get();
}

static inline void trim_blank(const char*& b, const char*& e) {
    while (b < e && (*b == ' ' || *b == '\t')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t')) --e;
}

static bool parse_int64(const char* b, const char* e, int64_t& out) {
    trim_blank(b, e);
    if (b < e && *b == '+') ++b;
    if (b == e || *b == '+' || (*b == '-' && e - b == 1)) return false;
    auto res = std::from_chars(b, e, out);
    return res.ec == std::errc{} && res.ptr == e;
}

// Exact fast path (Clinger): when the decimal significand fits in 53 bits and
// the power of ten is at most 22, both operands are exact doubles and one
// multiply/divide is correctly rounded. Returns false to request the full parser.
static bool parse_float64_fast(const char* b, const char* e, double& out) {
    static const double kPow10[] = {1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                                    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
    const char* p = b;
    bool negative = false;
    if (p < e && (*p == '+' || *p == '-')) { negative = *p == '-'; ++p; }
    uint64_t mantissa = 0;
    int digits = 0, exp10 = 0;
    bool any = false;
    while (p < e && *p >= '0' && *p <= '9') {
        any = true;
        if (mantissa == 0 && *p == '0') { ++p; continue; }  // leading zeros
        if (++digits > 19) return false;
        mantissa = mantissa * 10 + static_cast<uint64_t>(*p - '0');
        ++p;
    }
    if (p < e && *p == '.') {
        ++p;
        while (p < e && *p >= '0' && *p <= '9') {
            any = true;
            if (!(mantissa == 0 && *p == '0')) {
                if (++digits > 19) return false;
                mantissa = mantissa * 10 + static_cast<uint64_t>(*p - '0');
            }
            --exp10;
            ++p;
        }
    }
    if (!any) return false;
    if (p < e && (*p == 'e' || *p == 'E')) {
        ++p;
        bool exp_negative = false;
        if (p < e && (*p == '+' || *p == '-')) { exp_negative = *p == '-'; ++p; }
        if (p == e) return false;
        int value = 0;
        while (p < e && *p >= '0' && *p <= '9') {
            if (value > 10000) return false;
            value = value * 10 + (*p - '0');
            ++p;
        }
        exp10 += exp_negative ? -value : value;
    }
    if (p != e) return false;  // trailing characters: let the full parser decide
    if (mantissa > (1ULL << 53)) return false;
    double value = static_cast<double>(mantissa);
    if (mantissa == 0) value = 0.0;
    else if (exp10 < 0) { if (exp10 < -22) return false; value /= kPow10[-exp10]; }
    else if (exp10 > 0) { if (exp10 > 22) return false; value *= kPow10[exp10]; }
    out = negative ? -value : value;
    return true;
}

static bool parse_float64(const char* b, const char* e, double& out) {
    trim_blank(b, e);
    if (b == e) return false;
    if (parse_float64_fast(b, e, out)) return true;
    for (const char* p = b; p < e; ++p) {
        if (*p == 'x' || *p == 'X') return false;  // no hex floats
    }
    char small[128];
    std::string large;
    const size_t n = static_cast<size_t>(e - b);
    const char* text;
    if (n < sizeof(small)) {
        std::memcpy(small, b, n);
        small[n] = '\0';
        text = small;
    } else {
        large.assign(b, e);
        text = large.c_str();
    }
#if defined(OPENKL_HAS_FLOAT_FROM_CHARS) || !defined(__APPLE__)
    auto res = std::from_chars(text, text + n, out);
    return res.ec == std::errc{} && res.ptr == text + n;
#else
    // Older Apple libc++: strtod_l with a dedicated C locale.
    static locale_t c_locale = [] {
        locale_t result = newlocale(LC_NUMERIC_MASK, "C", nullptr);
        if (!result) throw std::runtime_error("Unable to create C numeric locale");
        return result;
    }();
    char* parsed_end = nullptr;
    out = strtod_l(text, &parsed_end, c_locale);
    return parsed_end == text + n;
#endif
}

// Reads one field starting at p. Returns the position after the field's
// terminator; sets row_done when the terminator ended the row (or input).
// Quoted fields with escaped quotes are unescaped into `scratch`.
static const char* next_field(const char* p, const char* end, char delimiter,
                              const char*& fb, const char*& fe, std::string& scratch,
                              bool& row_done) {
    row_done = false;
    if (p < end && *p == '"') {
        ++p;
        const char* start = p;
        bool escaped = false;
        while (p < end) {
            if (*p == '"') {
                if (p + 1 < end && p[1] == '"') { escaped = true; p += 2; continue; }
                break;
            }
            ++p;
        }
        if (escaped) {
            scratch.clear();
            for (const char* q = start; q < p; ++q) {
                scratch.push_back(*q);
                if (*q == '"' && q + 1 < p && q[1] == '"') ++q;
            }
            fb = scratch.data();
            fe = scratch.data() + scratch.size();
        } else {
            fb = start;
            fe = p;
        }
        if (p < end) ++p;  // closing quote
        // Skip anything between the closing quote and the terminator.
        while (p < end && *p != delimiter && *p != '\n' && *p != '\r') ++p;
    } else {
        fb = p;
        while (p < end && *p != delimiter && *p != '\n' && *p != '\r') ++p;
        fe = p;
    }
    if (p >= end) { row_done = true; return p; }
    if (*p == delimiter) return p + 1;
    row_done = true;
    if (*p == '\r') ++p;
    if (p < end && *p == '\n') ++p;
    return p;
}

static ChunkResult parse_chunk(const char* begin, const char* end, char delimiter,
                               const std::vector<int>& source_to_active, size_t num_active,
                               std::vector<uint8_t> force_string) {
    while (true) {
        ChunkResult out;
        out.cols.resize(num_active);
        out.kinds.assign(num_active, ColumnKind::Int);
        for (size_t k = 0; k < num_active; ++k) {
            if (force_string[k]) out.kinds[k] = ColumnKind::String;
        }
        bool restart = false;
        std::vector<uint8_t> seen(num_active, 0);
        std::string scratch;
        const char* p = begin;
        while (p < end && !restart) {
            if (*p == '\n' || *p == '\r') { ++p; continue; }  // blank lines are skipped
            std::fill(seen.begin(), seen.end(), 0);
            size_t source = 0;
            bool row_done = false;
            while (!row_done) {
                const char* fb;
                const char* fe;
                p = next_field(p, end, delimiter, fb, fe, scratch, row_done);
                const int k = source < source_to_active.size() ? source_to_active[source] : -1;
                ++source;
                if (k < 0) continue;
                seen[k] = 1;
                ChunkColumn& col = out.cols[k];
                ColumnKind& kind = out.kinds[k];
                const bool missing = fb == fe;
                if (kind == ColumnKind::String) {
                    col.strings.emplace_back(fb, fe);
                    col.valid.push_back(missing ? 0 : 1);
                    continue;
                }
                if (missing) {
                    if (kind == ColumnKind::Int) {
                        col.doubles.reserve(col.ints.size() + 1);
                        for (int64_t v : col.ints) col.doubles.push_back(static_cast<double>(v));
                        col.ints.clear();
                        kind = ColumnKind::Float;
                    }
                    col.doubles.push_back(std::numeric_limits<double>::quiet_NaN());
                    continue;
                }
                if (kind == ColumnKind::Int) {
                    int64_t iv;
                    if (parse_int64(fb, fe, iv)) { col.ints.push_back(iv); continue; }
                    double dv;
                    if (parse_float64(fb, fe, dv)) {
                        col.doubles.reserve(col.ints.size() + 1);
                        for (int64_t v : col.ints) col.doubles.push_back(static_cast<double>(v));
                        col.ints.clear();
                        col.doubles.push_back(dv);
                        kind = ColumnKind::Float;
                        continue;
                    }
                } else {
                    double dv;
                    if (parse_float64(fb, fe, dv)) { col.doubles.push_back(dv); continue; }
                }
                // Text in a numeric column: re-read this chunk with the column as text.
                force_string[k] = 1;
                restart = true;
                break;
            }
            if (restart) break;
            // Columns missing from a short row are missing values.
            for (size_t k = 0; k < num_active; ++k) {
                if (seen[k]) continue;
                ChunkColumn& col = out.cols[k];
                if (out.kinds[k] == ColumnKind::String) {
                    col.strings.emplace_back();
                    col.valid.push_back(0);
                } else {
                    if (out.kinds[k] == ColumnKind::Int) {
                        for (int64_t v : col.ints) col.doubles.push_back(static_cast<double>(v));
                        col.ints.clear();
                        out.kinds[k] = ColumnKind::Float;
                    }
                    col.doubles.push_back(std::numeric_limits<double>::quiet_NaN());
                }
            }
            ++out.rows;
        }
        if (!restart) return out;
    }
}

// Splits [begin, end) into row-aligned ranges for parallel parsing. A quote
// parity prefix tells each range whether it starts inside a quoted field.
static std::vector<std::pair<const char*, const char*>> split_rows(const char* begin, const char* end, char) {
    const size_t size = static_cast<size_t>(end - begin);
    size_t chunks = 1;
    if (size >= (4u << 20)) {
        chunks = std::min<size_t>(std::max<size_t>(1, std::thread::hardware_concurrency()), 16);
    }
    if (chunks == 1) return {{begin, end}};
    const size_t step = (size + chunks - 1) / chunks;
    std::vector<size_t> quotes(chunks, 0);
    run_parallel(chunks, [&](size_t c) {
        const char* b = begin + std::min(size, c * step);
        const char* e = begin + std::min(size, (c + 1) * step);
        size_t q = 0;
        for (const char* p = b; p < e; ++p) q += (*p == '"');
        quotes[c] = q;
    });
    std::vector<const char*> starts(chunks + 1, end);
    starts[0] = begin;
    size_t parity = 0;
    for (size_t c = 1; c < chunks; ++c) {
        parity += quotes[c - 1];
        const char* p = begin + std::min(size, c * step);
        bool in_quotes = (parity & 1) != 0;
        while (p < end) {
            if (*p == '"') in_quotes = !in_quotes;
            else if (*p == '\n' && !in_quotes) { ++p; break; }
            ++p;
        }
        starts[c] = std::max(p, starts[c - 1]);
    }
    std::vector<std::pair<const char*, const char*>> ranges;
    for (size_t c = 0; c < chunks; ++c) {
        if (starts[c] < starts[c + 1]) ranges.push_back({starts[c], starts[c + 1]});
    }
    if (ranges.empty()) ranges.push_back({begin, end});
    return ranges;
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

    // Header (or first data row when has_header is false).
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
        ptr = line_end;
        if (ptr < end && *ptr == '\r') ++ptr;
        if (ptr < end && *ptr == '\n') ++ptr;
    } else {
        for (size_t i = 0; i < raw_headers.size(); ++i) {
            col_names.push_back("col_" + std::to_string(i));
        }
    }

    const size_t num_cols = col_names.size();
    if (num_cols == 0) {
        unmap_file(data, file_size, fd);
        return Table::create({});
    }

    // Projection: requested columns in request order; unknown names are ignored.
    std::vector<size_t> active_col_indices;
    std::vector<std::string> active_col_names;
    if (!options.columns.empty()) {
        for (const auto& req : options.columns) {
            auto it = std::find(col_names.begin(), col_names.end(), req);
            if (it != col_names.end()) {
                active_col_indices.push_back(static_cast<size_t>(std::distance(col_names.begin(), it)));
                active_col_names.push_back(req);
            }
        }
    } else {
        for (size_t i = 0; i < num_cols; ++i) {
            active_col_indices.push_back(i);
            active_col_names.push_back(col_names[i]);
        }
    }

    std::vector<int> source_to_active(num_cols, -1);
    for (size_t k = 0; k < active_col_indices.size(); ++k) {
        source_to_active[active_col_indices[k]] = static_cast<int>(k);
    }

    auto ranges = split_rows(ptr, end, options.delimiter);
    const size_t num_active = active_col_names.size();

    // Parse every chunk with type inference (int64 -> float64 -> string).
    std::vector<ChunkResult> results(ranges.size());
    run_parallel(ranges.size(), [&](size_t c) {
        std::vector<uint8_t> force_string(num_active, 0);
        results[c] = parse_chunk(ranges[c].first, ranges[c].second, options.delimiter,
                                 source_to_active, num_active, force_string);
    });

    // Final type per column is the widest type seen in any chunk.
    std::vector<ColumnKind> final_kind(num_active, ColumnKind::Int);
    std::vector<uint8_t> any_rows(num_active, 0);
    for (const auto& r : results) {
        for (size_t k = 0; k < num_active; ++k) {
            final_kind[k] = std::max(final_kind[k], r.kinds[k]);
            if (r.rows) any_rows[k] = 1;
        }
    }
    for (size_t k = 0; k < num_active; ++k) {
        if (!any_rows[k]) final_kind[k] = ColumnKind::String;  // header only: no evidence of numbers
    }

    // Chunks that inferred a narrower numeric type for a text column re-read that column as text.
    // Most files need no re-read. Avoid spawning a second set of parser workers in that common case.
    bool needs_string_reread = false;
    for (const auto& result : results) {
        for (size_t k = 0; k < num_active; ++k) {
            if (final_kind[k] == ColumnKind::String && result.kinds[k] != ColumnKind::String) {
                needs_string_reread = true;
                break;
            }
        }
        if (needs_string_reread) break;
    }
    if (needs_string_reread) {
        run_parallel(ranges.size(), [&](size_t c) {
            std::vector<uint8_t> force_string(num_active, 0);
            bool redo = false;
            for (size_t k = 0; k < num_active; ++k) {
                if (final_kind[k] == ColumnKind::String && results[c].kinds[k] != ColumnKind::String) {
                    force_string[k] = 1;
                    redo = true;
                }
            }
            if (redo) {
                ChunkResult again = parse_chunk(ranges[c].first, ranges[c].second, options.delimiter,
                                                source_to_active, num_active, force_string);
                for (size_t k = 0; k < num_active; ++k) {
                    if (force_string[k]) results[c].cols[k] = std::move(again.cols[k]), results[c].kinds[k] = ColumnKind::String;
                }
            }
        });
    }

    unmap_file(data, file_size, fd);

    std::vector<std::shared_ptr<Column>> result_columns;
    result_columns.reserve(num_active);
    for (size_t k = 0; k < num_active; ++k) {
        size_t total = 0;
        for (const auto& r : results) total += r.rows;
        const std::string& name = active_col_names[k];
        if (final_kind[k] == ColumnKind::Int) {
            if (options.device == DeviceType::CPU) {
                auto column = Column::create(DataType::Int64, total, options.device, name);
                int64_t* values = column->data<int64_t>();
                size_t offset = 0;
                for (const auto& r : results) {
                    const auto& chunk = r.cols[k].ints;
                    if (!chunk.empty()) std::copy(chunk.begin(), chunk.end(), values + offset);
                    offset += chunk.size();
                }
                result_columns.push_back(std::move(column));
            } else {
                std::vector<int64_t> values;
                values.reserve(total);
                for (const auto& r : results) values.insert(values.end(), r.cols[k].ints.begin(), r.cols[k].ints.end());
                result_columns.push_back(Column::from_vector(values, options.device, name));
            }
        } else if (final_kind[k] == ColumnKind::Float) {
            if (options.device == DeviceType::CPU) {
                auto column = Column::create(DataType::Float64, total, options.device, name);
                double* values = column->data<double>();
                size_t offset = 0;
                for (const auto& r : results) {
                    const auto& col = r.cols[k];
                    if (r.kinds[k] == ColumnKind::Int) {
                        if (!col.ints.empty()) {
                            std::transform(col.ints.begin(), col.ints.end(), values + offset,
                                           [](int64_t value) { return static_cast<double>(value); });
                        }
                        offset += col.ints.size();
                    } else {
                        if (!col.doubles.empty()) {
                            std::copy(col.doubles.begin(), col.doubles.end(), values + offset);
                        }
                        offset += col.doubles.size();
                    }
                }
                result_columns.push_back(std::move(column));
            } else {
                std::vector<double> values;
                values.reserve(total);
                for (const auto& r : results) {
                    const auto& col = r.cols[k];
                    if (r.kinds[k] == ColumnKind::Int) {
                        for (int64_t v : col.ints) values.push_back(static_cast<double>(v));
                    } else {
                        values.insert(values.end(), col.doubles.begin(), col.doubles.end());
                    }
                }
                result_columns.push_back(Column::from_vector(values, options.device, name));
            }
        } else {
            std::vector<std::string> values;
            values.reserve(total);
            std::vector<uint8_t> valid;
            valid.reserve(total);
            bool has_missing = false;
            for (auto& r : results) {
                auto& col = r.cols[k];
                for (size_t i = 0; i < col.strings.size(); ++i) {
                    values.push_back(std::move(col.strings[i]));
                    valid.push_back(col.valid[i]);
                    has_missing |= !col.valid[i];
                }
            }
            auto column = Column::from_strings(values, options.device, name);
            if (has_missing) {
                auto bitmap = nulls::create_null_bitmap(values.size(), true, DeviceType::CPU);
                for (size_t i = 0; i < valid.size(); ++i) {
                    if (!valid[i]) nulls::set_null_bit(bitmap->as<uint8_t>(), i, false);
                }
                column->set_null_bitmap(std::move(bitmap));
            }
            result_columns.push_back(column);
        }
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

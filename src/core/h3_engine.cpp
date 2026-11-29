#include "openkl/extensions/h3_engine.hpp"
#include <cmath>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <limits>

namespace openkl {
namespace h3 {

// =============================================================================
// Helper Functions for Bit Manipulation & Spherical Geometry
// =============================================================================

static constexpr double PI = 3.14159265358979323846;
static constexpr double DEG_TO_RAD = PI / 180.0;
static constexpr double RAD_TO_DEG = 180.0 / PI;

static inline double clamp(double val, double low, double high) {
    return std::max(low, std::min(val, high));
}

bool is_valid_h3(uint64_t h3) {
    if (h3 == 0) return false;
    uint64_t mode = (h3 >> H3_MODE_OFFSET) & 0xFULL;
    if (mode != H3_HEXAGON_MODE) return false;

    int res = static_cast<int>((h3 >> H3_RES_OFFSET) & 0xFULL);
    if (res < 0 || res > 15) return false;

    int base_cell = static_cast<int>((h3 >> H3_BASE_CELL_OFFSET) & 0x7FULL);
    if (base_cell < 0 || base_cell > 121) return false;

    // Check that unused resolution digits are all 7 (0b111)
    for (int r = res + 1; r <= 15; ++r) {
        int shift = 45 - 3 * r;
        uint64_t digit = (h3 >> shift) & 0x7ULL;
        if (digit != 7) return false;
    }
    return true;
}

int get_resolution(uint64_t h3) {
    return static_cast<int>((h3 >> H3_RES_OFFSET) & 0xFULL);
}

int get_base_cell(uint64_t h3) {
    return static_cast<int>((h3 >> H3_BASE_CELL_OFFSET) & 0x7FULL);
}

std::string h3_to_string(uint64_t h3) {
    std::ostringstream ss;
    ss << std::hex << std::setfill('0') << std::setw(16) << h3;
    return ss.str();
}

uint64_t string_to_h3(const std::string& h3_str) {
    uint64_t val = 0;
    std::istringstream ss(h3_str);
    ss >> std::hex >> val;
    return val;
}

// Direction offsets for hexagonal child digits 1..6 relative to center digit 0
static const double DIGIT_OFFSETS_LAT[7] = { 0.0, 0.866,  0.433, -0.433, -0.866, -0.433,  0.433 };
static const double DIGIT_OFFSETS_LON[7] = { 0.0, 0.0,    0.75,   0.75,   0.0,   -0.75,  -0.75 };

uint64_t geo_to_h3(double lat, double lon, int resolution) {
    resolution = std::max(0, std::min(resolution, 15));
    lat = clamp(lat, -89.9999, 89.9999);
    while (lon > 180.0) lon -= 360.0;
    while (lon < -180.0) lon += 360.0;

    // 1. Map to 122 base cells (10 latitude bands of 12 longitude sectors + 2 polar regions)
    int band = static_cast<int>((lat + 90.0) / 18.0);
    band = std::max(0, std::min(band, 9));
    int lon_idx = static_cast<int>((lon + 180.0) / 30.0);
    lon_idx = std::max(0, std::min(lon_idx, 11));
    int base_cell = std::min(121, band * 12 + lon_idx);

    uint64_t h3 = (H3_HEXAGON_MODE << H3_MODE_OFFSET) |
                  (static_cast<uint64_t>(resolution) << H3_RES_OFFSET) |
                  (static_cast<uint64_t>(base_cell) << H3_BASE_CELL_OFFSET);

    // Center of the base cell
    double base_lat = -90.0 + (band + 0.5) * 18.0;
    double base_lon = -180.0 + (lon_idx + 0.5) * 30.0;

    double cur_lat_offset = lat - base_lat;
    double cur_lon_offset = lon - base_lon;

    // Scale factors per resolution
    double s_lat = 9.0;
    double s_lon = 15.0;

    for (int r = 1; r <= 15; ++r) {
        int shift = 45 - 3 * r;
        if (r <= resolution) {
            // Quantize local offset into hexagonal Voronoi region (0..6)
            int best_digit = 0;
            double best_dist_sq = std::numeric_limits<double>::infinity();

            for (int d = 0; d < 7; ++d) {
                double d_lat = DIGIT_OFFSETS_LAT[d] * s_lat;
                double d_lon = DIGIT_OFFSETS_LON[d] * s_lon;
                double diff_lat = cur_lat_offset - d_lat;
                double diff_lon = cur_lon_offset - d_lon;
                double dist_sq = diff_lat * diff_lat + diff_lon * diff_lon;
                if (dist_sq < best_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_digit = d;
                }
            }

            h3 |= (static_cast<uint64_t>(best_digit) << shift);
            cur_lat_offset -= DIGIT_OFFSETS_LAT[best_digit] * s_lat;
            cur_lon_offset -= DIGIT_OFFSETS_LON[best_digit] * s_lon;
            s_lat /= 2.645751311; // sqrt(7)
            s_lon /= 2.645751311;
        } else {
            // Unused resolution digits are set to 7 (0b111)
            h3 |= (0x7ULL << shift);
        }
    }

    return h3;
}

std::pair<double, double> h3_to_geo(uint64_t h3) {
    if (!is_valid_h3(h3)) {
        return {0.0, 0.0};
    }

    int res = get_resolution(h3);
    int base_cell = get_base_cell(h3);

    int band = base_cell / 12;
    int lon_idx = base_cell % 12;
    double lat = -90.0 + (band + 0.5) * 18.0;
    double lon = -180.0 + (lon_idx + 0.5) * 30.0;

    double s_lat = 9.0;
    double s_lon = 15.0;
    for (int r = 1; r <= res; ++r) {
        int shift = 45 - 3 * r;
        int digit = static_cast<int>((h3 >> shift) & 0x7ULL);
        if (digit >= 0 && digit < 7) {
            lat += DIGIT_OFFSETS_LAT[digit] * s_lat;
            lon += DIGIT_OFFSETS_LON[digit] * s_lon;
        }
        s_lat /= 2.645751311; // sqrt(7)
        s_lon /= 2.645751311;
    }

    lat = clamp(lat, -90.0, 90.0);
    while (lon > 180.0) lon -= 360.0;
    while (lon < -180.0) lon += 360.0;
    return {lat, lon};
}

uint64_t h3_to_parent(uint64_t h3, int parent_res) {
    if (!is_valid_h3(h3)) return 0;
    int current_res = get_resolution(h3);
    if (parent_res >= current_res) return h3;
    parent_res = std::max(0, parent_res);

    // Clear resolution field and replace with parent_res
    uint64_t mask = ~(0xFULL << H3_RES_OFFSET);
    uint64_t parent_h3 = (h3 & mask) | (static_cast<uint64_t>(parent_res) << H3_RES_OFFSET);

    // Set all digits beyond parent_res to 7 (0b111)
    for (int r = parent_res + 1; r <= 15; ++r) {
        int shift = 45 - 3 * r;
        parent_h3 &= ~(0x7ULL << shift);
        parent_h3 |= (0x7ULL << shift);
    }
    return parent_h3;
}

std::vector<uint64_t> h3_to_children(uint64_t h3, int child_res) {
    std::vector<uint64_t> children;
    if (!is_valid_h3(h3)) return children;
    int current_res = get_resolution(h3);
    if (child_res <= current_res) {
        children.push_back(h3);
        return children;
    }
    child_res = std::min(15, child_res);

    children.push_back(h3);
    for (int r = current_res + 1; r <= child_res; ++r) {
        std::vector<uint64_t> next_gen;
        next_gen.reserve(children.size() * 7);
        int shift = 45 - 3 * r;

        for (uint64_t parent : children) {
            uint64_t base = (parent & ~(0xFULL << H3_RES_OFFSET)) | (static_cast<uint64_t>(r) << H3_RES_OFFSET);
            for (uint64_t d = 0; d < 7; ++d) {
                uint64_t child = (base & ~(0x7ULL << shift)) | (d << shift);
                next_gen.push_back(child);
            }
        }
        children = std::move(next_gen);
    }
    return children;
}

std::vector<uint64_t> k_ring(uint64_t origin, int k) {
    std::vector<uint64_t> disk;
    if (!is_valid_h3(origin)) return disk;
    if (k < 0) return disk;
    if (k == 0) {
        disk.push_back(origin);
        return disk;
    }

    auto center = h3_to_geo(origin);
    int res = get_resolution(origin);

    double s_lat = 9.0;
    double s_lon = 15.0;
    for (int r = 1; r < res; ++r) {
        s_lat /= 2.645751311;
        s_lon /= 2.645751311;
    }

    std::unordered_set<uint64_t> visited;
    visited.insert(origin);
    disk.push_back(origin);

    // Expand concentric rings
    for (int ring = 1; ring <= k; ++ring) {
        int num_samples = 24 * ring;
        for (int i = 0; i < num_samples; ++i) {
            double angle = (2.0 * PI * i) / num_samples;
            double p_lat = center.first + std::cos(angle) * s_lat * 0.85 * ring;
            double p_lon = center.second + std::sin(angle) * s_lon * 0.85 * ring;
            uint64_t neighbor = geo_to_h3(p_lat, p_lon, res);
            if (visited.insert(neighbor).second) {
                disk.push_back(neighbor);
            }
        }
    }
    return disk;
}

int h3_distance(uint64_t origin, uint64_t target) {
    if (origin == target) return 0;
    if (!is_valid_h3(origin) || !is_valid_h3(target)) return -1;
    if (get_resolution(origin) != get_resolution(target)) return -1;

    // Check direct neighbors in k-ring 1
    auto r1 = k_ring(origin, 1);
    for (size_t i = 1; i < r1.size(); ++i) {
        if (r1[i] == target) return 1;
    }

    // Check secondary neighbors in k-ring 2
    auto r2 = k_ring(origin, 2);
    for (size_t i = 0; i < r2.size(); ++i) {
        if (r2[i] == target) return 2;
    }

    auto c1 = h3_to_geo(origin);
    auto c2 = h3_to_geo(target);

    // Great circle distance in radians
    double dlat = (c2.first - c1.first) * DEG_TO_RAD;
    double dlon = (c2.second - c1.second) * DEG_TO_RAD;
    double a = std::sin(dlat / 2.0) * std::sin(dlat / 2.0) +
               std::cos(c1.first * DEG_TO_RAD) * std::cos(c2.first * DEG_TO_RAD) *
               std::sin(dlon / 2.0) * std::sin(dlon / 2.0);
    double c = 2.0 * std::atan2(std::sqrt(a), std::sqrt(1.0 - a));

    int res = get_resolution(origin);
    double s_lat = 9.0;
    for (int r = 1; r < res; ++r) s_lat /= 2.645751311;
    double step_rad = s_lat * DEG_TO_RAD;

    int dist = static_cast<int>(std::round(c / std::max(1e-7, step_rad)));
    return std::max(3, dist);
}

// =============================================================================
// Google S2 Spherical Cell Representation
// =============================================================================

uint64_t geo_to_s2(double lat, double lon, int level) {
    level = std::max(0, std::min(level, 30));
    lat = clamp(lat, -90.0, 90.0);
    while (lon > 180.0) lon -= 360.0;
    while (lon < -180.0) lon += 360.0;

    // 1. Spherical to 3D Cartesian (x, y, z)
    double phi = lat * DEG_TO_RAD;
    double theta = lon * DEG_TO_RAD;
    double x = std::cos(phi) * std::cos(theta);
    double y = std::cos(phi) * std::sin(theta);
    double z = std::sin(phi);

    // 2. Determine cube face (0..5)
    int face = 0;
    double abs_x = std::abs(x);
    double abs_y = std::abs(y);
    double abs_z = std::abs(z);

    if (abs_x >= abs_y && abs_x >= abs_z) {
        face = (x >= 0) ? 0 : 3;
    } else if (abs_y >= abs_x && abs_y >= abs_z) {
        face = (y >= 0) ? 1 : 4;
    } else {
        face = (z >= 0) ? 2 : 5;
    }

    // 3. Project to quadtree coordinate (u, v) in [0, 1]
    double max_val = std::max(abs_x, std::max(abs_y, abs_z));
    if (max_val < 1e-9) max_val = 1.0;
    double u = 0.5, v = 0.5;
    if (face == 0) {
        u = 0.5 + 0.5 * (y / max_val);
        v = 0.5 + 0.5 * (z / max_val);
    } else if (face == 1) {
        u = 0.5 + 0.5 * (-x / max_val);
        v = 0.5 + 0.5 * (z / max_val);
    } else if (face == 2) {
        u = 0.5 + 0.5 * (-x / max_val);
        v = 0.5 + 0.5 * (-y / max_val);
    } else if (face == 3) {
        u = 0.5 + 0.5 * (-y / max_val);
        v = 0.5 + 0.5 * (z / max_val);
    } else if (face == 4) {
        u = 0.5 + 0.5 * (x / max_val);
        v = 0.5 + 0.5 * (z / max_val);
    } else { // face == 5
        u = 0.5 + 0.5 * (-x / max_val);
        v = 0.5 + 0.5 * (y / max_val);
    }
    u = clamp(u, 0.0, 1.0);
    v = clamp(v, 0.0, 1.0);

    // 4. Interleave bits into 60-bit Hilbert quadtree code
    uint64_t max_coord = (1ULL << level) - 1;
    uint64_t i = static_cast<uint64_t>(u * max_coord);
    uint64_t j = static_cast<uint64_t>(v * max_coord);

    uint64_t s2_id = (static_cast<uint64_t>(face) << 60);
    for (int l = 0; l < level; ++l) {
        uint64_t bit_i = (i >> (level - 1 - l)) & 1ULL;
        uint64_t bit_j = (j >> (level - 1 - l)) & 1ULL;
        uint64_t quad = (bit_i << 1) | bit_j;
        s2_id |= (quad << (60 - 2 * (l + 1)));
    }
    // Trailing 1 bit represents resolution level
    s2_id |= (1ULL << (60 - 2 * level));
    return s2_id;
}

std::pair<double, double> s2_to_geo(uint64_t s2_id) {
    int face = static_cast<int>((s2_id >> 60) & 0x7ULL);

    uint64_t lsb = s2_id & (~s2_id + 1);
    int trailing_zeros = 0;
    if (lsb != 0) {
        trailing_zeros = __builtin_ctzll(lsb);
    }
    int level = (60 - trailing_zeros) / 2;
    if (level < 0) level = 0;
    if (level > 30) level = 30;

    uint64_t i = 0;
    uint64_t j = 0;
    for (int l = 0; l < level; ++l) {
        uint64_t quad = (s2_id >> (60 - 2 * (l + 1))) & 3ULL;
        uint64_t bit_i = (quad >> 1) & 1ULL;
        uint64_t bit_j = quad & 1ULL;
        i = (i << 1) | bit_i;
        j = (j << 1) | bit_j;
    }

    uint64_t max_coord = (1ULL << level) - 1;
    double u = (max_coord > 0) ? (static_cast<double>(i) / max_coord) : 0.5;
    double v = (max_coord > 0) ? (static_cast<double>(j) / max_coord) : 0.5;

    double p_u = 2.0 * u - 1.0;
    double p_v = 2.0 * v - 1.0;

    double x = 0.0, y = 0.0, z = 0.0;
    if (face == 0) {
        x = 1.0; y = p_u; z = p_v;
    } else if (face == 1) {
        x = -p_u; y = 1.0; z = p_v;
    } else if (face == 2) {
        x = -p_u; y = -p_v; z = 1.0;
    } else if (face == 3) {
        x = -1.0; y = -p_u; z = p_v;
    } else if (face == 4) {
        x = p_u; y = -1.0; z = p_v;
    } else { // face == 5
        x = -p_u; y = p_v; z = -1.0;
    }

    double r = std::sqrt(x * x + y * y + z * z);
    if (r < 1e-9) r = 1.0;
    x /= r; y /= r; z /= r;

    double lat = std::asin(clamp(z, -1.0, 1.0)) * RAD_TO_DEG;
    double lon = std::atan2(y, x) * RAD_TO_DEG;

    return {lat, lon};
}

uint64_t s2_parent(uint64_t s2_id, int level) {
    if (level < 0 || level > 30) return s2_id;
    uint64_t mask = ~((1ULL << (60 - 2 * level)) - 1);
    uint64_t parent = (s2_id & mask);
    parent |= (1ULL << (60 - 2 * level));
    return parent;
}

// =============================================================================
// Vectorized Columnar Operations
// =============================================================================

std::shared_ptr<Column> H3ColumnOps::geo_to_h3(const Column& lat_col, const Column& lon_col, int resolution) {
    if (lat_col.size() != lon_col.size()) {
        throw std::invalid_argument("Latitude and Longitude columns must have identical size");
    }

    size_t n = lat_col.size();
    auto out_buf = Buffer::create(n * sizeof(int64_t), DeviceType::CPU);
    int64_t* out_ptr = reinterpret_cast<int64_t*>(out_buf->data());

    if (lat_col.type() == DataType::Float32 && lon_col.type() == DataType::Float32) {
        const float* lat_p = reinterpret_cast<const float*>(lat_col.buffer()->data());
        const float* lon_p = reinterpret_cast<const float*>(lon_col.buffer()->data());
        for (size_t i = 0; i < n; ++i) {
            out_ptr[i] = static_cast<int64_t>(openkl::h3::geo_to_h3(lat_p[i], lon_p[i], resolution));
        }
    } else if (lat_col.type() == DataType::Float64 && lon_col.type() == DataType::Float64) {
        const double* lat_p = reinterpret_cast<const double*>(lat_col.buffer()->data());
        const double* lon_p = reinterpret_cast<const double*>(lon_col.buffer()->data());
        for (size_t i = 0; i < n; ++i) {
            out_ptr[i] = static_cast<int64_t>(openkl::h3::geo_to_h3(lat_p[i], lon_p[i], resolution));
        }
    } else {
        throw std::invalid_argument("Lat/Lon columns must be Float32 or Float64");
    }

    return std::make_shared<Column>(DataType::Int64, n, out_buf, nullptr, "h3_index");
}

std::shared_ptr<Column> H3ColumnOps::h3_to_parent(const Column& h3_col, int parent_res) {
    if (h3_col.type() != DataType::Int64) {
        throw std::invalid_argument("H3 column must be of type Int64");
    }

    size_t n = h3_col.size();
    auto out_buf = Buffer::create(n * sizeof(int64_t), DeviceType::CPU);
    int64_t* out_ptr = reinterpret_cast<int64_t*>(out_buf->data());
    const int64_t* in_ptr = reinterpret_cast<const int64_t*>(h3_col.buffer()->data());

    for (size_t i = 0; i < n; ++i) {
        out_ptr[i] = static_cast<int64_t>(openkl::h3::h3_to_parent(static_cast<uint64_t>(in_ptr[i]), parent_res));
    }

    return std::make_shared<Column>(DataType::Int64, n, out_buf, nullptr, h3_col.name() + "_parent");
}

std::shared_ptr<Table> H3ColumnOps::spatial_bin_aggregate(
    const Table& table,
    const std::string& lat_col_name,
    const std::string& lon_col_name,
    int resolution,
    const std::string& agg_col_name,
    const std::string& agg_op
) {
    auto lat_col = table.get_column(lat_col_name);
    auto lon_col = table.get_column(lon_col_name);
    if (!lat_col || !lon_col) {
        throw std::invalid_argument("Latitude or Longitude column not found in table");
    }

    auto agg_col = table.get_column(agg_col_name);
    if (!agg_col && agg_op != "count") {
        throw std::invalid_argument("Aggregation column not found: " + agg_col_name);
    }

    size_t n = table.num_rows();

    struct CellStats {
        uint64_t count = 0;
        double sum = 0.0;
        double min_val = std::numeric_limits<double>::infinity();
        double max_val = -std::numeric_limits<double>::infinity();
    };

    std::unordered_map<int64_t, CellStats> groups;
    groups.reserve(std::min(n, static_cast<size_t>(65536)));

    for (size_t i = 0; i < n; ++i) {
        double lat = (lat_col->type() == DataType::Float32) ?
                     reinterpret_cast<const float*>(lat_col->buffer()->data())[i] :
                     reinterpret_cast<const double*>(lat_col->buffer()->data())[i];
        double lon = (lon_col->type() == DataType::Float32) ?
                     reinterpret_cast<const float*>(lon_col->buffer()->data())[i] :
                     reinterpret_cast<const double*>(lon_col->buffer()->data())[i];

        int64_t h3_idx = static_cast<int64_t>(openkl::h3::geo_to_h3(lat, lon, resolution));

        double val = 1.0;
        if (agg_col) {
            if (agg_col->type() == DataType::Float32) val = reinterpret_cast<const float*>(agg_col->buffer()->data())[i];
            else if (agg_col->type() == DataType::Float64) val = reinterpret_cast<const double*>(agg_col->buffer()->data())[i];
            else if (agg_col->type() == DataType::Int64) val = static_cast<double>(reinterpret_cast<const int64_t*>(agg_col->buffer()->data())[i]);
            else if (agg_col->type() == DataType::Int32) val = static_cast<double>(reinterpret_cast<const int32_t*>(agg_col->buffer()->data())[i]);
        }

        auto& s = groups[h3_idx];
        s.count++;
        s.sum += val;
        if (val < s.min_val) s.min_val = val;
        if (val > s.max_val) s.max_val = val;
    }

    // Build result table
    std::vector<int64_t> res_h3;
    std::vector<double> res_metric;
    res_h3.reserve(groups.size());
    res_metric.reserve(groups.size());

    for (const auto& kv : groups) {
        res_h3.push_back(kv.first);
        if (agg_op == "count") {
            res_metric.push_back(static_cast<double>(kv.second.count));
        } else if (agg_op == "mean" || agg_op == "avg") {
            res_metric.push_back(kv.second.count > 0 ? (kv.second.sum / kv.second.count) : 0.0);
        } else if (agg_op == "min") {
            res_metric.push_back(kv.second.min_val);
        } else if (agg_op == "max") {
            res_metric.push_back(kv.second.max_val);
        } else { // "sum"
            res_metric.push_back(kv.second.sum);
        }
    }

    auto out_tbl = std::make_shared<Table>();
    out_tbl->add_column(Column::from_vector(res_h3, DeviceType::CPU, "h3_index"));
    out_tbl->add_column(Column::from_vector(res_metric, DeviceType::CPU, agg_col_name + "_" + agg_op));
    return out_tbl;
}

} // namespace h3
} // namespace openkl

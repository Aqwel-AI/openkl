#include "openkl/extensions/geo_engine.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <sstream>

namespace openkl {
namespace geo {

// ==============================================================================
// Haversine Distance Implementations
// ==============================================================================

double haversine_distance(double lat1, double lon1, double lat2, double lon2) {
    double dlat = deg_to_rad(lat2 - lat1);
    double dlon = deg_to_rad(lon2 - lon1);
    double rlat1 = deg_to_rad(lat1);
    double rlat2 = deg_to_rad(lat2);

    double a = std::sin(dlat * 0.5) * std::sin(dlat * 0.5) +
               std::cos(rlat1) * std::cos(rlat2) *
               std::sin(dlon * 0.5) * std::sin(dlon * 0.5);

    double c = 2.0 * std::atan2(std::sqrt(a), std::sqrt(std::max(0.0, 1.0 - a)));
    return EARTH_RADIUS_KM * c;
}

void haversine_distance_vector(const double* lats1, const double* lons1,
                               const double* lats2, const double* lons2,
                               double* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = haversine_distance(lats1[i], lons1[i], lats2[i], lons2[i]);
    }
}

void haversine_distance_scalar(const double* lats, const double* lons,
                               double origin_lat, double origin_lon,
                               double* out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = haversine_distance(lats[i], lons[i], origin_lat, origin_lon);
    }
}

// ==============================================================================
// Point-in-Polygon (Ray Casting)
// ==============================================================================

bool point_in_polygon(double lat, double lon, const std::vector<GeoPoint>& polygon) {
    if (polygon.size() < 3) return false;

    bool inside = false;
    size_t n = polygon.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        double xi = polygon[i].lon, yi = polygon[i].lat;
        double xj = polygon[j].lon, yj = polygon[j].lat;

        bool intersect = ((yi > lat) != (yj > lat)) &&
                         (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi);
        if (intersect) {
            inside = !inside;
        }
    }
    return inside;
}

std::shared_ptr<Column> point_in_polygon_mask(const Column& lat_col,
                                              const Column& lon_col,
                                              const std::vector<GeoPoint>& polygon) {
    size_t n = lat_col.size();
    if (lon_col.size() != n) {
        throw std::invalid_argument("Latitude and longitude column size mismatch");
    }

    const double* lats = lat_col.data<double>();
    const double* lons = lon_col.data<double>();

    std::vector<uint8_t> mask(n, 0);
    for (size_t i = 0; i < n; ++i) {
        mask[i] = point_in_polygon(lats[i], lons[i], polygon) ? 1 : 0;
    }

    return Column::from_vector<uint8_t>(mask, DeviceType::CPU, "pip_mask");
}

// ==============================================================================
// Geohash Encoding
// ==============================================================================

static const char BASE32_CHARS[] = "0123456789bcdefghjkmnpqrstuvwxyz";

std::string geohash_encode(double lat, double lon, int precision) {
    if (precision <= 0) precision = 7;
    if (precision > 12) precision = 12;

    double min_lat = -90.0, max_lat = 90.0;
    double min_lon = -180.0, max_lon = 180.0;

    std::string geohash = "";
    geohash.reserve(precision);

    int bits = 0;
    int ch = 0;
    bool is_even = true;

    while (static_cast<int>(geohash.size()) < precision) {
        if (is_even) {
            double mid = (min_lon + max_lon) / 2.0;
            if (lon >= mid) {
                ch |= (1 << (4 - bits));
                min_lon = mid;
            } else {
                max_lon = mid;
            }
        } else {
            double mid = (min_lat + max_lat) / 2.0;
            if (lat >= mid) {
                ch |= (1 << (4 - bits));
                min_lat = mid;
            } else {
                max_lat = mid;
            }
        }
        is_even = !is_even;
        bits++;

        if (bits == 5) {
            geohash.push_back(BASE32_CHARS[ch]);
            bits = 0;
            ch = 0;
        }
    }

    return geohash;
}

std::vector<std::string> geohash_encode_vector(const double* lats, const double* lons,
                                              size_t n, int precision) {
    std::vector<std::string> result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        result.push_back(geohash_encode(lats[i], lons[i], precision));
    }
    return result;
}

// ==============================================================================
// SpatialGridIndex Implementation
// ==============================================================================

SpatialGridIndex::SpatialGridIndex(double cell_size_km)
    : cell_size_km_(cell_size_km > 0.01 ? cell_size_km : 1.0) {}

int64_t SpatialGridIndex::hash_cell(int32_t cell_lat, int32_t cell_lon) const {
    return (static_cast<int64_t>(cell_lat) << 32) ^ static_cast<uint32_t>(cell_lon);
}

void SpatialGridIndex::lat_lon_to_cell(double lat, double lon, int32_t& cell_lat, int32_t& cell_lon) const {
    // 1 deg lat ~ 111.0 km
    double deg_lat_size = cell_size_km_ / 111.0;
    cell_lat = static_cast<int32_t>(std::floor((lat + 90.0) / deg_lat_size));

    double rad = deg_to_rad(lat);
    double cos_lat = std::max(0.01, std::cos(rad));
    double deg_lon_size = cell_size_km_ / (111.0 * cos_lat);
    cell_lon = static_cast<int32_t>(std::floor((lon + 180.0) / deg_lon_size));
}

void SpatialGridIndex::insert(size_t row_id, double lat, double lon) {
    int32_t c_lat = 0, c_lon = 0;
    lat_lon_to_cell(lat, lon, c_lat, c_lon);
    int64_t key = hash_cell(c_lat, c_lon);
    grid_[key].push_back(row_id);
    ++point_count_;
}

void SpatialGridIndex::build(const Column& lat_col, const Column& lon_col) {
    clear();
    size_t n = lat_col.size();
    const double* lats = lat_col.data<double>();
    const double* lons = lon_col.data<double>();

    for (size_t i = 0; i < n; ++i) {
        insert(i, lats[i], lons[i]);
    }
}

std::vector<size_t> SpatialGridIndex::query_radius_candidates(double lat, double lon, double radius_km) const {
    int32_t c_lat = 0, c_lon = 0;
    lat_lon_to_cell(lat, lon, c_lat, c_lon);

    int radius_cells = static_cast<int>(std::ceil(radius_km / cell_size_km_));
    std::vector<size_t> candidates;

    for (int dy = -radius_cells; dy <= radius_cells; ++dy) {
        for (int dx = -radius_cells; dx <= radius_cells; ++dx) {
            int64_t key = hash_cell(c_lat + dy, c_lon + dx);
            auto it = grid_.find(key);
            if (it != grid_.end()) {
                candidates.insert(candidates.end(), it->second.begin(), it->second.end());
            }
        }
    }
    return candidates;
}

void SpatialGridIndex::clear() {
    grid_.clear();
    point_count_ = 0;
}

// ==============================================================================
// Spatial Join Implementation
// ==============================================================================

std::shared_ptr<Table> spatial_join(const Table& left, const Table& right,
                                   const std::string& left_lat, const std::string& left_lon,
                                   const std::string& right_lat, const std::string& right_lon,
                                   double max_distance_km) {
    auto c_left_lat = left.get_column(left_lat);
    auto c_left_lon = left.get_column(left_lon);
    auto c_right_lat = right.get_column(right_lat);
    auto c_right_lon = right.get_column(right_lon);

    if (!c_left_lat || !c_left_lon || !c_right_lat || !c_right_lon) {
        throw std::invalid_argument("Spatial join requires valid lat/lon column names in both tables");
    }

    size_t n_left = left.num_rows();
    size_t n_right = right.num_rows();

    if (n_left == 0 || n_right == 0) {
        return Table::create({});
    }

    const double* l_lats = c_left_lat->data<double>();
    const double* l_lons = c_left_lon->data<double>();
    const double* r_lats = c_right_lat->data<double>();
    const double* r_lons = c_right_lon->data<double>();

    // Build grid index over right table
    SpatialGridIndex grid(std::max(1.0, max_distance_km));
    grid.build(*c_right_lat, *c_right_lon);

    std::vector<uint64_t> matched_left_idx;
    std::vector<uint64_t> matched_right_idx;
    std::vector<double> distances;

    for (size_t i = 0; i < n_left; ++i) {
        double lat1 = l_lats[i];
        double lon1 = l_lons[i];

        auto candidates = grid.query_radius_candidates(lat1, lon1, max_distance_km);
        for (size_t cand_idx : candidates) {
            double lat2 = r_lats[cand_idx];
            double lon2 = r_lons[cand_idx];

            double d = haversine_distance(lat1, lon1, lat2, lon2);
            if (d <= max_distance_km) {
                matched_left_idx.push_back(i);
                matched_right_idx.push_back(cand_idx);
                distances.push_back(d);
            }
        }
    }

    if (matched_left_idx.empty()) {
        return Table::create({});
    }

    // Slice left columns
    std::vector<std::shared_ptr<Column>> out_columns;
    for (size_t c = 0; c < left.num_columns(); ++c) {
        auto col = left.get_column(c);
        std::string out_name = col->name();
        // Check if name collides with right table
        if (right.has_column(out_name)) {
            out_name += "_left";
        }
        if (col->type() == DataType::Float64) {
            std::vector<double> vals(matched_left_idx.size());
            const double* src = col->data<double>();
            for (size_t k = 0; k < matched_left_idx.size(); ++k) {
                vals[k] = src[matched_left_idx[k]];
            }
            out_columns.push_back(Column::from_vector<double>(vals, DeviceType::CPU, out_name));
        } else if (col->type() == DataType::Int32) {
            std::vector<int32_t> vals(matched_left_idx.size());
            const int32_t* src = col->data<int32_t>();
            for (size_t k = 0; k < matched_left_idx.size(); ++k) {
                vals[k] = src[matched_left_idx[k]];
            }
            out_columns.push_back(Column::from_vector<int32_t>(vals, DeviceType::CPU, out_name));
        } else if (col->type() == DataType::Int64) {
            std::vector<int64_t> vals(matched_left_idx.size());
            const int64_t* src = col->data<int64_t>();
            for (size_t k = 0; k < matched_left_idx.size(); ++k) {
                vals[k] = src[matched_left_idx[k]];
            }
            out_columns.push_back(Column::from_vector<int64_t>(vals, DeviceType::CPU, out_name));
        } else if (col->type() == DataType::String) {
            std::vector<std::string> vals(matched_left_idx.size());
            for (size_t k = 0; k < matched_left_idx.size(); ++k) {
                vals[k] = std::string(col->get_string(matched_left_idx[k]));
            }
            out_columns.push_back(Column::from_strings(vals, DeviceType::CPU, out_name));
        }
    }

    // Slice right columns
    for (size_t c = 0; c < right.num_columns(); ++c) {
        auto col = right.get_column(c);
        std::string out_name = col->name();
        if (left.has_column(out_name)) {
            out_name += "_right";
        }
        if (col->type() == DataType::Float64) {
            std::vector<double> vals(matched_right_idx.size());
            const double* src = col->data<double>();
            for (size_t k = 0; k < matched_right_idx.size(); ++k) {
                vals[k] = src[matched_right_idx[k]];
            }
            out_columns.push_back(Column::from_vector<double>(vals, DeviceType::CPU, out_name));
        } else if (col->type() == DataType::Int32) {
            std::vector<int32_t> vals(matched_right_idx.size());
            const int32_t* src = col->data<int32_t>();
            for (size_t k = 0; k < matched_right_idx.size(); ++k) {
                vals[k] = src[matched_right_idx[k]];
            }
            out_columns.push_back(Column::from_vector<int32_t>(vals, DeviceType::CPU, out_name));
        } else if (col->type() == DataType::Int64) {
            std::vector<int64_t> vals(matched_right_idx.size());
            const int64_t* src = col->data<int64_t>();
            for (size_t k = 0; k < matched_right_idx.size(); ++k) {
                vals[k] = src[matched_right_idx[k]];
            }
            out_columns.push_back(Column::from_vector<int64_t>(vals, DeviceType::CPU, out_name));
        } else if (col->type() == DataType::String) {
            std::vector<std::string> vals(matched_right_idx.size());
            for (size_t k = 0; k < matched_right_idx.size(); ++k) {
                vals[k] = std::string(col->get_string(matched_right_idx[k]));
            }
            out_columns.push_back(Column::from_strings(vals, DeviceType::CPU, out_name));
        }
    }

    // Distance column
    out_columns.push_back(Column::from_vector<double>(distances, DeviceType::CPU, "distance_km"));

    return Table::create(out_columns);
}

} // namespace geo
} // namespace openkl

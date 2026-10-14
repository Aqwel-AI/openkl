#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cmath>
#include <unordered_map>

namespace openkl {
namespace geo {

// ==============================================================================
// GeoSpatial Primitives
// ==============================================================================
struct GeoPoint {
    double lat = 0.0;
    double lon = 0.0;

    GeoPoint() = default;
    GeoPoint(double latitude, double longitude) : lat(latitude), lon(longitude) {}
};

struct BoundingBox {
    double min_lat = -90.0;
    double max_lat = 90.0;
    double min_lon = -180.0;
    double max_lon = 180.0;

    BoundingBox() = default;
    BoundingBox(double min_la, double max_la, double min_lo, double max_lo)
        : min_lat(min_la), max_lat(max_la), min_lon(min_lo), max_lon(max_lo) {}

    bool contains(double lat, double lon) const {
        return lat >= min_lat && lat <= max_lat && lon >= min_lon && lon <= max_lon;
    }
};

// ==============================================================================
// Geodesic Distance Computations
// ==============================================================================
constexpr double EARTH_RADIUS_KM = 6371.0088;
constexpr double PI = 3.14159265358979323846;

inline double deg_to_rad(double deg) {
    return deg * (PI / 180.0);
}

// Single-pair Haversine Great-Circle Distance (returns kilometers)
double haversine_distance(double lat1, double lon1, double lat2, double lon2);

// Vectorized Haversine Distance (High-Throughput SIMD loop)
void haversine_distance_vector(const double* lats1, const double* lons1,
                               const double* lats2, const double* lons2,
                               double* out, size_t n);

// Vectorized Distance to Scalar Origin (e.g. radius from distribution center)
void haversine_distance_scalar(const double* lats, const double* lons,
                               double origin_lat, double origin_lon,
                               double* out, size_t n);

// ==============================================================================
// Point-in-Polygon (PIP) Ray Casting
// ==============================================================================
// Ray-casting Jordan Curve algorithm
bool point_in_polygon(double lat, double lon, const std::vector<GeoPoint>& polygon);

// Vectorized Point-in-Polygon mask generation
std::shared_ptr<Column> point_in_polygon_mask(const Column& lat_col,
                                              const Column& lon_col,
                                              const std::vector<GeoPoint>& polygon);

// ==============================================================================
// Vectorized Geohash Encoding & Decoding
// ==============================================================================
std::string geohash_encode(double lat, double lon, int precision = 7);
std::vector<std::string> geohash_encode_vector(const double* lats, const double* lons,
                                              size_t n, int precision = 7);

// ==============================================================================
// Spatial Grid Index & Spatial Join
// ==============================================================================
class SpatialGridIndex {
public:
    explicit SpatialGridIndex(double cell_size_km = 1.0);
    ~SpatialGridIndex() = default;

    void insert(size_t row_id, double lat, double lon);
    void build(const Column& lat_col, const Column& lon_col);

    // Query candidate row indices within distance threshold
    std::vector<size_t> query_radius_candidates(double lat, double lon, double radius_km) const;

    size_t size() const { return point_count_; }
    void clear();

private:
    double cell_size_km_;
    size_t point_count_{0};
    // Map grid coordinate (cell_lat, cell_lon) -> vector of row indices
    std::unordered_map<int64_t, std::vector<size_t>> grid_;

    int64_t hash_cell(int32_t cell_lat, int32_t cell_lon) const;
    void lat_lon_to_cell(double lat, double lon, int32_t& cell_lat, int32_t& cell_lon) const;
};

// Spatial Join: Join left and right tables where distance(left, right) <= max_distance_km
std::shared_ptr<Table> spatial_join(const Table& left, const Table& right,
                                   const std::string& left_lat, const std::string& left_lon,
                                   const std::string& right_lat, const std::string& right_lon,
                                   double max_distance_km);

} // namespace geo
} // namespace openkl

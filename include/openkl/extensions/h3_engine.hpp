#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"

namespace openkl {
namespace h3 {

// H3 Mode constant for hexagonal cells
constexpr uint64_t H3_HEXAGON_MODE = 1ULL;

// Bit shifts for H3 index bit layout (64-bit integer)
constexpr int H3_MODE_OFFSET = 59;
constexpr int H3_RES_OFFSET = 52;
constexpr int H3_BASE_CELL_OFFSET = 45;
constexpr int H3_RES_DIGIT_OFFSET = 3; // 3 bits per child digit (digits 0..6, 7 means unused)

/**
 * Validate an H3 64-bit index.
 */
bool is_valid_h3(uint64_t h3);

/**
 * Get the resolution level (0 to 15) of an H3 index.
 */
int get_resolution(uint64_t h3);

/**
 * Get the icosahedron base cell (0 to 121) of an H3 index.
 */
int get_base_cell(uint64_t h3);

/**
 * Format an H3 64-bit index as standard hexadecimal string (e.g. "8828308281fffff").
 */
std::string h3_to_string(uint64_t h3);

/**
 * Parse an H3 index from a hexadecimal string.
 */
uint64_t string_to_h3(const std::string& h3_str);

/**
 * Convert latitude and longitude in degrees to a 64-bit H3 hexagonal cell index.
 *
 * @param lat Latitude in degrees (-90.0 to 90.0)
 * @param lon Longitude in degrees (-180.0 to 180.0)
 * @param resolution Target resolution level (0 to 15)
 */
uint64_t geo_to_h3(double lat, double lon, int resolution);

/**
 * Convert an H3 index to its center coordinate (latitude, longitude in degrees).
 */
std::pair<double, double> h3_to_geo(uint64_t h3);

/**
 * Get the parent cell of an H3 index at a coarser resolution.
 */
uint64_t h3_to_parent(uint64_t h3, int parent_res);

/**
 * Get all child cells of an H3 index at a finer resolution.
 */
std::vector<uint64_t> h3_to_children(uint64_t h3, int child_res);

/**
 * Compute the k-ring (grid disk) of neighboring cells within radius k around origin.
 */
std::vector<uint64_t> k_ring(uint64_t origin, int k);

/**
 * Calculate the hexagonal grid distance between two H3 cells.
 */
int h3_distance(uint64_t origin, uint64_t target);

// =============================================================================
// Google S2 Spherical Cell Representation
// =============================================================================

/**
 * Convert latitude/longitude to a Google S2 spherical Hilbert quadtree cell ID.
 *
 * @param lat Latitude in degrees
 * @param lon Longitude in degrees
 * @param level S2 level (0 to 30)
 */
uint64_t geo_to_s2(double lat, double lon, int level);

/**
 * Convert an S2 cell ID to its center (latitude, longitude in degrees).
 */
std::pair<double, double> s2_to_geo(uint64_t s2_id);

/**
 * Get the parent S2 cell ID at a coarser level.
 */
uint64_t s2_parent(uint64_t s2_id, int level);

// =============================================================================
// Vectorized Columnar Operations
// =============================================================================

class H3ColumnOps {
public:
    /**
     * Vectorized conversion of latitude and longitude columns into an Int64 H3 index column.
     */
    static std::shared_ptr<Column> geo_to_h3(const Column& lat_col, const Column& lon_col, int resolution);

    /**
     * Vectorized conversion of H3 index column to its parent resolution.
     */
    static std::shared_ptr<Column> h3_to_parent(const Column& h3_col, int parent_res);

    /**
     * Vectorized spatial binning and aggregation:
     * Groups points by H3 cell index and computes statistical aggregates (count, sum, mean, min, max).
     */
    static std::shared_ptr<Table> spatial_bin_aggregate(
        const Table& table,
        const std::string& lat_col_name,
        const std::string& lon_col_name,
        int resolution,
        const std::string& agg_col_name,
        const std::string& agg_op = "count"
    );
};

} // namespace h3
} // namespace openkl

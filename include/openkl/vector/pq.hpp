#pragma once

#include "openkl/ndarray.hpp"
#include "openkl/vector/distance.hpp"
#include <memory>
#include <vector>
#include <cstdint>

namespace openkl {
namespace vector {

/**
 * Phase 247: Product Quantization (PQ) Engine.
 * Divides D-dimensional vectors into M sub-vectors of dimension D/M,
 * quantizing each subspace into K centroids (typically 256, encoded as 1 byte UInt8).
 * Enables 8x–16x memory footprint reduction and fast Asymmetric Distance Computation (ADC).
 */
class ProductQuantizer {
public:
    ProductQuantizer(int64_t dim, int64_t num_subvectors, int64_t num_centroids = 256);

    void train(const NDArray& training_vectors, int64_t max_iters = 25);
    bool is_trained() const noexcept { return is_trained_; }

    std::shared_ptr<NDArray> encode(const NDArray& vectors) const;
    std::shared_ptr<NDArray> decode(const NDArray& codes) const;

    std::shared_ptr<NDArray> compute_adc_table(const NDArray& query) const;
    std::shared_ptr<NDArray> adc_distances(const NDArray& query, const NDArray& codes) const;

    int64_t dim() const noexcept { return dim_; }
    int64_t num_subvectors() const noexcept { return num_subvectors_; }
    int64_t sub_dim() const noexcept { return sub_dim_; }
    int64_t num_centroids() const noexcept { return num_centroids_; }
    double compression_ratio() const noexcept {
        return static_cast<double>(dim_ * 4) / static_cast<double>(num_subvectors_);
    }

    std::shared_ptr<NDArray> centroids() const { return centroids_; }

private:
    int64_t dim_;
    int64_t num_subvectors_;
    int64_t sub_dim_;
    int64_t num_centroids_;
    bool is_trained_ = false;

    // Codebook shape: [M, K, sub_dim]
    std::shared_ptr<NDArray> centroids_;
};

/**
 * Phase 247: Quantized Inverted File Index (IVF-PQ).
 * Partitions the vector space into Voronoi cells via coarse centroids,
 * encoding residual vectors within each cell using Product Quantization.
 */
class IVFPQIndex {
public:
    IVFPQIndex(int64_t dim, int64_t nlist = 16, int64_t num_subvectors = 8, DistanceMetric metric = DistanceMetric::SquaredL2);

    void build(const NDArray& vectors, int64_t max_iters = 20);
    TopKResult search(const NDArray& queries, int64_t k, int64_t nprobe = 4, const NDArray* filter_mask = nullptr) const;

    int64_t size() const noexcept { return num_vectors_; }
    int64_t dim() const noexcept { return dim_; }
    int64_t nlist() const noexcept { return nlist_; }
    int64_t num_subvectors() const noexcept { return num_subvectors_; }
    DistanceMetric metric() const noexcept { return metric_; }
    double compression_ratio() const noexcept;

private:
    int64_t dim_;
    int64_t nlist_;
    int64_t num_subvectors_;
    DistanceMetric metric_;
    int64_t num_vectors_ = 0;

    std::shared_ptr<NDArray> coarse_centroids_; // [nlist, D]
    std::shared_ptr<ProductQuantizer> pq_;

    // Inverted lists: for each cluster, list of vector IDs and their M-byte codes
    std::vector<std::vector<int64_t>> inv_ids_;
    std::vector<std::vector<uint8_t>> inv_codes_; // flattened [num_items_in_cluster * M]
};

} // namespace vector
} // namespace openkl

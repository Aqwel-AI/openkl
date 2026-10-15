#pragma once

#include "openkl/compute/ndarray.hpp"
#include "openkl/core/types.hpp"
#include <vector>
#include <string>
#include <memory>
#include <stdexcept>
#include <sstream>

namespace openkl {

enum class PlacementType {
    Replicate,
    Shard,
    Partial
};

struct Placement {
    PlacementType type;
    int64_t shard_axis = 0;
    std::string reduce_op = "sum";

    static Placement replicate() {
        return Placement{PlacementType::Replicate, 0, ""};
    }

    static Placement shard(int64_t axis) {
        return Placement{PlacementType::Shard, axis, ""};
    }

    static Placement partial(const std::string& op = "sum") {
        return Placement{PlacementType::Partial, 0, op};
    }

    bool is_replicated() const { return type == PlacementType::Replicate; }
    bool is_sharded() const { return type == PlacementType::Shard; }
    bool is_partial() const { return type == PlacementType::Partial; }

    std::string to_string() const {
        if (type == PlacementType::Replicate) return "Replicate()";
        if (type == PlacementType::Shard) return "Shard(axis=" + std::to_string(shard_axis) + ")";
        return "Partial(op=" + reduce_op + ")";
    }
};

class DeviceMesh {
public:
    DeviceMesh(const std::vector<int64_t>& shape,
               const std::vector<int>& device_ids = {},
               const std::vector<std::string>& mesh_dim_names = {});

    int64_t size() const { return total_size_; }
    size_t ndim() const { return shape_.size(); }
    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int>& device_ids() const { return device_ids_; }
    const std::vector<std::string>& mesh_dim_names() const { return mesh_dim_names_; }

    int64_t dim_size(size_t dim) const;
    int64_t dim_size(const std::string& dim_name) const;

    std::vector<int64_t> get_coords(int device_id) const;
    int get_device_id(const std::vector<int64_t>& coords) const;
    std::vector<int> get_dim_device_ids(size_t dim_idx, int64_t slice_idx) const;

    std::string to_string() const;

private:
    std::vector<int64_t> shape_;
    std::vector<int> device_ids_;
    std::vector<std::string> mesh_dim_names_;
    int64_t total_size_;
};

// Sharding & Reconstruction
std::vector<std::shared_ptr<NDArray>> shard_tensor(const NDArray& tensor, int num_shards, int64_t axis = 0);
std::shared_ptr<NDArray> gather_shards(const std::vector<std::shared_ptr<NDArray>>& shards, int64_t axis = 0);

// Collective Inter-Device Communication Engine
std::vector<std::shared_ptr<NDArray>> all_reduce(const std::vector<std::shared_ptr<NDArray>>& tensors, const std::string& op = "sum");
std::vector<std::shared_ptr<NDArray>> all_gather(const std::vector<std::shared_ptr<NDArray>>& shards, int64_t axis = 0);
std::vector<std::shared_ptr<NDArray>> reduce_scatter(const std::vector<std::shared_ptr<NDArray>>& tensors, const std::string& op = "sum", int64_t axis = 0);
std::vector<std::shared_ptr<NDArray>> broadcast(const std::shared_ptr<NDArray>& tensor, int root_idx, size_t world_size);

} // namespace openkl

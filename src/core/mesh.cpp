#include "openkl/compute/mesh.hpp"
#include <numeric>
#include <cstring>
#include <cmath>
#include <sstream>

namespace openkl {

DeviceMesh::DeviceMesh(const std::vector<int64_t>& shape,
                       const std::vector<int>& device_ids,
                       const std::vector<std::string>& mesh_dim_names)
    : shape_(shape), mesh_dim_names_(mesh_dim_names) {
    if (shape_.empty()) {
        throw std::invalid_argument("DeviceMesh shape cannot be empty");
    }

    total_size_ = 1;
    for (int64_t dim : shape_) {
        if (dim <= 0) {
            throw std::invalid_argument("DeviceMesh dimension size must be positive");
        }
        total_size_ *= dim;
    }

    if (device_ids.empty()) {
        device_ids_.resize(total_size_);
        std::iota(device_ids_.begin(), device_ids_.end(), 0);
    } else {
        if (static_cast<int64_t>(device_ids.size()) != total_size_) {
            throw std::invalid_argument("DeviceMesh device_ids count (" +
                                        std::to_string(device_ids.size()) +
                                        ") must match mesh volume (" +
                                        std::to_string(total_size_) + ")");
        }
        device_ids_ = device_ids;
    }

    if (mesh_dim_names_.empty()) {
        mesh_dim_names_.resize(shape_.size());
        for (size_t i = 0; i < shape_.size(); ++i) {
            mesh_dim_names_[i] = "dim_" + std::to_string(i);
        }
    } else if (mesh_dim_names_.size() != shape_.size()) {
        throw std::invalid_argument("DeviceMesh mesh_dim_names size must match shape ndim");
    }
}

int64_t DeviceMesh::dim_size(size_t dim) const {
    if (dim >= shape_.size()) {
        throw std::out_of_range("DeviceMesh dimension index out of range");
    }
    return shape_[dim];
}

int64_t DeviceMesh::dim_size(const std::string& dim_name) const {
    for (size_t i = 0; i < mesh_dim_names_.size(); ++i) {
        if (mesh_dim_names_[i] == dim_name) {
            return shape_[i];
        }
    }
    throw std::invalid_argument("DeviceMesh dimension name '" + dim_name + "' not found");
}

std::vector<int64_t> DeviceMesh::get_coords(int device_id) const {
    int64_t flat_idx = -1;
    for (size_t i = 0; i < device_ids_.size(); ++i) {
        if (device_ids_[i] == device_id) {
            flat_idx = static_cast<int64_t>(i);
            break;
        }
    }
    if (flat_idx < 0) {
        throw std::invalid_argument("Device ID " + std::to_string(device_id) + " not found in DeviceMesh");
    }

    std::vector<int64_t> coords(ndim());
    int64_t rem = flat_idx;
    for (int i = static_cast<int>(ndim()) - 1; i >= 0; --i) {
        coords[i] = rem % shape_[i];
        rem /= shape_[i];
    }
    return coords;
}

int DeviceMesh::get_device_id(const std::vector<int64_t>& coords) const {
    if (coords.size() != ndim()) {
        throw std::invalid_argument("Coordinates dimension mismatch with DeviceMesh ndim");
    }
    int64_t flat_idx = 0;
    for (size_t i = 0; i < ndim(); ++i) {
        if (coords[i] < 0 || coords[i] >= shape_[i]) {
            throw std::out_of_range("Coordinate out of range for mesh dimension " + std::to_string(i));
        }
        flat_idx = flat_idx * shape_[i] + coords[i];
    }
    return device_ids_[flat_idx];
}

std::vector<int> DeviceMesh::get_dim_device_ids(size_t dim_idx, int64_t slice_idx) const {
    if (dim_idx >= ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }
    std::vector<int> result;
    for (int dev : device_ids_) {
        auto coords = get_coords(dev);
        if (coords[dim_idx] == slice_idx) {
            result.push_back(dev);
        }
    }
    return result;
}

std::string DeviceMesh::to_string() const {
    std::stringstream ss;
    ss << "DeviceMesh(shape=[";
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << shape_[i];
    }
    ss << "], mesh_dim_names=[";
    for (size_t i = 0; i < mesh_dim_names_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << "'" << mesh_dim_names_[i] << "'";
    }
    ss << "], device_ids=[";
    for (size_t i = 0; i < device_ids_.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << device_ids_[i];
    }
    ss << "])";
    return ss.str();
}

std::vector<std::shared_ptr<NDArray>> shard_tensor(const NDArray& tensor, int num_shards, int64_t axis) {
    if (num_shards <= 0) {
        throw std::invalid_argument("num_shards must be positive");
    }
    int64_t ndim = static_cast<int64_t>(tensor.ndim());
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) {
        throw std::out_of_range("Axis out of range for tensor ndim");
    }

    int64_t dim_len = tensor.shape()[axis];
    if (dim_len % num_shards != 0) {
        throw std::invalid_argument("Cannot evenly shard dimension " + std::to_string(dim_len) +
                                    " into " + std::to_string(num_shards) + " shards along axis " +
                                    std::to_string(axis));
    }

    int64_t shard_len = dim_len / num_shards;
    std::vector<std::shared_ptr<NDArray>> shards;
    shards.reserve(num_shards);

    for (int s = 0; s < num_shards; ++s) {
        std::vector<Slice> slices;
        for (int64_t d = 0; d < ndim; ++d) {
            if (d == axis) {
                slices.emplace_back(s * shard_len, (s + 1) * shard_len, 1);
            } else {
                slices.emplace_back(0, tensor.shape()[d], 1); // Full slice
            }
        }
        shards.push_back(tensor.slice(slices)->ascontiguousarray());
    }
    return shards;
}

static std::shared_ptr<NDArray> clone_ndarray(const NDArray& arr) {
    auto out = NDArray::create(arr.shape(), arr.dtype(), arr.device(), false);
    if (arr.is_c_contiguous()) {
        std::memcpy(out->raw_data(), arr.raw_data(), arr.nbytes());
    } else {
        auto contig = arr.ascontiguousarray();
        std::memcpy(out->raw_data(), contig->raw_data(), contig->nbytes());
    }
    return out;
}

std::shared_ptr<NDArray> gather_shards(const std::vector<std::shared_ptr<NDArray>>& shards, int64_t axis) {
    if (shards.empty()) {
        throw std::invalid_argument("Cannot gather empty shards list");
    }
    int64_t ndim = static_cast<int64_t>(shards[0]->ndim());
    if (axis < 0) axis += ndim;
    if (axis < 0 || axis >= ndim) {
        throw std::out_of_range("Axis out of range for gather_shards");
    }

    int64_t total_axis_len = 0;
    std::vector<int64_t> global_shape = shards[0]->shape();
    DataType dt = shards[0]->dtype();
    DeviceType dev = shards[0]->device();

    for (size_t i = 0; i < shards.size(); ++i) {
        const auto& s = shards[i];
        if (s->ndim() != shards[0]->ndim() || s->dtype() != dt) {
            throw std::invalid_argument("All shards must have matching ndim and dtype");
        }
        for (int64_t d = 0; d < ndim; ++d) {
            if (d != axis && s->shape()[d] != global_shape[d]) {
                throw std::invalid_argument("Shard dimensions must match along non-sharded axes");
            }
        }
        total_axis_len += s->shape()[axis];
    }
    global_shape[axis] = total_axis_len;

    auto res = NDArray::create(global_shape, dt, dev, false);

    size_t outer_size = 1;
    for (int64_t i = 0; i < axis; ++i) outer_size *= static_cast<size_t>(global_shape[i]);
    size_t inner_size = 1;
    for (int64_t i = axis + 1; i < ndim; ++i) inner_size *= static_cast<size_t>(global_shape[i]);
    size_t elem_size = data_type_size(dt);

    for (size_t o = 0; o < outer_size; ++o) {
        int64_t curr_pos = 0;
        for (const auto& shard : shards) {
            int64_t s_dim = shard->shape()[axis];
            const char* src = static_cast<const char*>(shard->raw_data()) + (o * s_dim * inner_size) * elem_size;
            char* dst = static_cast<char*>(res->raw_data()) + (o * total_axis_len * inner_size + curr_pos * inner_size) * elem_size;
            std::memcpy(dst, src, s_dim * inner_size * elem_size);
            curr_pos += s_dim;
        }
    }

    return res;
}

std::vector<std::shared_ptr<NDArray>> all_reduce(const std::vector<std::shared_ptr<NDArray>>& tensors, const std::string& op) {
    if (tensors.empty()) {
        throw std::invalid_argument("all_reduce requires at least one tensor");
    }

    auto reduced = clone_ndarray(*tensors[0]);
    for (size_t i = 1; i < tensors.size(); ++i) {
        if (op == "sum" || op == "avg") {
            reduced = reduced->add(*tensors[i]);
        } else if (op == "prod") {
            reduced = reduced->multiply(*tensors[i]);
        } else {
            throw std::invalid_argument("Unsupported all_reduce operation: " + op);
        }
    }

    if (op == "avg") {
        reduced = reduced->multiply_scalar(1.0 / static_cast<double>(tensors.size()));
    }

    std::vector<std::shared_ptr<NDArray>> results;
    results.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        results.push_back(clone_ndarray(*reduced));
    }
    return results;
}

std::vector<std::shared_ptr<NDArray>> all_gather(const std::vector<std::shared_ptr<NDArray>>& shards, int64_t axis) {
    auto full = gather_shards(shards, axis);
    std::vector<std::shared_ptr<NDArray>> results;
    results.reserve(shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
        results.push_back(clone_ndarray(*full));
    }
    return results;
}

std::vector<std::shared_ptr<NDArray>> reduce_scatter(const std::vector<std::shared_ptr<NDArray>>& tensors, const std::string& op, int64_t axis) {
    auto reduced = all_reduce(tensors, op)[0];
    return shard_tensor(*reduced, static_cast<int>(tensors.size()), axis);
}

std::vector<std::shared_ptr<NDArray>> broadcast(const std::shared_ptr<NDArray>& tensor, int root_idx, size_t world_size) {
    (void)root_idx;
    if (world_size == 0) {
        throw std::invalid_argument("world_size must be positive");
    }
    std::vector<std::shared_ptr<NDArray>> results;
    results.reserve(world_size);
    for (size_t i = 0; i < world_size; ++i) {
        results.push_back(clone_ndarray(*tensor));
    }
    return results;
}

} // namespace openkl

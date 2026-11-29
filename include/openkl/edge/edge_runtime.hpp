#pragma once

#include "openkl/core/types.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace openkl {
namespace edge {

/**
 * High-performance 64-byte aligned static arena allocator.
 * Guarantees zero heap allocation / system malloc during inference loops.
 */
class EdgeArenaAllocator {
public:
    explicit EdgeArenaAllocator(size_t capacity_bytes = 4 * 1024 * 1024); // default 4 MB
    ~EdgeArenaAllocator();

    EdgeArenaAllocator(const EdgeArenaAllocator&) = delete;
    EdgeArenaAllocator& operator=(const EdgeArenaAllocator&) = delete;

    EdgeArenaAllocator(EdgeArenaAllocator&& other) noexcept;
    EdgeArenaAllocator& operator=(EdgeArenaAllocator&& other) noexcept;

    void* allocate(size_t bytes, size_t alignment = 64);
    void reset();

    size_t capacity() const { return capacity_; }
    size_t allocated_bytes() const { return offset_; }
    size_t available_bytes() const { return capacity_ > offset_ ? capacity_ - offset_ : 0; }
    void* base_ptr() { return memory_; }
    const void* base_ptr() const { return memory_; }

private:
    uint8_t* memory_{nullptr};
    size_t capacity_{0};
    size_t offset_{0};
};

enum class CompactEdgeOpType : uint32_t {
    Identity = 0,
    Add,
    Sub,
    Mul,
    Relu,
    Gelu,
    Silu,
    Linear,   // Y = X * W^T + b
    Conv2D,
    Softmax,
    LayerNorm
};

inline const char* edge_op_type_to_string(CompactEdgeOpType op) {
    switch (op) {
        case CompactEdgeOpType::Identity: return "Identity";
        case CompactEdgeOpType::Add: return "Add";
        case CompactEdgeOpType::Sub: return "Sub";
        case CompactEdgeOpType::Mul: return "Mul";
        case CompactEdgeOpType::Relu: return "Relu";
        case CompactEdgeOpType::Gelu: return "Gelu";
        case CompactEdgeOpType::Silu: return "Silu";
        case CompactEdgeOpType::Linear: return "Linear";
        case CompactEdgeOpType::Conv2D: return "Conv2D";
        case CompactEdgeOpType::Softmax: return "Softmax";
        case CompactEdgeOpType::LayerNorm: return "LayerNorm";
        default: return "Unknown";
    }
}

struct CompactTensorDesc {
    std::string name;
    std::vector<int64_t> shape;
    DataType dtype{DataType::Float32};
    uint64_t byte_offset{0};
    uint64_t byte_size{0};
    int64_t arena_offset{-1}; // Assigned by arena memory planner
};

struct CompactEdgeOp {
    CompactEdgeOpType type{CompactEdgeOpType::Identity};
    std::vector<uint32_t> input_tensor_ids;
    uint32_t output_tensor_id{0};
    std::vector<float> float_params; // e.g. epsilon, alpha
};

class CompactEdgeModel {
public:
    static constexpr uint32_t MAGIC = 0x454C4B4F; // 'OKLE' in little-endian
    static constexpr uint32_t VERSION = 1;

    CompactEdgeModel() = default;
    ~CompactEdgeModel() = default;

    uint32_t add_tensor(const std::string& name, const std::vector<int64_t>& shape,
                        DataType dtype, const void* weight_data = nullptr, size_t byte_size = 0);
    void add_input(uint32_t tensor_id);
    void add_output(uint32_t tensor_id);
    void add_operation(CompactEdgeOp op);

    const std::vector<CompactTensorDesc>& tensors() const { return tensors_; }
    const std::vector<CompactEdgeOp>& operations() const { return operations_; }
    const std::vector<uint32_t>& inputs() const { return inputs_; }
    const std::vector<uint32_t>& outputs() const { return outputs_; }
    const std::vector<uint8_t>& weights_data() const { return weights_payload_; }

    std::vector<uint8_t> serialize() const;
    static CompactEdgeModel deserialize(const uint8_t* data, size_t size);

    bool save_to_file(const std::string& filepath) const;
    static CompactEdgeModel load_from_file(const std::string& filepath);

private:
    std::vector<CompactTensorDesc> tensors_;
    std::vector<CompactEdgeOp> operations_;
    std::vector<uint32_t> inputs_;
    std::vector<uint32_t> outputs_;
    std::vector<uint8_t> weights_payload_;
};

/**
 * Standalone Minimal C++ Edge Runtime Engine (`openkl-edge`).
 * Zero heap allocation during inference pass, < 1 ms cold start.
 */
class EdgeInferenceEngine {
public:
    explicit EdgeInferenceEngine(size_t arena_capacity = 4 * 1024 * 1024);
    ~EdgeInferenceEngine() = default;

    // Load model and perform static arena layout planning
    bool load_model(const CompactEdgeModel& model);

    // Set input tensor data
    void set_input(size_t input_idx, const float* data, size_t count);

    // Execute full computational graph with zero allocations
    void run();

    // Retrieve output tensor pointer
    const float* get_output(size_t output_idx, size_t* out_count = nullptr) const;

    double cold_start_time_ms() const { return cold_start_time_ms_; }
    double last_inference_time_us() const { return last_inference_time_us_; }
    size_t memory_footprint_bytes() const { return arena_.capacity(); }

private:
    EdgeArenaAllocator arena_;
    CompactEdgeModel model_;
    std::vector<size_t> tensor_arena_offsets_;
    double cold_start_time_ms_{0.0};
    double last_inference_time_us_{0.0};
    bool is_loaded_{false};
};

} // namespace edge
} // namespace openkl

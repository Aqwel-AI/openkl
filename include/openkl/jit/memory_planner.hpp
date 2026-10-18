#pragma once

#include <cstdint>
#include <vector>
#include <unordered_map>
#include <string>
#include <memory>
#include "openkl/jit/ir.hpp"
#include "openkl/jit/fusion.hpp"
#include "openkl/core/buffer.hpp"

namespace openkl {
namespace jit {

struct LivenessInterval {
    int64_t node_id = -1;
    int64_t start_step = -1;
    int64_t end_step = -1;
    size_t size_bytes = 0;
};

struct BufferAllocation {
    int64_t buffer_id = -1;
    size_t capacity_bytes = 0;
    std::vector<int64_t> assigned_nodes;
};

class StaticMemoryPlanner {
public:
    StaticMemoryPlanner() = default;

    // Plans buffer reuse across execution steps of the fused groups
    void plan(const GraphIR& graph, const std::vector<FusedGroup>& groups);

    int64_t get_buffer_id(int64_t node_id) const;
    size_t total_unfused_bytes() const { return total_unfused_bytes_; }
    size_t total_planned_bytes() const { return total_planned_bytes_; }
    double memory_savings_ratio() const {
        if (total_unfused_bytes_ == 0) return 1.0;
        return static_cast<double>(total_unfused_bytes_) / static_cast<double>(total_planned_bytes_ > 0 ? total_planned_bytes_ : 1);
    }

    const std::vector<BufferAllocation>& allocations() const { return allocations_; }
    const std::unordered_map<int64_t, LivenessInterval>& liveness() const { return liveness_; }
    std::string dump_memory_plan() const;

private:
    std::unordered_map<int64_t, LivenessInterval> liveness_;
    std::unordered_map<int64_t, int64_t> node_to_buffer_;
    std::vector<BufferAllocation> allocations_;
    size_t total_unfused_bytes_ = 0;
    size_t total_planned_bytes_ = 0;
};

class MemoryArena {
public:
    MemoryArena() = default;
    ~MemoryArena() = default;

    void init(const std::vector<BufferAllocation>& allocations);
    void* get_buffer_ptr(int64_t buffer_id);
    const void* get_buffer_ptr(int64_t buffer_id) const;
    size_t buffer_capacity(int64_t buffer_id) const;
    size_t total_allocated_bytes() const { return total_allocated_bytes_; }

private:
    std::unordered_map<int64_t, std::shared_ptr<Buffer>> buffers_;
    size_t total_allocated_bytes_ = 0;
};

} // namespace jit
} // namespace openkl

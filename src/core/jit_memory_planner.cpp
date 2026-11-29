#include "openkl/jit/memory_planner.hpp"
#include <sstream>
#include <algorithm>
#include <stdexcept>

namespace openkl {
namespace jit {

void StaticMemoryPlanner::plan(const GraphIR& graph, const std::vector<FusedGroup>& groups) {
    liveness_.clear();
    node_to_buffer_.clear();
    allocations_.clear();
    total_unfused_bytes_ = 0;
    total_planned_bytes_ = 0;

    // 1. Calculate unfused memory consumption for baseline comparison
    for (size_t i = 0; i < graph.num_nodes(); ++i) {
        const auto& node = graph.get_node(static_cast<int64_t>(i));
        if (node.op != JITOpCode::Input && node.op != JITOpCode::Constant) {
            size_t bytes = static_cast<size_t>(node.num_elements()) * data_type_size(node.dtype);
            total_unfused_bytes_ += bytes;
        }
    }

    // 2. Identify all external outputs of each fused group that need physical buffers
    int64_t total_steps = static_cast<int64_t>(groups.size());
    std::unordered_map<int64_t, int64_t> node_produced_at_step;

    for (int64_t step = 0; step < total_steps; ++step) {
        const auto& g = groups[step];
        for (int64_t out_node_id : g.output_node_ids) {
            node_produced_at_step[out_node_id] = step;
        }
    }

    // 3. Compute liveness intervals
    for (int64_t step = 0; step < total_steps; ++step) {
        const auto& g = groups[step];
        for (int64_t out_node_id : g.output_node_ids) {
            const auto& node = graph.get_node(out_node_id);
            size_t bytes = static_cast<size_t>(node.num_elements()) * data_type_size(node.dtype);

            LivenessInterval interval;
            interval.node_id = out_node_id;
            interval.start_step = step;
            interval.size_bytes = bytes;

            if (node.is_output) {
                interval.end_step = total_steps; // Kept alive until graph execution finishes
            } else {
                int64_t last_use = step;
                for (int64_t next_step = step + 1; next_step < total_steps; ++next_step) {
                    const auto& next_g = groups[next_step];
                    for (int64_t in_id : next_g.input_node_ids) {
                        if (in_id == out_node_id) {
                            last_use = next_step;
                            break;
                        }
                    }
                }
                interval.end_step = last_use;
            }

            liveness_[out_node_id] = interval;
        }
    }

    // 4. Greedy interval scheduling with buffer recycling
    std::vector<LivenessInterval> sorted_intervals;
    sorted_intervals.reserve(liveness_.size());
    for (const auto& kv : liveness_) {
        sorted_intervals.push_back(kv.second);
    }
    std::sort(sorted_intervals.begin(), sorted_intervals.end(), [](const LivenessInterval& a, const LivenessInterval& b) {
        return a.start_step < b.start_step;
    });

    for (const auto& interval : sorted_intervals) {
        int64_t best_buffer_id = -1;
        size_t min_expansion = std::numeric_limits<size_t>::max();

        // Search for existing non-overlapping buffer
        for (size_t b_idx = 0; b_idx < allocations_.size(); ++b_idx) {
            auto& alloc = allocations_[b_idx];
            bool conflict = false;

            for (int64_t assigned_id : alloc.assigned_nodes) {
                const auto& existing = liveness_[assigned_id];
                // Overlap condition: intervals overlap if start < existing.end && end > existing.start
                if (interval.start_step < existing.end_step && interval.end_step > existing.start_step) {
                    conflict = true;
                    break;
                }
            }

            if (!conflict) {
                size_t expansion = (interval.size_bytes > alloc.capacity_bytes)
                                   ? (interval.size_bytes - alloc.capacity_bytes) : 0;
                if (expansion < min_expansion) {
                    min_expansion = expansion;
                    best_buffer_id = static_cast<int64_t>(b_idx);
                }
            }
        }

        if (best_buffer_id >= 0) {
            auto& alloc = allocations_[best_buffer_id];
            alloc.assigned_nodes.push_back(interval.node_id);
            alloc.capacity_bytes = std::max(alloc.capacity_bytes, interval.size_bytes);
            node_to_buffer_[interval.node_id] = best_buffer_id;
        } else {
            BufferAllocation new_alloc;
            new_alloc.buffer_id = static_cast<int64_t>(allocations_.size());
            new_alloc.capacity_bytes = interval.size_bytes;
            new_alloc.assigned_nodes.push_back(interval.node_id);
            node_to_buffer_[interval.node_id] = new_alloc.buffer_id;
            allocations_.push_back(new_alloc);
        }
    }

    for (const auto& alloc : allocations_) {
        total_planned_bytes_ += alloc.capacity_bytes;
    }
}

int64_t StaticMemoryPlanner::get_buffer_id(int64_t node_id) const {
    auto it = node_to_buffer_.find(node_id);
    if (it != node_to_buffer_.end()) {
        return it->second;
    }
    return -1;
}

std::string StaticMemoryPlanner::dump_memory_plan() const {
    std::ostringstream ss;
    ss << "; OpenKL JIT Static Memory Plan (" << allocations_.size() << " Shared Buffers)\n";
    ss << "; Total Unfused DRAM Memory : " << (total_unfused_bytes_ / 1024.0) << " KB\n";
    ss << "; Total Planned Memory      : " << (total_planned_bytes_ / 1024.0) << " KB\n";
    ss << "; Memory Savings Ratio      : " << memory_savings_ratio() << "x\n";
    for (const auto& alloc : allocations_) {
        ss << "Buffer_" << alloc.buffer_id << " (Capacity: " << alloc.capacity_bytes << " bytes, Assigned Nodes: [";
        for (size_t i = 0; i < alloc.assigned_nodes.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << "%" << alloc.assigned_nodes[i];
        }
        ss << "])\n";
    }
    return ss.str();
}

// MemoryArena Implementation
void MemoryArena::init(const std::vector<BufferAllocation>& allocations) {
    buffers_.clear();
    total_allocated_bytes_ = 0;

    for (const auto& alloc : allocations) {
        size_t cap = alloc.capacity_bytes > 0 ? alloc.capacity_bytes : 64;
        auto buf = Buffer::create(cap);
        buffers_[alloc.buffer_id] = buf;
        total_allocated_bytes_ += cap;
    }
}

void* MemoryArena::get_buffer_ptr(int64_t buffer_id) {
    auto it = buffers_.find(buffer_id);
    if (it != buffers_.end()) {
        return it->second->data();
    }
    return nullptr;
}

const void* MemoryArena::get_buffer_ptr(int64_t buffer_id) const {
    auto it = buffers_.find(buffer_id);
    if (it != buffers_.end()) {
        return it->second->data();
    }
    return nullptr;
}

size_t MemoryArena::buffer_capacity(int64_t buffer_id) const {
    auto it = buffers_.find(buffer_id);
    if (it != buffers_.end()) {
        return it->second->size();
    }
    return 0;
}

} // namespace jit
} // namespace openkl

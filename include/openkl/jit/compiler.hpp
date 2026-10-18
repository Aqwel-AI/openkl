#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <unordered_map>
#include "openkl/compute/ndarray.hpp"
#include "openkl/jit/ir.hpp"
#include "openkl/jit/fusion.hpp"
#include "openkl/jit/memory_planner.hpp"

namespace openkl {
namespace jit {

class CompiledKernel {
public:
    CompiledKernel(GraphIR graph,
                   std::vector<FusedGroup> groups,
                   StaticMemoryPlanner planner);
    ~CompiledKernel() = default;

    // Execute compiled graph with provided input NDArrays
    std::vector<std::shared_ptr<NDArray>> execute(const std::vector<std::shared_ptr<NDArray>>& inputs);

    // Convenience execution returning the primary output
    std::shared_ptr<NDArray> execute_single(const std::vector<std::shared_ptr<NDArray>>& inputs);

    const GraphIR& graph() const { return graph_; }
    const std::vector<FusedGroup>& groups() const { return groups_; }
    const StaticMemoryPlanner& memory_planner() const { return planner_; }
    double last_execution_time_ms() const { return last_execution_time_ms_; }

    std::string emit_cpp_code() const;
    std::string emit_metal_msl() const;

private:
    void execute_group(const FusedGroup& group,
                       const std::unordered_map<int64_t, const void*>& input_ptrs,
                       std::unordered_map<int64_t, void*>& output_ptrs);

    GraphIR graph_;
    std::vector<FusedGroup> groups_;
    StaticMemoryPlanner planner_;
    MemoryArena arena_;
    double last_execution_time_ms_ = 0.0;
};

class JITCompiler {
public:
    // Compiles a GraphIR into an optimized, memory-planned CompiledKernel
    static std::shared_ptr<CompiledKernel> compile(const GraphIR& graph);

    // Source generation utilities
    static std::string emit_cpp(const GraphIR& graph);
    static std::string emit_metal_msl(const GraphIR& graph);
};

} // namespace jit
} // namespace openkl

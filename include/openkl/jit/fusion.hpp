#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <memory>
#include "openkl/jit/ir.hpp"

namespace openkl {
namespace jit {

enum class FusionPattern {
    Elementwise = 0,
    FusedReduction,
    Generic
};

std::string fusion_pattern_to_string(FusionPattern pattern);

struct FusedGroup {
    int64_t group_id = -1;
    FusionPattern pattern = FusionPattern::Elementwise;
    std::vector<int64_t> node_ids;          // Internal nodes in topological order
    std::vector<int64_t> input_node_ids;    // External node inputs needed by this group
    std::vector<int64_t> output_node_ids;   // Internal nodes consumed outside this group
    std::vector<int64_t> output_shape;
    DataType dtype = DataType::Float32;

    int64_t terminal_node_id() const {
        return node_ids.empty() ? -1 : node_ids.back();
    }
};

class FusionPass {
public:
    FusionPass() = default;

    // Partitions a GraphIR into an ordered execution schedule of FusedGroups
    std::vector<FusedGroup> partition(const GraphIR& graph);

    // Returns a summary string describing the fusion grouping
    std::string dump_fusion_plan(const GraphIR& graph, const std::vector<FusedGroup>& groups) const;

private:
    bool can_fuse(const GraphIR& graph, int64_t producer_id, int64_t consumer_id) const;
};

} // namespace jit
} // namespace openkl

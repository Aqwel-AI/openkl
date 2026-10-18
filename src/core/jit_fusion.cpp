#include "openkl/jit/fusion.hpp"
#include <sstream>
#include <algorithm>
#include <map>

namespace openkl {
namespace jit {

std::string fusion_pattern_to_string(FusionPattern pattern) {
    switch (pattern) {
        case FusionPattern::Elementwise:    return "Elementwise";
        case FusionPattern::FusedReduction: return "FusedReduction";
        case FusionPattern::Generic:        return "Generic";
        default:                            return "Unknown";
    }
}

bool FusionPass::can_fuse(const GraphIR& graph, int64_t producer_id, int64_t consumer_id) const {
    const auto& p = graph.get_node(producer_id);
    const auto& c = graph.get_node(consumer_id);

    // Producer must be elementwise compute node
    if (!is_elementwise(p.op)) return false;

    // Consumer can be elementwise or reduction
    if (is_elementwise(c.op)) {
        // Must match shapes (or one is scalar {1})
        if (!p.shape.empty() && !c.shape.empty() && p.shape != c.shape) {
            if (p.num_elements() != 1 && c.num_elements() != 1 && p.shape != c.shape) {
                return false;
            }
        }
        return true;
    } else if (is_reduction(c.op)) {
        // Can fuse elementwise directly into terminal reduction
        return true;
    }

    return false;
}

std::vector<FusedGroup> FusionPass::partition(const GraphIR& graph) {
    std::vector<int64_t> topo = graph.topological_sort();
    size_t n = graph.num_nodes();

    // Map each node to a group ID. Initially, each compute node is in its own group.
    std::vector<int64_t> node_to_group(n, -1);
    int64_t next_group_id = 0;

    for (int64_t id : topo) {
        const auto& node = graph.get_node(id);
        if (node.op != JITOpCode::Input && node.op != JITOpCode::Constant) {
            node_to_group[id] = next_group_id++;
        }
    }

    // Attempt greedy fusion in topological order
    for (int64_t c_id : topo) {
        int64_t c_group = node_to_group[c_id];
        if (c_group == -1) continue;

        const auto& c_node = graph.get_node(c_id);

        for (int64_t p_id : c_node.inputs) {
            int64_t p_group = node_to_group[p_id];
            if (p_group == -1 || p_group == c_group) continue;

            if (can_fuse(graph, p_id, c_id)) {
                // Check if merging p_group into c_group introduces a cycle:
                // Safe if all intermediate paths are already within c_group or p_group
                // For direct feed forward elementwise pipelines, merge p_group into c_group
                int64_t old_group = p_group;
                for (size_t i = 0; i < n; ++i) {
                    if (node_to_group[i] == old_group) {
                        node_to_group[i] = c_group;
                    }
                }
            }
        }
    }

    // Collect nodes for each group
    std::map<int64_t, std::vector<int64_t>> group_members;
    for (int64_t id : topo) {
        int64_t gid = node_to_group[id];
        if (gid != -1) {
            group_members[gid].push_back(id);
        }
    }

    // Build FusedGroup structures
    std::vector<FusedGroup> result;
    int64_t compact_gid = 0;

    for (auto& kv : group_members) {
        const auto& members = kv.second;
        if (members.empty()) continue;

        FusedGroup group;
        group.group_id = compact_gid++;
        group.node_ids = members;

        std::unordered_set<int64_t> member_set(members.begin(), members.end());
        std::unordered_set<int64_t> in_set;
        std::unordered_set<int64_t> out_set;

        bool has_reduction = false;

        for (int64_t mid : members) {
            const auto& node = graph.get_node(mid);
            if (is_reduction(node.op)) {
                has_reduction = true;
            }

            // Check external inputs
            for (int64_t in_id : node.inputs) {
                if (member_set.find(in_id) == member_set.end()) {
                    in_set.insert(in_id);
                }
            }

            // Check external outputs
            if (node.is_output) {
                out_set.insert(mid);
            } else {
                for (int64_t out_id : node.outputs) {
                    if (member_set.find(out_id) == member_set.end()) {
                        out_set.insert(mid);
                        break;
                    }
                }
            }
        }

        // Guaranteed at least terminal node is an output if none was marked
        if (out_set.empty()) {
            out_set.insert(members.back());
        }

        group.input_node_ids.assign(in_set.begin(), in_set.end());
        std::sort(group.input_node_ids.begin(), group.input_node_ids.end());

        group.output_node_ids.assign(out_set.begin(), out_set.end());
        std::sort(group.output_node_ids.begin(), group.output_node_ids.end());

        const auto& terminal = graph.get_node(members.back());
        group.output_shape = terminal.shape;
        group.dtype = terminal.dtype;
        group.pattern = has_reduction ? FusionPattern::FusedReduction : FusionPattern::Elementwise;

        result.push_back(group);
    }

    return result;
}

std::string FusionPass::dump_fusion_plan(const GraphIR& graph, const std::vector<FusedGroup>& groups) const {
    std::ostringstream ss;
    ss << "; OpenKL JIT Fused Execution Plan (" << groups.size() << " Fused Groups)\n";
    for (const auto& g : groups) {
        ss << "FusedGroup_" << g.group_id << " [" << fusion_pattern_to_string(g.pattern) << "]:\n";
        ss << "  Inputs : [";
        for (size_t i = 0; i < g.input_node_ids.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << "%" << g.input_node_ids[i];
        }
        ss << "]\n  Nodes  : [";
        for (size_t i = 0; i < g.node_ids.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << "%" << g.node_ids[i] << " (" << op_to_string(graph.get_node(g.node_ids[i]).op) << ")";
        }
        ss << "]\n  Outputs: [";
        for (size_t i = 0; i < g.output_node_ids.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << "%" << g.output_node_ids[i];
        }
        ss << "] Shape: [";
        for (size_t i = 0; i < g.output_shape.size(); ++i) {
            if (i > 0) ss << "x";
            ss << g.output_shape[i];
        }
        ss << "]\n";
    }
    return ss.str();
}

} // namespace jit
} // namespace openkl

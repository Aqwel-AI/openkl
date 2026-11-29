#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace openkl {
namespace viz {

struct VizConfig {
    size_t max_rows{24};
    size_t max_cols{80};
    bool use_color{true};
    bool show_axes{true};
    bool truecolor{true};
};

struct TensorStats {
    double min_val{0.0};
    double max_val{0.0};
    double mean_val{0.0};
    double std_val{0.0};
    size_t zero_count{0};
    size_t nan_count{0};
    size_t inf_count{0};
    size_t total_count{0};
};

/**
 * @brief Zero-dependency Terminal ANSI and WebGPU Tensor Visualizer.
 */
class TensorVisualizer {
public:
    /// Computes summary statistics over float buffer
    static TensorStats compute_stats(const float* data, size_t count);
    static TensorStats compute_stats(const double* data, size_t count);

    /// Formats 1D array as a compact sparkline
    static std::string render_sparkline(const float* data, size_t count, size_t width = 40);

    /// Formats 2D matrix (rows x cols) as ANSI heatmap
    static std::string render_heatmap_2d(
        const float* data, size_t rows, size_t cols,
        const VizConfig& config = VizConfig{}
    );

    /// Formats numerical distribution as ANSI histogram
    static std::string render_histogram(
        const float* data, size_t count,
        size_t bins = 15, size_t bar_width = 30
    );

    /// Formats sparsity pattern (non-zero vs zero)
    static std::string render_sparsity(
        const float* data, size_t rows, size_t cols,
        size_t max_rows = 20, size_t max_cols = 40
    );

    /// Generates standalone zero-dependency HTML5 WebGPU interactive viewer
    static std::string generate_webgpu_html(
        const float* data, size_t rows, size_t cols,
        const std::string& title = "OpenKL WebGPU Tensor Visualizer"
    );

    /// Print directly to stdout/terminal
    static void print_heatmap(const float* data, size_t rows, size_t cols, const VizConfig& config = VizConfig{});
    static void print_histogram(const float* data, size_t count, size_t bins = 15);
};

} // namespace viz
} // namespace openkl

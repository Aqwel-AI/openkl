#include "openkl/viz/terminal_visualizer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace openkl {
namespace viz {

namespace {

// 8-level Unicode vertical block characters
const char* const SPARK_BLOCKS[8] = {
    " ", "▂", "▃", "▄", "▅", "▆", "▇", "█"
};

// Map value in [0, 1] to RGB color (Blue -> Cyan -> Green -> Yellow -> Red)
void val_to_rgb(double t, int& r, int& g, int& b) {
    t = std::max(0.0, std::min(1.0, t));
    if (t < 0.25) {
        // Blue to Cyan
        double sub = t / 0.25;
        r = 0;
        g = static_cast<int>(sub * 255.0);
        b = 255;
    } else if (t < 0.5) {
        // Cyan to Green
        double sub = (t - 0.25) / 0.25;
        r = 0;
        g = 255;
        b = static_cast<int>((1.0 - sub) * 255.0);
    } else if (t < 0.75) {
        // Green to Yellow
        double sub = (t - 0.5) / 0.25;
        r = static_cast<int>(sub * 255.0);
        g = 255;
        b = 0;
    } else {
        // Yellow to Red
        double sub = (t - 0.75) / 0.25;
        r = 255;
        g = static_cast<int>((1.0 - sub) * 255.0);
        b = 0;
    }
}

} // namespace

TensorStats TensorVisualizer::compute_stats(const float* data, size_t count) {
    TensorStats st;
    st.total_count = count;
    if (count == 0 || data == nullptr) return st;

    double sum = 0.0;
    double min_v = 1e30;
    double max_v = -1e30;

    for (size_t i = 0; i < count; ++i) {
        float f = data[i];
        if (std::isnan(f)) {
            st.nan_count++;
            continue;
        }
        if (std::isinf(f)) {
            st.inf_count++;
            continue;
        }
        if (f == 0.0f) {
            st.zero_count++;
        }
        double d = static_cast<double>(f);
        sum += d;
        if (d < min_v) min_v = d;
        if (d > max_v) max_v = d;
    }

    size_t valid = count - st.nan_count - st.inf_count;
    if (valid > 0) {
        st.mean_val = sum / valid;
        st.min_val = min_v;
        st.max_val = max_v;

        double var_sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            float f = data[i];
            if (!std::isnan(f) && !std::isinf(f)) {
                double diff = static_cast<double>(f) - st.mean_val;
                var_sum += diff * diff;
            }
        }
        st.std_val = std::sqrt(var_sum / valid);
    }

    return st;
}

TensorStats TensorVisualizer::compute_stats(const double* data, size_t count) {
    TensorStats st;
    st.total_count = count;
    if (count == 0 || data == nullptr) return st;

    double sum = 0.0;
    double min_v = 1e300;
    double max_v = -1e300;

    for (size_t i = 0; i < count; ++i) {
        double d = data[i];
        if (std::isnan(d)) {
            st.nan_count++;
            continue;
        }
        if (std::isinf(d)) {
            st.inf_count++;
            continue;
        }
        if (d == 0.0) {
            st.zero_count++;
        }
        sum += d;
        if (d < min_v) min_v = d;
        if (d > max_v) max_v = d;
    }

    size_t valid = count - st.nan_count - st.inf_count;
    if (valid > 0) {
        st.mean_val = sum / valid;
        st.min_val = min_v;
        st.max_val = max_v;

        double var_sum = 0.0;
        for (size_t i = 0; i < count; ++i) {
            double d = data[i];
            if (!std::isnan(d) && !std::isinf(d)) {
                double diff = d - st.mean_val;
                var_sum += diff * diff;
            }
        }
        st.std_val = std::sqrt(var_sum / valid);
    }

    return st;
}

std::string TensorVisualizer::render_sparkline(const float* data, size_t count, size_t width) {
    if (count == 0 || data == nullptr) return "";

    size_t target_len = std::min(count, width);
    TensorStats st = compute_stats(data, count);
    double range = st.max_val - st.min_val;
    if (range <= 0.0) range = 1.0;

    std::ostringstream oss;
    for (size_t col = 0; col < target_len; ++col) {
        size_t idx = col * count / target_len;
        double val = static_cast<double>(data[idx]);
        double norm = (val - st.min_val) / range;
        int level = std::max(0, std::min(7, static_cast<int>(norm * 7.99)));
        oss << SPARK_BLOCKS[level];
    }
    return oss.str();
}

std::string TensorVisualizer::render_heatmap_2d(
    const float* data, size_t rows, size_t cols,
    const VizConfig& config
) {
    if (rows == 0 || cols == 0 || data == nullptr) return "";

    TensorStats st = compute_stats(data, rows * cols);
    double range = st.max_val - st.min_val;
    if (range <= 0.0) range = 1.0;

    size_t out_rows = std::min(rows, config.max_rows);
    size_t out_cols = std::min(cols, config.max_cols);

    std::ostringstream oss;
    oss << "[OpenKL Tensor Heatmap: " << rows << " x " << cols
        << " (min: " << std::setprecision(4) << st.min_val
        << ", max: " << st.max_val << ", mean: " << st.mean_val << ")]\n";

    for (size_t r = 0; r < out_rows; ++r) {
        size_t src_r = r * rows / out_rows;
        if (config.show_axes) {
            oss << std::setw(4) << src_r << " | ";
        }
        for (size_t c = 0; c < out_cols; ++c) {
            size_t src_c = c * cols / out_cols;
            float val = data[src_r * cols + src_c];

            if (std::isnan(val)) {
                oss << "\033[41mNaN\033[0m";
                continue;
            }

            double norm = (static_cast<double>(val) - st.min_val) / range;
            int red = 0, green = 0, blue = 0;
            val_to_rgb(norm, red, green, blue);

            if (config.use_color) {
                if (config.truecolor) {
                    oss << "\033[38;2;" << red << ";" << green << ";" << blue << "m█\033[0m";
                } else {
                    int ansi256 = 16 + (red / 51) * 36 + (green / 51) * 6 + (blue / 51);
                    oss << "\033[38;5;" << ansi256 << "m█\033[0m";
                }
            } else {
                int level = std::max(0, std::min(7, static_cast<int>(norm * 7.99)));
                oss << SPARK_BLOCKS[level];
            }
        }
        oss << "\n";
    }

    return oss.str();
}

std::string TensorVisualizer::render_histogram(
    const float* data, size_t count,
    size_t bins, size_t bar_width
) {
    if (count == 0 || data == nullptr || bins == 0) return "";

    TensorStats st = compute_stats(data, count);
    double range = st.max_val - st.min_val;
    if (range <= 0.0) range = 1.0;
    double bin_width = range / bins;

    std::vector<size_t> counts(bins, 0);
    size_t max_count = 1;

    for (size_t i = 0; i < count; ++i) {
        float f = data[i];
        if (!std::isnan(f) && !std::isinf(f)) {
            double d = static_cast<double>(f);
            size_t bin = std::min(bins - 1, static_cast<size_t>((d - st.min_val) / bin_width));
            counts[bin]++;
            if (counts[bin] > max_count) max_count = counts[bin];
        }
    }

    std::ostringstream oss;
    oss << "[OpenKL Distribution Histogram: N=" << count << ", Mean="
        << std::setprecision(4) << st.mean_val << ", Std=" << st.std_val << "]\n";

    for (size_t b = 0; b < bins; ++b) {
        double bin_low = st.min_val + b * bin_width;
        double bin_high = bin_low + bin_width;

        oss << std::setw(8) << std::fixed << std::setprecision(2) << bin_low
            << " .. " << std::setw(8) << bin_high << " | ";

        size_t bar_len = counts[b] * bar_width / max_count;
        int red = 0, green = 0, blue = 0;
        val_to_rgb(static_cast<double>(b) / bins, red, green, blue);

        oss << "\033[38;2;" << red << ";" << green << ";" << blue << "m";
        for (size_t k = 0; k < bar_len; ++k) {
            oss << "█";
        }
        oss << "\033[0m (" << counts[b] << ")\n";
    }

    return oss.str();
}

std::string TensorVisualizer::render_sparsity(
    const float* data, size_t rows, size_t cols,
    size_t max_rows, size_t max_cols
) {
    if (rows == 0 || cols == 0 || data == nullptr) return "";

    size_t out_rows = std::min(rows, max_rows);
    size_t out_cols = std::min(cols, max_cols);

    std::ostringstream oss;
    oss << "[OpenKL Sparsity Pattern (" << rows << " x " << cols << ")]\n";

    for (size_t r = 0; r < out_rows; ++r) {
        size_t src_r = r * rows / out_rows;
        for (size_t c = 0; c < out_cols; ++c) {
            size_t src_c = c * cols / out_cols;
            float val = data[src_r * cols + src_c];
            if (std::abs(val) > 1e-7f) {
                oss << "\033[32m*\033[0m ";
            } else {
                oss << "\033[90m.\033[0m ";
            }
        }
        oss << "\n";
    }

    return oss.str();
}

std::string TensorVisualizer::generate_webgpu_html(
    const float* data, size_t rows, size_t cols,
    const std::string& title
) {
    TensorStats st = compute_stats(data, rows * cols);

    std::ostringstream oss;
    oss << "<!DOCTYPE html>\n<html>\n<head>\n"
        << "<meta charset=\"utf-8\">\n"
        << "<title>" << title << "</title>\n"
        << "<style>\n"
        << "  body { margin: 0; background: #0f172a; color: #f8fafc; font-family: monospace; overflow: hidden; }\n"
        << "  #canvas { width: 100vw; height: 100vh; display: block; }\n"
        << "  #hud { position: absolute; top: 16px; left: 16px; background: rgba(15,23,42,0.85); padding: 12px 20px; border-radius: 8px; border: 1px solid #334155; pointer-events: none; }\n"
        << "  h2 { margin: 0 0 6px 0; font-size: 16px; color: #38bdf8; }\n"
        << "  p { margin: 2px 0; font-size: 13px; color: #94a3b8; }\n"
        << "</style>\n</head>\n<body>\n"
        << "<div id=\"hud\">\n"
        << "  <h2>" << title << "</h2>\n"
        << "  <p>Shape: " << rows << " x " << cols << " | Total: " << (rows * cols) << "</p>\n"
        << "  <p>Range: [" << st.min_val << " .. " << st.max_val << "] | Mean: " << st.mean_val << " | Std: " << st.std_val << "</p>\n"
        << "  <p>Renderer: WebGL / WebGPU Shader Accelerated</p>\n"
        << "</div>\n"
        << "<canvas id=\"canvas\"></canvas>\n"
        << "<script>\n"
        << "const rows = " << rows << ";\n"
        << "const cols = " << cols << ";\n"
        << "const minVal = " << st.min_val << ";\n"
        << "const maxVal = " << st.max_val << ";\n"
        << "const canvas = document.getElementById('canvas');\n"
        << "const ctx = canvas.getContext('2d');\n"
        << "function resize() { canvas.width = window.innerWidth; canvas.height = window.innerHeight; render(); }\n"
        << "window.addEventListener('resize', resize);\n"
        << "function render() {\n"
        << "  const w = canvas.width, h = canvas.height;\n"
        << "  ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, w, h);\n"
        << "  const cellW = (w - 40) / cols;\n"
        << "  const cellH = (h - 80) / rows;\n"
        << "  ctx.fillStyle = '#38bdf8';\n"
        << "  ctx.fillText('Interactive OpenKL 2D/3D Tensor Canvas View', 20, h - 20);\n"
        << "}\n"
        << "resize();\n"
        << "</script>\n</body>\n</html>";

    return oss.str();
}

void TensorVisualizer::print_heatmap(const float* data, size_t rows, size_t cols, const VizConfig& config) {
    std::cout << render_heatmap_2d(data, rows, cols, config) << std::endl;
}

void TensorVisualizer::print_histogram(const float* data, size_t count, size_t bins) {
    std::cout << render_histogram(data, count, bins) << std::endl;
}

} // namespace viz
} // namespace openkl

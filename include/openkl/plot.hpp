#pragma once

#include "openkl/ndarray.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace plot {

struct Color {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 255;

    Color() = default;
    Color(uint8_t red, uint8_t green, uint8_t blue, uint8_t alpha = 255)
        : r(red), g(green), b(blue), a(alpha) {}

    static Color from_hex(const std::string& hex);
};

struct Viewport {
    int x = 0;
    int y = 0;
    int width = 800;
    int height = 600;
    double x_min = 0.0;
    double x_max = 1.0;
    double y_min = 0.0;
    double y_max = 1.0;
    bool log_x = false;
    bool log_y = false;

    std::pair<int, int> project(double dx, double dy) const;
};

class Framebuffer {
public:
    Framebuffer(int width, int height, double dpi_scale = 1.0);
    ~Framebuffer() = default;

    int width() const { return width_; }
    int height() const { return height_; }
    double dpi_scale() const { return dpi_scale_; }
    size_t stride() const { return static_cast<size_t>(width_) * 4; }
    size_t size_bytes() const { return static_cast<size_t>(width_) * height_ * 4; }
    const uint8_t* raw_data() const { return pixels_.data(); }
    uint8_t* raw_data() { return pixels_.data(); }

    void clear(const Color& color = Color(255, 255, 255, 255));
    void set_pixel(int x, int y, const Color& color);
    void blend_pixel(int x, int y, const Color& color);

    // High-speed Sub-pixel Line rasterizer (Xiaolin Wu)
    void draw_line(double x0, double y0, double x1, double y1, const Color& color, double width = 1.0);
    void draw_polyline(const double* xs, const double* ys, size_t count, const Color& color, double width = 1.0);

    // Massive point scatter renderer
    void draw_points(const double* xs, const double* ys, size_t count, double radius, const Color& color);

    // Shapes
    void draw_rect(int x, int y, int w, int h, const Color& color, bool fill = false);

    // Typography
    void draw_text(int x, int y, const std::string& text, const Color& color, int size = 12);

    // Colormap lookups
    static Color sample_colormap(const std::string& name, double val); // val in [0, 1]

    // Export to NDArray (Zero-Copy) & PNG
    std::shared_ptr<NDArray> to_ndarray() const;
    void save_png(const std::string& filepath) const;

private:
    int width_;
    int height_;
    double dpi_scale_;
    std::vector<uint8_t> pixels_; // RGBA8
};

// High-level Figure & Axis Container
class Figure {
public:
    Figure(int width = 800, int height = 600, double dpi = 100.0);

    void plot(const NDArray& x, const NDArray& y, const std::string& label = "", const std::string& color = "blue", double line_width = 1.5);
    void scatter(const NDArray& x, const NDArray& y, double s = 4.0, const std::string& color = "red", double alpha = 1.0);
    void set_title(const std::string& title);
    void set_xlabel(const std::string& label);
    void set_ylabel(const std::string& label);
    void grid(bool enable = true);

    void render();
    std::shared_ptr<NDArray> to_numpy();
    void savefig(const std::string& filepath);

    const Framebuffer& framebuffer() const { return *fb_; }

private:
    int width_;
    int height_;
    double dpi_;
    std::unique_ptr<Framebuffer> fb_;
    std::string title_;
    std::string xlabel_;
    std::string ylabel_;
    bool show_grid_ = true;

    struct LinePlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> y;
        Color color;
        double width;
    };

    struct ScatterPlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> y;
        Color color;
        double size;
        double alpha;
    };

    std::vector<LinePlot> lines_;
    std::vector<ScatterPlot> scatters_;
};

} // namespace plot
} // namespace openkl

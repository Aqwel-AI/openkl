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

    // Polygon & Shapes
    void draw_polygon(const double* xs, const double* ys, size_t count, const Color& color, bool fill = true);
    void draw_circle(double cx, double cy, double radius, const Color& color, bool fill = true);
    void draw_rect(int x, int y, int w, int h, const Color& color, bool fill = false);
    void draw_text(int x, int y, const std::string& text, const Color& color, int size = 12);
    void draw_image(const uint8_t* rgba, int img_w, int img_h, int dst_x, int dst_y, int dst_w, int dst_h);

    // Colormap lookups
    static Color sample_colormap(const std::string& name, double val); // val in [0, 1]

    // Export functions
    std::shared_ptr<NDArray> to_ndarray() const;
    std::vector<uint8_t> encode_png() const;
    std::vector<uint8_t> encode_bmp() const;
    std::vector<uint8_t> encode_ppm() const;
    void save_png(const std::string& filepath) const;
    void save_bmp(const std::string& filepath) const;
    void save_ppm(const std::string& filepath) const;

private:
    int width_;
    int height_;
    double dpi_scale_;
    std::vector<uint8_t> pixels_; // RGBA8
};

// High-level Figure Container
class Figure {
public:
    Figure(int width = 800, int height = 600, double dpi = 100.0);

    // Plot primitives
    void plot(const NDArray& x, const NDArray& y, const std::string& label = "", const std::string& color = "blue", double line_width = 1.5);
    void scatter(const NDArray& x, const NDArray& y, double s = 4.0, const std::string& color = "red", double alpha = 1.0, const std::string& label = "");
    void bar(const NDArray& x, const NDArray& height, double width = 0.8, const NDArray* bottom = nullptr, const std::string& color = "blue", const std::string& label = "");
    void barh(const NDArray& y, const NDArray& width, double height = 0.8, const NDArray* left = nullptr, const std::string& color = "blue", const std::string& label = "");
    void hist(const NDArray& x, int bins = 10, bool density = false, bool cumulative = false, const std::string& color = "blue", const std::string& label = "");
    void hist2d(const NDArray& x, const NDArray& y, int bins_x = 50, int bins_y = 50, const std::string& cmap = "viridis");
    void candlestick(const NDArray& x, const NDArray& open, const NDArray& high, const NDArray& low, const NDArray& close, double width = 0.6);
    void waveform(const NDArray& y, const std::string& color = "blue");
    void fill_between(const NDArray& x, const NDArray& y1, const NDArray& y2, const std::string& color = "blue", double alpha = 0.3, const std::string& label = "");
    void axvline(double x, const std::string& color = "gray", double width = 1.0);
    void axhline(double y, const std::string& color = "gray", double width = 1.0);
    void axvspan(double xmin, double xmax, const std::string& color = "blue", double alpha = 0.2);
    void axhspan(double ymin, double ymax, const std::string& color = "blue", double alpha = 0.2);
    void text(double x, double y, const std::string& s, const std::string& color = "black", int size = 12);
    void imshow(const NDArray& img, const std::string& cmap = "viridis", double vmin = 0.0, double vmax = 0.0);
    void scatter3d(const NDArray& x, const NDArray& y, const NDArray& z, double s = 4.0, const std::string& color = "blue", double elev = 30.0, double azim = -60.0);
    void surface3d(const NDArray& X, const NDArray& Y, const NDArray& Z, const std::string& cmap = "viridis", double elev = 30.0, double azim = -60.0);

    // Interactive spatial queries (Phase 194)
    int64_t hit_test(double screen_x, double screen_y, double max_dist = 10.0) const;
    std::vector<int64_t> select_rect(double x0, double y0, double x1, double y1) const;

    // Layout, styling, limits
    void set_title(const std::string& title);
    void set_xlabel(const std::string& label);
    void set_ylabel(const std::string& label);
    void set_xlim(double min_val, double max_val);
    void set_ylim(double min_val, double max_val);
    void grid(bool enable = true);
    void legend(const std::string& loc = "best");

    void render();
    std::shared_ptr<NDArray> to_numpy();
    std::vector<uint8_t> to_png_bytes();
    void savefig(const std::string& filepath);
    void save_svg(const std::string& filepath);
    void save_pdf(const std::string& filepath);
    void save_eps(const std::string& filepath);
    void save_html(const std::string& filepath);
    std::string to_svg();

    const Framebuffer& framebuffer() const { return *fb_; }
    int width() const { return width_; }
    int height() const { return height_; }
    double dpi() const { return dpi_; }

private:
    int width_;
    int height_;
    double dpi_;
    std::unique_ptr<Framebuffer> fb_;
    std::string title_;
    std::string xlabel_;
    std::string ylabel_;
    bool show_grid_ = true;
    bool show_legend_ = false;
    std::string legend_loc_ = "best";

    bool custom_xlim_ = false;
    double x_min_ = 0.0;
    double x_max_ = 1.0;
    bool custom_ylim_ = false;
    double y_min_ = 0.0;
    double y_max_ = 1.0;

    struct LinePlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> y;
        Color color;
        double width;
        std::string label;
    };

    struct ScatterPlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> y;
        Color color;
        double size;
        double alpha;
        std::string label;
    };

    struct BarPlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> height;
        double width;
        std::shared_ptr<NDArray> bottom;
        Color color;
        std::string label;
    };

    struct BarhPlot {
        std::shared_ptr<NDArray> y;
        std::shared_ptr<NDArray> width;
        double height;
        std::shared_ptr<NDArray> left;
        Color color;
        std::string label;
    };

    struct FillBetweenPlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> y1;
        std::shared_ptr<NDArray> y2;
        Color color;
        double alpha;
        std::string label;
    };

    struct SpanPlot {
        bool is_vertical;
        double vmin;
        double vmax;
        Color color;
        double alpha;
    };

    struct LineSpanPlot {
        bool is_vertical;
        double val;
        Color color;
        double width;
    };

    struct TextPlot {
        double x;
        double y;
        std::string s;
        Color color;
        int size;
    };

    struct ImshowPlot {
        std::shared_ptr<NDArray> img;
        std::string cmap;
        double vmin;
        double vmax;
    };

    struct CandlestickPlot {
        std::shared_ptr<NDArray> x;
        std::shared_ptr<NDArray> open;
        std::shared_ptr<NDArray> high;
        std::shared_ptr<NDArray> low;
        std::shared_ptr<NDArray> close;
        double width;
    };

    std::vector<LinePlot> lines_;
    std::vector<ScatterPlot> scatters_;
    std::vector<BarPlot> bars_;
    std::vector<BarhPlot> barhs_;
    std::vector<FillBetweenPlot> fills_;
    std::vector<SpanPlot> spans_;
    std::vector<LineSpanPlot> line_spans_;
    std::vector<TextPlot> texts_;
    std::vector<ImshowPlot> imshows_;
    std::vector<CandlestickPlot> candlesticks_;
};

} // namespace plot
} // namespace openkl

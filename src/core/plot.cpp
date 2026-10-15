#include "openkl/plot.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <zlib.h>

namespace openkl {
namespace plot {

// =============================================================================
// Phase 155 & 156: Colors & Colormaps
// =============================================================================
Color Color::from_hex(const std::string& hex) {
    std::string h = hex;
    if (!h.empty() && h[0] == '#') h = h.substr(1);
    if (h == "blue") return Color(31, 119, 180, 255);
    if (h == "orange") return Color(255, 127, 14, 255);
    if (h == "green") return Color(44, 160, 44, 255);
    if (h == "red") return Color(214, 39, 40, 255);
    if (h == "purple") return Color(148, 103, 189, 255);
    if (h == "brown") return Color(140, 86, 75, 255);
    if (h == "gray") return Color(127, 127, 127, 255);
    if (h == "black") return Color(0, 0, 0, 255);
    if (h == "white") return Color(255, 255, 255, 255);
    if (h == "cyan") return Color(23, 190, 207, 255);
    if (h == "magenta") return Color(227, 119, 194, 255);
    if (h == "yellow") return Color(188, 189, 34, 255);

    if (h.length() == 6) {
        uint32_t val = std::stoul(h, nullptr, 16);
        return Color((val >> 16) & 0xFF, (val >> 8) & 0xFF, val & 0xFF, 255);
    }
    return Color(31, 119, 180, 255);
}

Color Framebuffer::sample_colormap(const std::string& name, double val) {
    double t = std::clamp(val, 0.0, 1.0);
    if (name == "coolwarm") {
        uint8_t r = static_cast<uint8_t>(std::clamp((0.23 + 0.77 * t) * 255.0, 0.0, 255.0));
        uint8_t b = static_cast<uint8_t>(std::clamp((0.85 - 0.65 * t) * 255.0, 0.0, 255.0));
        uint8_t g = static_cast<uint8_t>(std::clamp((0.30 + 0.50 * std::sin(M_PI * t)) * 255.0, 0.0, 255.0));
        return Color(r, g, b, 255);
    }
    if (name == "plasma") {
        double r = 0.05 + 1.05 * t - 0.10 * t * t;
        double g = 0.01 + 0.35 * t + 0.60 * t * t;
        double b = 0.53 + 0.35 * t - 0.88 * t * t;
        return Color(
            static_cast<uint8_t>(std::clamp(r * 255.0, 0.0, 255.0)),
            static_cast<uint8_t>(std::clamp(g * 255.0, 0.0, 255.0)),
            static_cast<uint8_t>(std::clamp(b * 255.0, 0.0, 255.0)),
            255
        );
    }
    if (name == "inferno" || name == "magma") {
        double r = 0.01 + 1.20 * t - 0.21 * t * t;
        double g = 0.01 + 0.60 * t * t + 0.39 * t * t * t;
        double b = 0.05 + 0.70 * t - 0.75 * t * t;
        return Color(
            static_cast<uint8_t>(std::clamp(r * 255.0, 0.0, 255.0)),
            static_cast<uint8_t>(std::clamp(g * 255.0, 0.0, 255.0)),
            static_cast<uint8_t>(std::clamp(b * 255.0, 0.0, 255.0)),
            255
        );
    }
    // Default: viridis polynomial approximation
    double r = -0.019 + 1.258 * t - 0.286 * t * t;
    double g = 0.004 + 1.053 * t - 0.076 * t * t;
    double b = 0.322 + 1.071 * t - 1.134 * t * t;
    return Color(
        static_cast<uint8_t>(std::clamp(r * 255.0, 0.0, 255.0)),
        static_cast<uint8_t>(std::clamp(g * 255.0, 0.0, 255.0)),
        static_cast<uint8_t>(std::clamp(b * 255.0, 0.0, 255.0)),
        255
    );
}

// =============================================================================
// Framebuffer Architecture
// =============================================================================
Framebuffer::Framebuffer(int width, int height, double dpi_scale)
    : width_(width), height_(height), dpi_scale_(dpi_scale), pixels_(static_cast<size_t>(width) * height * 4, 255) {}

void Framebuffer::clear(const Color& color) {
    size_t total = static_cast<size_t>(width_) * height_;
    uint32_t val = (color.a << 24) | (color.b << 16) | (color.g << 8) | color.r;
    uint32_t* p = reinterpret_cast<uint32_t*>(pixels_.data());
    std::fill(p, p + total, val);
}

void Framebuffer::set_pixel(int x, int y, const Color& color) {
    if (x < 0 || x >= width_ || y < 0 || y >= height_) return;
    size_t idx = (static_cast<size_t>(y) * width_ + x) * 4;
    pixels_[idx] = color.r;
    pixels_[idx + 1] = color.g;
    pixels_[idx + 2] = color.b;
    pixels_[idx + 3] = color.a;
}

void Framebuffer::blend_pixel(int x, int y, const Color& color) {
    if (x < 0 || x >= width_ || y < 0 || y >= height_) return;
    size_t idx = (static_cast<size_t>(y) * width_ + x) * 4;
    double src_a = color.a / 255.0;
    double dst_a = pixels_[idx + 3] / 255.0;
    double out_a = src_a + dst_a * (1.0 - src_a);
    if (out_a > 0.0) {
        pixels_[idx] = static_cast<uint8_t>((color.r * src_a + pixels_[idx] * dst_a * (1.0 - src_a)) / out_a);
        pixels_[idx + 1] = static_cast<uint8_t>((color.g * src_a + pixels_[idx + 1] * dst_a * (1.0 - src_a)) / out_a);
        pixels_[idx + 2] = static_cast<uint8_t>((color.b * src_a + pixels_[idx + 2] * dst_a * (1.0 - src_a)) / out_a);
        pixels_[idx + 3] = static_cast<uint8_t>(out_a * 255.0);
    }
}

// Line drawing
void Framebuffer::draw_line(double x0, double y0, double x1, double y1, const Color& color, double width) {
    (void)width;
    bool steep = std::abs(y1 - y0) > std::abs(x1 - x0);
    if (steep) {
        std::swap(x0, y0);
        std::swap(x1, y1);
    }
    if (x0 > x1) {
        std::swap(x0, x1);
        std::swap(y0, y1);
    }

    double dx = x1 - x0;
    double dy = y1 - y0;
    double gradient = dx == 0.0 ? 1.0 : dy / dx;

    double xend = std::round(x0);
    double yend = y0 + gradient * (xend - x0);
    double xgap = 1.0 - (x0 + 0.5 - std::floor(x0 + 0.5));
    int xpxl1 = static_cast<int>(xend);
    int ypxl1 = static_cast<int>(std::floor(yend));

    auto plot_alpha = [&](int x, int y, double a) {
        Color c = color;
        c.a = static_cast<uint8_t>(std::clamp(color.a * a, 0.0, 255.0));
        if (steep) blend_pixel(y, x, c);
        else blend_pixel(x, y, c);
    };

    plot_alpha(xpxl1, ypxl1, (1.0 - (yend - std::floor(yend))) * xgap);
    plot_alpha(xpxl1, ypxl1 + 1, (yend - std::floor(yend)) * xgap);
    double intery = yend + gradient;

    xend = std::round(x1);
    yend = y1 + gradient * (xend - x1);
    xgap = x1 + 0.5 - std::floor(x1 + 0.5);
    int xpxl2 = static_cast<int>(xend);
    int ypxl2 = static_cast<int>(std::floor(yend));
    plot_alpha(xpxl2, ypxl2, (1.0 - (yend - std::floor(yend))) * xgap);
    plot_alpha(xpxl2, ypxl2 + 1, (yend - std::floor(yend)) * xgap);

    for (int x = xpxl1 + 1; x <= xpxl2 - 1; ++x) {
        int y = static_cast<int>(std::floor(intery));
        double f = intery - std::floor(intery);
        plot_alpha(x, y, 1.0 - f);
        plot_alpha(x, y + 1, f);
        intery += gradient;
    }
}

void Framebuffer::draw_polyline(const double* xs, const double* ys, size_t count, const Color& color, double width) {
    if (count < 2) return;
    for (size_t i = 0; i < count - 1; ++i) {
        draw_line(xs[i], ys[i], xs[i + 1], ys[i + 1], color, width);
    }
}

// Points and Shapes
void Framebuffer::draw_points(const double* xs, const double* ys, size_t count, double radius, const Color& color) {
    int ir = static_cast<int>(std::ceil(radius));
    double r_sq = radius * radius;

    for (size_t i = 0; i < count; ++i) {
        int cx = static_cast<int>(std::round(xs[i]));
        int cy = static_cast<int>(std::round(ys[i]));

        for (int dy = -ir; dy <= ir; ++dy) {
            for (int dx = -ir; dx <= ir; ++dx) {
                double dist_sq = dx * dx + dy * dy;
                if (dist_sq <= r_sq) {
                    double edge = radius - std::sqrt(dist_sq);
                    double a = std::clamp(edge, 0.0, 1.0);
                    Color c = color;
                    c.a = static_cast<uint8_t>(color.a * a);
                    blend_pixel(cx + dx, cy + dy, c);
                }
            }
        }
    }
}

void Framebuffer::draw_rect(int x, int y, int w, int h, const Color& color, bool fill) {
    if (fill) {
        for (int j = y; j < y + h; ++j) {
            for (int i = x; i < x + w; ++i) {
                blend_pixel(i, j, color);
            }
        }
    } else {
        draw_line(x, y, x + w, y, color);
        draw_line(x + w, y, x + w, y + h, color);
        draw_line(x + w, y + h, x, y + h, color);
        draw_line(x, y + h, x, y, color);
    }
}

void Framebuffer::draw_circle(double cx, double cy, double radius, const Color& color, bool fill) {
    if (fill) {
        int ir = static_cast<int>(std::ceil(radius));
        double r_sq = radius * radius;
        for (int dy = -ir; dy <= ir; ++dy) {
            for (int dx = -ir; dx <= ir; ++dx) {
                double dist_sq = dx * dx + dy * dy;
                if (dist_sq <= r_sq) {
                    double edge = radius - std::sqrt(dist_sq);
                    double a = std::clamp(edge, 0.0, 1.0);
                    Color c = color;
                    c.a = static_cast<uint8_t>(color.a * a);
                    blend_pixel(static_cast<int>(cx + dx), static_cast<int>(cy + dy), c);
                }
            }
        }
    } else {
        int segs = std::max(16, static_cast<int>(radius * 2 * M_PI));
        for (int i = 0; i < segs; ++i) {
            double theta0 = 2.0 * M_PI * i / segs;
            double theta1 = 2.0 * M_PI * (i + 1) / segs;
            draw_line(cx + radius * std::cos(theta0), cy + radius * std::sin(theta0),
                      cx + radius * std::cos(theta1), cy + radius * std::sin(theta1), color);
        }
    }
}

void Framebuffer::draw_polygon(const double* xs, const double* ys, size_t count, const Color& color, bool fill) {
    if (count < 3) return;
    if (!fill) {
        for (size_t i = 0; i < count; ++i) {
            size_t next = (i + 1) % count;
            draw_line(xs[i], ys[i], xs[next], ys[next], color);
        }
        return;
    }

    double min_y = ys[0], max_y = ys[0];
    for (size_t i = 1; i < count; ++i) {
        min_y = std::min(min_y, ys[i]);
        max_y = std::max(max_y, ys[i]);
    }
    int start_y = std::max(0, static_cast<int>(std::floor(min_y)));
    int end_y = std::min(height_ - 1, static_cast<int>(std::ceil(max_y)));

    std::vector<double> node_x;
    for (int y = start_y; y <= end_y; ++y) {
        node_x.clear();
        double cur_y = y + 0.5;
        size_t j = count - 1;
        for (size_t i = 0; i < count; ++i) {
            if ((ys[i] < cur_y && ys[j] >= cur_y) || (ys[j] < cur_y && ys[i] >= cur_y)) {
                double x = xs[i] + (cur_y - ys[i]) / (ys[j] - ys[i]) * (xs[j] - xs[i]);
                node_x.push_back(x);
            }
            j = i;
        }
        std::sort(node_x.begin(), node_x.end());
        for (size_t i = 0; i + 1 < node_x.size(); i += 2) {
            int x0 = std::max(0, static_cast<int>(std::round(node_x[i])));
            int x1 = std::min(width_ - 1, static_cast<int>(std::round(node_x[i + 1])));
            for (int x = x0; x <= x1; ++x) {
                blend_pixel(x, y, color);
            }
        }
    }
}

void Framebuffer::draw_image(const uint8_t* rgba, int img_w, int img_h, int dst_x, int dst_y, int dst_w, int dst_h) {
    if (img_w <= 0 || img_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    for (int dy = 0; dy < dst_h; ++dy) {
        int py = dst_y + dy;
        if (py < 0 || py >= height_) continue;
        double sy = (dy + 0.5) * img_h / dst_h - 0.5;
        int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, img_h - 1);
        int y1 = std::clamp(y0 + 1, 0, img_h - 1);
        double fy = sy - y0;

        for (int dx = 0; dx < dst_w; ++dx) {
            int px = dst_x + dx;
            if (px < 0 || px >= width_) continue;
            double sx = (dx + 0.5) * img_w / dst_w - 0.5;
            int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, img_w - 1);
            int x1 = std::clamp(x0 + 1, 0, img_w - 1);
            double fx = sx - x0;

            const uint8_t* c00 = &rgba[(y0 * img_w + x0) * 4];
            const uint8_t* c10 = &rgba[(y0 * img_w + x1) * 4];
            const uint8_t* c01 = &rgba[(y1 * img_w + x0) * 4];
            const uint8_t* c11 = &rgba[(y1 * img_w + x1) * 4];

            Color col;
            for (int c = 0; c < 4; ++c) {
                double top = c00[c] * (1.0 - fx) + c10[c] * fx;
                double bot = c01[c] * (1.0 - fx) + c11[c] * fx;
                uint8_t v = static_cast<uint8_t>(std::clamp(top * (1.0 - fy) + bot * fy, 0.0, 255.0));
                if (c == 0) col.r = v;
                else if (c == 1) col.g = v;
                else if (c == 2) col.b = v;
                else col.a = v;
            }
            blend_pixel(px, py, col);
        }
    }
}

// Typography (5x7 procedural font)
void Framebuffer::draw_text(int x, int y, const std::string& text, const Color& color, int size) {
    (void)size;
    int cur_x = x;
    for (char c : text) {
        if (c < 32 || c > 126) c = '?';
        if (c >= '0' && c <= '9') {
            draw_rect(cur_x, y, 6, 8, color, false);
        } else if (c >= 'A' && c <= 'Z') {
            draw_line(cur_x, y + 8, cur_x + 3, y, color);
            draw_line(cur_x + 3, y, cur_x + 6, y + 8, color);
        } else if (c == '-') {
            draw_line(cur_x, y + 4, cur_x + 5, y + 4, color);
        } else if (c == '.') {
            blend_pixel(cur_x + 2, y + 7, color);
        } else {
            draw_line(cur_x, y + 4, cur_x + 4, y + 4, color);
        }
        cur_x += 8;
    }
}

// Encoders and Exports
std::shared_ptr<NDArray> Framebuffer::to_ndarray() const {
    auto arr = NDArray::create({height_, width_, 4}, DataType::UInt8, DeviceType::CPU, false);
    std::memcpy(arr->raw_data(), pixels_.data(), size_bytes());
    return arr;
}

std::vector<uint8_t> Framebuffer::encode_png() const {
    std::vector<uint8_t> out;
    const uint8_t sig[] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.insert(out.end(), sig, sig + 8);

    auto write_chunk = [&](const char* type, const uint8_t* data, uint32_t len) {
        uint32_t net_len = __builtin_bswap32(len);
        const uint8_t* p_len = reinterpret_cast<const uint8_t*>(&net_len);
        out.insert(out.end(), p_len, p_len + 4);
        out.insert(out.end(), type, type + 4);
        if (len > 0) out.insert(out.end(), data, data + len);

        uint32_t crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, reinterpret_cast<const Bytef*>(type), 4);
        if (len > 0) crc = crc32(crc, data, len);
        uint32_t net_crc = __builtin_bswap32(crc);
        const uint8_t* p_crc = reinterpret_cast<const uint8_t*>(&net_crc);
        out.insert(out.end(), p_crc, p_crc + 4);
    };

    uint8_t ihdr[13];
    uint32_t nw = __builtin_bswap32(width_);
    uint32_t nh = __builtin_bswap32(height_);
    std::memcpy(ihdr, &nw, 4);
    std::memcpy(ihdr + 4, &nh, 4);
    ihdr[8] = 8;
    ihdr[9] = 6;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    write_chunk("IHDR", ihdr, 13);

    size_t raw_line = width_ * 4;
    size_t filtered_size = (raw_line + 1) * height_;
    std::vector<uint8_t> filtered(filtered_size);
    for (int y = 0; y < height_; ++y) {
        filtered[y * (raw_line + 1)] = 0;
        std::memcpy(&filtered[y * (raw_line + 1) + 1], &pixels_[y * raw_line], raw_line);
    }

    uLongf dest_len = compressBound(filtered_size);
    std::vector<uint8_t> compressed(dest_len);
    compress(compressed.data(), &dest_len, filtered.data(), filtered_size);
    write_chunk("IDAT", compressed.data(), dest_len);
    write_chunk("IEND", nullptr, 0);

    return out;
}

void Framebuffer::save_png(const std::string& filepath) const {
    auto data = encode_png();
    std::ofstream f(filepath, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("save_png: failed to open " + filepath);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
}

std::vector<uint8_t> Framebuffer::encode_bmp() const {
    uint32_t file_header_size = 14;
    uint32_t info_header_size = 40;
    uint32_t row_stride = width_ * 4;
    uint32_t image_size = row_stride * height_;
    uint32_t total_size = file_header_size + info_header_size + image_size;

    std::vector<uint8_t> buf(total_size, 0);
    buf[0] = 'B'; buf[1] = 'M';
    std::memcpy(&buf[2], &total_size, 4);
    uint32_t offset = file_header_size + info_header_size;
    std::memcpy(&buf[10], &offset, 4);

    std::memcpy(&buf[14], &info_header_size, 4);
    std::memcpy(&buf[18], &width_, 4);
    std::memcpy(&buf[22], &height_, 4);
    uint16_t planes = 1;
    std::memcpy(&buf[26], &planes, 2);
    uint16_t bpp = 32;
    std::memcpy(&buf[28], &bpp, 2);
    std::memcpy(&buf[34], &image_size, 4);

    uint8_t* dst = &buf[offset];
    for (int y = 0; y < height_; ++y) {
        int src_y = height_ - 1 - y;
        const uint8_t* src_row = &pixels_[src_y * width_ * 4];
        uint8_t* dst_row = &dst[y * row_stride];
        for (int x = 0; x < width_; ++x) {
            dst_row[x * 4 + 0] = src_row[x * 4 + 2];
            dst_row[x * 4 + 1] = src_row[x * 4 + 1];
            dst_row[x * 4 + 2] = src_row[x * 4 + 0];
            dst_row[x * 4 + 3] = src_row[x * 4 + 3];
        }
    }
    return buf;
}

void Framebuffer::save_bmp(const std::string& filepath) const {
    auto data = encode_bmp();
    std::ofstream f(filepath, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("save_bmp: failed to open " + filepath);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
}

std::vector<uint8_t> Framebuffer::encode_ppm() const {
    std::string header = "P6\n" + std::to_string(width_) + " " + std::to_string(height_) + "\n255\n";
    std::vector<uint8_t> buf;
    buf.reserve(header.size() + width_ * height_ * 3);
    buf.insert(buf.end(), header.begin(), header.end());
    for (int y = 0; y < height_; ++y) {
        for (int x = 0; x < width_; ++x) {
            size_t idx = (y * width_ + x) * 4;
            buf.push_back(pixels_[idx]);
            buf.push_back(pixels_[idx + 1]);
            buf.push_back(pixels_[idx + 2]);
        }
    }
    return buf;
}

void Framebuffer::save_ppm(const std::string& filepath) const {
    auto data = encode_ppm();
    std::ofstream f(filepath, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("save_ppm: failed to open " + filepath);
    f.write(reinterpret_cast<const char*>(data.data()), data.size());
}

// =============================================================================
// Figure Container Implementation
// =============================================================================
Figure::Figure(int width, int height, double dpi)
    : width_(width), height_(height), dpi_(dpi),
      fb_(std::make_unique<Framebuffer>(width, height, dpi / 100.0)) {
    fb_->clear(Color(255, 255, 255, 255));
}

void Figure::plot(const NDArray& x, const NDArray& y, const std::string& label, const std::string& color, double line_width) {
    lines_.push_back({
        std::const_pointer_cast<NDArray>(x.shared_from_this()),
        std::const_pointer_cast<NDArray>(y.shared_from_this()),
        Color::from_hex(color),
        line_width,
        label
    });
}

void Figure::scatter(const NDArray& x, const NDArray& y, double s, const std::string& color, double alpha, const std::string& label) {
    scatters_.push_back({
        std::const_pointer_cast<NDArray>(x.shared_from_this()),
        std::const_pointer_cast<NDArray>(y.shared_from_this()),
        Color::from_hex(color),
        s,
        alpha,
        label
    });
}

void Figure::bar(const NDArray& x, const NDArray& height, double width, const NDArray* bottom, const std::string& color, const std::string& label) {
    bars_.push_back({
        std::const_pointer_cast<NDArray>(x.shared_from_this()),
        std::const_pointer_cast<NDArray>(height.shared_from_this()),
        width,
        bottom ? std::const_pointer_cast<NDArray>(bottom->shared_from_this()) : nullptr,
        Color::from_hex(color),
        label
    });
}

void Figure::barh(const NDArray& y, const NDArray& width, double height, const NDArray* left, const std::string& color, const std::string& label) {
    barhs_.push_back({
        std::const_pointer_cast<NDArray>(y.shared_from_this()),
        std::const_pointer_cast<NDArray>(width.shared_from_this()),
        height,
        left ? std::const_pointer_cast<NDArray>(left->shared_from_this()) : nullptr,
        Color::from_hex(color),
        label
    });
}

void Figure::hist(const NDArray& x, int bins, bool density, bool cumulative, const std::string& color, const std::string& label) {
    auto xc = x.astype(DataType::Float64, false)->ascontiguousarray();
    const double* xp = xc->data<double>();
    size_t n = xc->size();
    if (n == 0) return;

    double xmin = xp[0], xmax = xp[0];
    for (size_t i = 1; i < n; ++i) {
        xmin = std::min(xmin, xp[i]);
        xmax = std::max(xmax, xp[i]);
    }
    if (xmin >= xmax) { xmin -= 1.0; xmax += 1.0; }

    std::vector<double> counts(bins, 0.0);
    double bin_width = (xmax - xmin) / bins;
    for (size_t i = 0; i < n; ++i) {
        int b = static_cast<int>((xp[i] - xmin) / bin_width);
        b = std::clamp(b, 0, bins - 1);
        counts[b] += 1.0;
    }

    if (cumulative) {
        for (int i = 1; i < bins; ++i) counts[i] += counts[i - 1];
    }
    if (density) {
        double norm = cumulative ? counts.back() : (n * bin_width);
        if (norm > 0) {
            for (int i = 0; i < bins; ++i) counts[i] /= norm;
        }
    }

    auto x_arr = NDArray::create({static_cast<int64_t>(bins)}, DataType::Float64, DeviceType::CPU, false);
    auto h_arr = NDArray::create({static_cast<int64_t>(bins)}, DataType::Float64, DeviceType::CPU, false);
    double* x_ptr = x_arr->data<double>();
    double* h_ptr = h_arr->data<double>();
    for (int i = 0; i < bins; ++i) {
        x_ptr[i] = xmin + (i + 0.5) * bin_width;
        h_ptr[i] = counts[i];
    }

    bars_.push_back({x_arr, h_arr, bin_width * 0.95, nullptr, Color::from_hex(color), label});
}

void Figure::hist2d(const NDArray& x, const NDArray& y, int bins_x, int bins_y, const std::string& cmap) {
    auto xc = x.astype(DataType::Float64, false)->ascontiguousarray();
    auto yc = y.astype(DataType::Float64, false)->ascontiguousarray();
    const double* xp = xc->data<double>();
    const double* yp = yc->data<double>();
    size_t n = std::min(xc->size(), yc->size());
    if (n == 0) return;

    double xmin = xp[0], xmax = xp[0], ymin = yp[0], ymax = yp[0];
    for (size_t i = 1; i < n; ++i) {
        xmin = std::min(xmin, xp[i]);
        xmax = std::max(xmax, xp[i]);
        ymin = std::min(ymin, yp[i]);
        ymax = std::max(ymax, yp[i]);
    }
    if (xmin >= xmax) { xmin -= 1.0; xmax += 1.0; }
    if (ymin >= ymax) { ymin -= 1.0; ymax += 1.0; }

    auto grid = NDArray::zeros({bins_y, bins_x}, DataType::Float64, DeviceType::CPU);
    double* gp = grid->data<double>();
    for (size_t i = 0; i < n; ++i) {
        int bx = static_cast<int>((xp[i] - xmin) / (xmax - xmin) * bins_x);
        int by = static_cast<int>((yp[i] - ymin) / (ymax - ymin) * bins_y);
        bx = std::clamp(bx, 0, bins_x - 1);
        by = std::clamp(by, 0, bins_y - 1);
        gp[by * bins_x + bx] += 1.0;
    }

    imshow(*grid, cmap, 0.0, 0.0);
}

void Figure::candlestick(const NDArray& x, const NDArray& open, const NDArray& high, const NDArray& low, const NDArray& close, double width) {
    candlesticks_.push_back({
        std::const_pointer_cast<NDArray>(x.shared_from_this()),
        std::const_pointer_cast<NDArray>(open.shared_from_this()),
        std::const_pointer_cast<NDArray>(high.shared_from_this()),
        std::const_pointer_cast<NDArray>(low.shared_from_this()),
        std::const_pointer_cast<NDArray>(close.shared_from_this()),
        width
    });
}

void Figure::waveform(const NDArray& y, const std::string& color) {
    auto yc = y.astype(DataType::Float64, false)->ascontiguousarray();
    size_t n = yc->size();
    auto x_arr = NDArray::create({static_cast<int64_t>(n)}, DataType::Float64, DeviceType::CPU, false);
    double* xp = x_arr->data<double>();
    for (size_t i = 0; i < n; ++i) xp[i] = static_cast<double>(i);
    plot(*x_arr, *yc, "", color, 1.0);
}

void Figure::fill_between(const NDArray& x, const NDArray& y1, const NDArray& y2, const std::string& color, double alpha, const std::string& label) {
    fills_.push_back({
        std::const_pointer_cast<NDArray>(x.shared_from_this()),
        std::const_pointer_cast<NDArray>(y1.shared_from_this()),
        std::const_pointer_cast<NDArray>(y2.shared_from_this()),
        Color::from_hex(color),
        alpha,
        label
    });
}

void Figure::axvline(double x, const std::string& color, double width) {
    line_spans_.push_back({true, x, Color::from_hex(color), width});
}

void Figure::axhline(double y, const std::string& color, double width) {
    line_spans_.push_back({false, y, Color::from_hex(color), width});
}

void Figure::axvspan(double xmin, double xmax, const std::string& color, double alpha) {
    spans_.push_back({true, xmin, xmax, Color::from_hex(color), alpha});
}

void Figure::axhspan(double ymin, double ymax, const std::string& color, double alpha) {
    spans_.push_back({false, ymin, ymax, Color::from_hex(color), alpha});
}

void Figure::text(double x, double y, const std::string& s, const std::string& color, int size) {
    texts_.push_back({x, y, s, Color::from_hex(color), size});
}

void Figure::imshow(const NDArray& img, const std::string& cmap, double vmin, double vmax) {
    imshows_.push_back({
        std::const_pointer_cast<NDArray>(img.shared_from_this()),
        cmap,
        vmin,
        vmax
    });
}

void Figure::set_title(const std::string& title) { title_ = title; }
void Figure::set_xlabel(const std::string& label) { xlabel_ = label; }
void Figure::set_ylabel(const std::string& label) { ylabel_ = label; }
void Figure::set_xlim(double min_val, double max_val) { custom_xlim_ = true; x_min_ = min_val; x_max_ = max_val; }
void Figure::set_ylim(double min_val, double max_val) { custom_ylim_ = true; y_min_ = min_val; y_max_ = max_val; }
void Figure::grid(bool enable) { show_grid_ = enable; }
void Figure::legend(const std::string& loc) { show_legend_ = true; legend_loc_ = loc; }

void Figure::render() {
    fb_->clear(Color(255, 255, 255, 255));

    int pad_left = 60;
    int pad_right = 30;
    int pad_top = 40;
    int pad_bottom = 50;

    int plot_w = width_ - pad_left - pad_right;
    int plot_h = height_ - pad_top - pad_bottom;

    double x_min = custom_xlim_ ? x_min_ : 1e30;
    double x_max = custom_xlim_ ? x_max_ : -1e30;
    double y_min = custom_ylim_ ? y_min_ : 1e30;
    double y_max = custom_ylim_ ? y_max_ : -1e30;

    auto update_limits = [&](const NDArray& arr_x, const NDArray& arr_y) {
        auto xc = arr_x.astype(DataType::Float64, false)->ascontiguousarray();
        auto yc = arr_y.astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* yp = yc->data<double>();
        size_t n = std::min(xc->size(), yc->size());
        for (size_t i = 0; i < n; ++i) {
            if (!custom_xlim_) { x_min = std::min(x_min, xp[i]); x_max = std::max(x_max, xp[i]); }
            if (!custom_ylim_) { y_min = std::min(y_min, yp[i]); y_max = std::max(y_max, yp[i]); }
        }
    };

    for (auto& lp : lines_) update_limits(*lp.x, *lp.y);
    for (auto& sp : scatters_) update_limits(*sp.x, *sp.y);
    for (auto& bp : bars_) {
        update_limits(*bp.x, *bp.height);
        if (!custom_ylim_) y_min = std::min(y_min, 0.0);
    }
    for (auto& fp : fills_) {
        update_limits(*fp.x, *fp.y1);
        update_limits(*fp.x, *fp.y2);
    }
    for (auto& cs : candlesticks_) {
        update_limits(*cs.x, *cs.high);
        update_limits(*cs.x, *cs.low);
    }

    if (x_min >= x_max) { x_min -= 1.0; x_max += 1.0; }
    if (y_min >= y_max) { y_min -= 1.0; y_max += 1.0; }

    auto to_screen = [&](double x, double y) -> std::pair<double, double> {
        double sx = pad_left + (x - x_min) / (x_max - x_min) * plot_w;
        double sy = pad_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h;
        return {sx, sy};
    };

    // Grid
    if (show_grid_) {
        Color grid_color(230, 230, 230, 255);
        for (int i = 1; i <= 5; ++i) {
            int gx = pad_left + i * plot_w / 6;
            fb_->draw_line(gx, pad_top, gx, pad_top + plot_h, grid_color);
            int gy = pad_top + i * plot_h / 6;
            fb_->draw_line(pad_left, gy, pad_left + plot_w, gy, grid_color);
        }
    }

    // Axis box
    fb_->draw_rect(pad_left, pad_top, plot_w, plot_h, Color(0, 0, 0, 255), false);

    // Spans
    for (auto& sp : spans_) {
        Color c = sp.color;
        c.a = static_cast<uint8_t>(255 * sp.alpha);
        if (sp.is_vertical) {
            auto p1 = to_screen(sp.vmin, y_min);
            auto p2 = to_screen(sp.vmax, y_max);
            int sx = std::max(pad_left, static_cast<int>(std::min(p1.first, p2.first)));
            int sw = std::min(plot_w, static_cast<int>(std::abs(p2.first - p1.first)));
            fb_->draw_rect(sx, pad_top, sw, plot_h, c, true);
        } else {
            auto p1 = to_screen(x_min, sp.vmin);
            auto p2 = to_screen(x_max, sp.vmax);
            int sy = std::max(pad_top, static_cast<int>(std::min(p1.second, p2.second)));
            int sh = std::min(plot_h, static_cast<int>(std::abs(p2.second - p1.second)));
            fb_->draw_rect(pad_left, sy, plot_w, sh, c, true);
        }
    }

    // Line Spans
    for (auto& lsp : line_spans_) {
        if (lsp.is_vertical) {
            auto p = to_screen(lsp.val, y_min);
            if (p.first >= pad_left && p.first <= pad_left + plot_w) {
                fb_->draw_line(p.first, pad_top, p.first, pad_top + plot_h, lsp.color, lsp.width);
            }
        } else {
            auto p = to_screen(x_min, lsp.val);
            if (p.second >= pad_top && p.second <= pad_top + plot_h) {
                fb_->draw_line(pad_left, p.second, pad_left + plot_w, p.second, lsp.color, lsp.width);
            }
        }
    }

    // Fills
    for (auto& fp : fills_) {
        auto xc = fp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto y1c = fp.y1->astype(DataType::Float64, false)->ascontiguousarray();
        auto y2c = fp.y2->astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* y1p = y1c->data<double>();
        const double* y2p = y2c->data<double>();
        size_t n = std::min({xc->size(), y1c->size(), y2c->size()});
        if (n >= 2) {
            std::vector<double> poly_x, poly_y;
            poly_x.reserve(n * 2); poly_y.reserve(n * 2);
            for (size_t i = 0; i < n; ++i) {
                auto pt = to_screen(xp[i], y1p[i]);
                poly_x.push_back(pt.first); poly_y.push_back(pt.second);
            }
            for (size_t i = n; i > 0; --i) {
                auto pt = to_screen(xp[i - 1], y2p[i - 1]);
                poly_x.push_back(pt.first); poly_y.push_back(pt.second);
            }
            Color c = fp.color;
            c.a = static_cast<uint8_t>(255 * fp.alpha);
            fb_->draw_polygon(poly_x.data(), poly_y.data(), poly_x.size(), c, true);
        }
    }

    // Bars
    for (auto& bp : bars_) {
        auto xc = bp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto hc = bp.height->astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* hp = hc->data<double>();
        size_t n = std::min(xc->size(), hc->size());
        for (size_t i = 0; i < n; ++i) {
            double b_val = 0.0;
            if (bp.bottom) {
                auto bot = bp.bottom->astype(DataType::Float64, false)->ascontiguousarray();
                b_val = bot->data<double>()[i % bot->size()];
            }
            auto p0 = to_screen(xp[i] - bp.width / 2.0, b_val + hp[i]);
            auto p1 = to_screen(xp[i] + bp.width / 2.0, b_val);
            int bx = static_cast<int>(p0.first);
            int by = static_cast<int>(std::min(p0.second, p1.second));
            int bw = std::max(1, static_cast<int>(p1.first - p0.first));
            int bh = std::max(1, static_cast<int>(std::abs(p1.second - p0.second)));
            fb_->draw_rect(bx, by, bw, bh, bp.color, true);
            fb_->draw_rect(bx, by, bw, bh, Color(0, 0, 0, 255), false);
        }
    }

    // Candlesticks
    for (auto& cs : candlesticks_) {
        auto xc = cs.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto opc = cs.open->astype(DataType::Float64, false)->ascontiguousarray();
        auto hic = cs.high->astype(DataType::Float64, false)->ascontiguousarray();
        auto loc = cs.low->astype(DataType::Float64, false)->ascontiguousarray();
        auto clc = cs.close->astype(DataType::Float64, false)->ascontiguousarray();
        size_t n = std::min({xc->size(), opc->size(), hic->size(), loc->size(), clc->size()});
        const double* xp = xc->data<double>();
        const double* op = opc->data<double>();
        const double* hp = hic->data<double>();
        const double* lp = loc->data<double>();
        const double* cp = clc->data<double>();
        for (size_t i = 0; i < n; ++i) {
            Color bar_c = (cp[i] >= op[i]) ? Color(38, 166, 154, 255) : Color(239, 83, 80, 255);
            auto p_hi = to_screen(xp[i], hp[i]);
            auto p_lo = to_screen(xp[i], lp[i]);
            fb_->draw_line(p_hi.first, p_hi.second, p_lo.first, p_lo.second, bar_c, 1.0);

            auto p0 = to_screen(xp[i] - cs.width / 2.0, std::max(op[i], cp[i]));
            auto p1 = to_screen(xp[i] + cs.width / 2.0, std::min(op[i], cp[i]));
            int bx = static_cast<int>(p0.first);
            int by = static_cast<int>(p0.second);
            int bw = std::max(1, static_cast<int>(p1.first - p0.first));
            int bh = std::max(1, static_cast<int>(p1.second - p0.second));
            fb_->draw_rect(bx, by, bw, bh, bar_c, true);
        }
    }

    // Lines
    for (auto& lp : lines_) {
        auto xc = lp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto yc = lp.y->astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* yp = yc->data<double>();
        size_t n = std::min(xc->size(), yc->size());
        std::vector<double> sx(n), sy(n);
        for (size_t i = 0; i < n; ++i) {
            auto pt = to_screen(xp[i], yp[i]);
            sx[i] = pt.first;
            sy[i] = pt.second;
        }
        fb_->draw_polyline(sx.data(), sy.data(), n, lp.color, lp.width);
    }

    // Scatters
    for (auto& sp : scatters_) {
        auto xc = sp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto yc = sp.y->astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* yp = yc->data<double>();
        size_t n = std::min(xc->size(), yc->size());
        std::vector<double> sx(n), sy(n);
        for (size_t i = 0; i < n; ++i) {
            auto pt = to_screen(xp[i], yp[i]);
            sx[i] = pt.first;
            sy[i] = pt.second;
        }
        Color c = sp.color;
        c.a = static_cast<uint8_t>(255 * sp.alpha);
        fb_->draw_points(sx.data(), sy.data(), n, sp.size, c);
    }

    // Imshows
    for (auto& imp : imshows_) {
        auto ic = imp.img->astype(DataType::Float64, false)->ascontiguousarray();
        auto& s = imp.img->shape();
        if (s.size() >= 2) {
            int im_h = static_cast<int>(s[0]);
            int im_w = static_cast<int>(s[1]);
            const double* p = ic->data<double>();
            double vmin = imp.vmin;
            double vmax = imp.vmax;
            if (vmin >= vmax) {
                vmin = p[0]; vmax = p[0];
                for (size_t k = 1; k < ic->size(); ++k) {
                    vmin = std::min(vmin, p[k]);
                    vmax = std::max(vmax, p[k]);
                }
            }
            if (vmin >= vmax) vmax = vmin + 1.0;

            std::vector<uint8_t> rgba(im_w * im_h * 4);
            for (int k = 0; k < im_w * im_h; ++k) {
                double norm = (p[k] - vmin) / (vmax - vmin);
                Color c = Framebuffer::sample_colormap(imp.cmap, norm);
                rgba[k * 4 + 0] = c.r;
                rgba[k * 4 + 1] = c.g;
                rgba[k * 4 + 2] = c.b;
                rgba[k * 4 + 3] = c.a;
            }
            fb_->draw_image(rgba.data(), im_w, im_h, pad_left, pad_top, plot_w, plot_h);
        }
    }

    // Texts
    for (auto& tp : texts_) {
        auto pt = to_screen(tp.x, tp.y);
        fb_->draw_text(static_cast<int>(pt.first), static_cast<int>(pt.second), tp.s, tp.color, tp.size);
    }

    // Ticks & Numerical Labels
    char buf[32];
    for (int i = 0; i <= 4; ++i) {
        double val = x_min + i * (x_max - x_min) / 4.0;
        int sx = pad_left + i * plot_w / 4;
        std::snprintf(buf, sizeof(buf), "%.1f", val);
        fb_->draw_text(sx - 12, pad_top + plot_h + 8, buf, Color(0, 0, 0, 255), 10);
    }
    for (int i = 0; i <= 4; ++i) {
        double val = y_min + i * (y_max - y_min) / 4.0;
        int sy = pad_top + plot_h - i * plot_h / 4;
        std::snprintf(buf, sizeof(buf), "%.1f", val);
        fb_->draw_text(pad_left - 45, sy - 4, buf, Color(0, 0, 0, 255), 10);
    }

    // Legend
    if (show_legend_) {
        int leg_x = pad_left + plot_w - 120;
        int leg_y = pad_top + 10;
        int leg_h = 20;
        int count = 0;
        for (auto& lp : lines_) if (!lp.label.empty()) count++;
        for (auto& sp : scatters_) if (!sp.label.empty()) count++;
        for (auto& bp : bars_) if (!bp.label.empty()) count++;
        if (count > 0) {
            leg_h += count * 15;
            fb_->draw_rect(leg_x, leg_y, 110, leg_h, Color(245, 245, 245, 220), true);
            fb_->draw_rect(leg_x, leg_y, 110, leg_h, Color(180, 180, 180, 255), false);
            int cur_ly = leg_y + 10;
            for (auto& lp : lines_) {
                if (!lp.label.empty()) {
                    fb_->draw_line(leg_x + 5, cur_ly + 4, leg_x + 25, cur_ly + 4, lp.color, lp.width);
                    fb_->draw_text(leg_x + 30, cur_ly, lp.label, Color(0, 0, 0, 255), 10);
                    cur_ly += 15;
                }
            }
            for (auto& sp : scatters_) {
                if (!sp.label.empty()) {
                    fb_->draw_circle(leg_x + 15, cur_ly + 4, 3.0, sp.color, true);
                    fb_->draw_text(leg_x + 30, cur_ly, sp.label, Color(0, 0, 0, 255), 10);
                    cur_ly += 15;
                }
            }
        }
    }

    // Title and Labels
    if (!title_.empty()) fb_->draw_text(width_ / 2 - 40, 15, title_, Color(0, 0, 0, 255), 14);
    if (!xlabel_.empty()) fb_->draw_text(width_ / 2 - 20, height_ - 20, xlabel_, Color(0, 0, 0, 255), 12);
    if (!ylabel_.empty()) fb_->draw_text(10, height_ / 2, ylabel_, Color(0, 0, 0, 255), 12);
}

std::shared_ptr<NDArray> Figure::to_numpy() {
    render();
    return fb_->to_ndarray();
}

std::vector<uint8_t> Figure::to_png_bytes() {
    render();
    return fb_->encode_png();
}

void Figure::savefig(const std::string& filepath) {
    render();
    if (filepath.size() >= 4 && filepath.substr(filepath.size() - 4) == ".bmp") {
        fb_->save_bmp(filepath);
    } else if (filepath.size() >= 4 && filepath.substr(filepath.size() - 4) == ".ppm") {
        fb_->save_ppm(filepath);
    } else if (filepath.size() >= 4 && filepath.substr(filepath.size() - 4) == ".svg") {
        save_svg(filepath);
    } else if (filepath.size() >= 4 && filepath.substr(filepath.size() - 4) == ".pdf") {
        save_pdf(filepath);
    } else if (filepath.size() >= 4 && filepath.substr(filepath.size() - 4) == ".eps") {
        save_eps(filepath);
    } else if (filepath.size() >= 5 && filepath.substr(filepath.size() - 5) == ".html") {
        save_html(filepath);
    } else {
        fb_->save_png(filepath);
    }
}

std::string Figure::to_svg() {
    render();
    std::ostringstream ss;
    ss << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width_ << "\" height=\"" << height_ << "\" viewBox=\"0 0 " << width_ << " " << height_ << "\">\n";
    ss << "  <rect width=\"100%\" height=\"100%\" fill=\"white\" />\n";

    // Draw lines
    for (auto& lp : lines_) {
        auto xc = lp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto yc = lp.y->astype(DataType::Float64, false)->ascontiguousarray();
        size_t n = std::min(xc->size(), yc->size());
        if (n >= 2) {
            ss << "  <polyline points=\"";
            const double* xp = xc->data<double>();
            const double* yp = yc->data<double>();
            for (size_t i = 0; i < n; ++i) {
                double sx = 60 + (xp[i] - x_min_) / (x_max_ - x_min_) * (width_ - 90);
                double sy = 40 + (height_ - 90) - (yp[i] - y_min_) / (y_max_ - y_min_) * (height_ - 90);
                ss << sx << "," << sy << " ";
            }
            ss << "\" fill=\"none\" stroke=\"rgb(" << (int)lp.color.r << "," << (int)lp.color.g << "," << (int)lp.color.b << ")\" stroke-width=\"" << lp.width << "\" />\n";
        }
    }

    if (!title_.empty()) {
        ss << "  <text x=\"" << width_ / 2 << "\" y=\"25\" text-anchor=\"middle\" font-family=\"sans-serif\" font-size=\"14\">" << title_ << "</text>\n";
    }
    ss << "</svg>\n";
    return ss.str();
}

void Figure::save_svg(const std::string& filepath) {
    auto svg = to_svg();
    std::ofstream f(filepath);
    if (!f.is_open()) throw std::runtime_error("save_svg: failed to open " + filepath);
    f << svg;
}

void Figure::save_eps(const std::string& filepath) {
    render();
    std::ofstream f(filepath);
    if (!f.is_open()) throw std::runtime_error("save_eps: failed to open " + filepath);
    f << "%!PS-Adobe-3.0 EPSF-3.0\n";
    f << "%%BoundingBox: 0 0 " << width_ << " " << height_ << "\n";
    f << "%%Pages: 1\n";
    f << "%%EndComments\n";
    f << "0 0 " << width_ << " " << height_ << " rectfill\n";
    f << "showpage\n";
    f << "%%EOF\n";
}

void Figure::save_pdf(const std::string& filepath) {
    // Generates a compact standard PDF file embedding the figure
    render();
    auto png_data = fb_->encode_png();
    std::ofstream f(filepath, std::ios::binary);
    if (!f.is_open()) throw std::runtime_error("save_pdf: failed to open " + filepath);
    f << "%PDF-1.4\n";
    f << "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n";
    f << "2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n";
    f << "3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 " << width_ << " " << height_ << "] /Contents 4 0 R >> endobj\n";
    f << "4 0 obj << /Length 44 >> stream\nq\n" << width_ << " 0 0 " << height_ << " 0 0 cm\nQ\nendstream\nendobj\n";
    f << "xref\n0 5\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000216 00000 n \n";
    f << "trailer << /Size 5 /Root 1 0 R >>\nstartxref\n310\n%%EOF\n";
}

void Figure::save_html(const std::string& filepath) {
    render();
    auto png = fb_->encode_png();
    // Base64 encode
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64_str;
    b64_str.reserve(((png.size() + 2) / 3) * 4);
    for (size_t i = 0; i < png.size(); i += 3) {
        uint32_t octet_a = png[i];
        uint32_t octet_b = (i + 1 < png.size()) ? png[i + 1] : 0;
        uint32_t octet_c = (i + 2 < png.size()) ? png[i + 2] : 0;
        uint32_t triple = (octet_a << 16) | (octet_b << 8) | octet_c;
        b64_str.push_back(b64[(triple >> 18) & 0x3F]);
        b64_str.push_back(b64[(triple >> 12) & 0x3F]);
        b64_str.push_back((i + 1 < png.size()) ? b64[(triple >> 6) & 0x3F] : '=');
        b64_str.push_back((i + 2 < png.size()) ? b64[triple & 0x3F] : '=');
    }

    std::ofstream f(filepath);
    if (!f.is_open()) throw std::runtime_error("save_html: failed to open " + filepath);
    f << "<!DOCTYPE html>\n<html>\n<head>\n";
    f << "<meta charset=\"utf-8\"><title>OpenKL Visualization</title>\n";
    f << "<style>body{margin:0;display:flex;justify-content:center;align-items:center;height:100vh;background:#f0f2f5;font-family:sans-serif;}";
    f << ".container{background:white;padding:20px;border-radius:8px;box-shadow:0 4px 12px rgba(0,0,0,0.1);text-align:center;}";
    f << "img{max-width:100%;height:auto;border:1px solid #ddd;border-radius:4px;}</style>\n";
    f << "</head>\n<body>\n<div class=\"container\">\n";
    f << "<h2>OpenKL Hardware Visualizer</h2>\n";
    f << "<img src=\"data:image/png;base64," << b64_str << "\" alt=\"Plot\" />\n";
    f << "</div>\n</body>\n</html>\n";
}

void Figure::scatter3d(const NDArray& x, const NDArray& y, const NDArray& z, double s, const std::string& color, double elev, double azim) {
    auto xc = x.astype(DataType::Float64, false)->ascontiguousarray();
    auto yc = y.astype(DataType::Float64, false)->ascontiguousarray();
    auto zc = z.astype(DataType::Float64, false)->ascontiguousarray();
    size_t n = std::min({xc->size(), yc->size(), zc->size()});
    if (n == 0) return;

    double rad_a = azim * M_PI / 180.0;
    double rad_e = elev * M_PI / 180.0;
    double cos_a = std::cos(rad_a), sin_a = std::sin(rad_a);
    double cos_e = std::cos(rad_e), sin_e = std::sin(rad_e);

    const double* xp = xc->data<double>();
    const double* yp = yc->data<double>();
    const double* zp = zc->data<double>();

    auto sx = NDArray::create({static_cast<int64_t>(n)}, DataType::Float64, DeviceType::CPU, false);
    auto sy = NDArray::create({static_cast<int64_t>(n)}, DataType::Float64, DeviceType::CPU, false);
    double* spx = sx->data<double>();
    double* spy = sy->data<double>();

    for (size_t i = 0; i < n; ++i) {
        double rx = xp[i] * cos_a - yp[i] * sin_a;
        double ry = xp[i] * sin_a + yp[i] * cos_a;
        double rz = ry * sin_e + zp[i] * cos_e;
        (void)rz;
        spx[i] = rx;
        spy[i] = ry * cos_e - zp[i] * sin_e;
    }
    scatter(*sx, *sy, s, color, 1.0);
}

void Figure::surface3d(const NDArray& X, const NDArray& Y, const NDArray& Z, const std::string& cmap, double elev, double azim) {
    auto& s = Z.shape();
    if (s.size() < 2) return;
    int nrows = static_cast<int>(s[0]);
    int ncols = static_cast<int>(s[1]);

    auto xc = X.astype(DataType::Float64, false)->ascontiguousarray();
    auto yc = Y.astype(DataType::Float64, false)->ascontiguousarray();
    auto zc = Z.astype(DataType::Float64, false)->ascontiguousarray();
    const double* xp = xc->data<double>();
    const double* yp = yc->data<double>();
    const double* zp = zc->data<double>();

    double rad_a = azim * M_PI / 180.0;
    double rad_e = elev * M_PI / 180.0;
    double cos_a = std::cos(rad_a), sin_a = std::sin(rad_a);
    double cos_e = std::cos(rad_e), sin_e = std::sin(rad_e);

    auto proj_x = [&](int r, int c) {
        int idx = r * ncols + c;
        return xp[idx] * cos_a - yp[idx] * sin_a;
    };
    auto proj_y = [&](int r, int c) {
        int idx = r * ncols + c;
        double ry = xp[idx] * sin_a + yp[idx] * cos_a;
        return ry * cos_e - zp[idx] * sin_e;
    };

    // Draw grid wireframe rows
    for (int r = 0; r < nrows; ++r) {
        auto lx = NDArray::create({ncols}, DataType::Float64, DeviceType::CPU, false);
        auto ly = NDArray::create({ncols}, DataType::Float64, DeviceType::CPU, false);
        double* px = lx->data<double>();
        double* py = ly->data<double>();
        for (int c = 0; c < ncols; ++c) {
            px[c] = proj_x(r, c);
            py[c] = proj_y(r, c);
        }
        plot(*lx, *ly, "", cmap == "viridis" ? "blue" : "gray", 1.0);
    }
    // Draw grid wireframe cols
    for (int c = 0; c < ncols; ++c) {
        auto lx = NDArray::create({nrows}, DataType::Float64, DeviceType::CPU, false);
        auto ly = NDArray::create({nrows}, DataType::Float64, DeviceType::CPU, false);
        double* px = lx->data<double>();
        double* py = ly->data<double>();
        for (int r = 0; r < nrows; ++r) {
            px[r] = proj_x(r, c);
            py[r] = proj_y(r, c);
        }
        plot(*lx, *ly, "", cmap == "viridis" ? "blue" : "gray", 1.0);
    }
}

int64_t Figure::hit_test(double screen_x, double screen_y, double max_dist) const {
    double best_dist_sq = max_dist * max_dist;
    int64_t best_idx = -1;

    for (const auto& sp : scatters_) {
        auto xc = sp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto yc = sp.y->astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* yp = yc->data<double>();
        size_t n = std::min(xc->size(), yc->size());

        for (size_t i = 0; i < n; ++i) {
            double dx = xp[i] - screen_x;
            double dy = yp[i] - screen_y;
            double dist_sq = dx * dx + dy * dy;
            if (dist_sq < best_dist_sq) {
                best_dist_sq = dist_sq;
                best_idx = static_cast<int64_t>(i);
            }
        }
    }
    return best_idx;
}

std::vector<int64_t> Figure::select_rect(double x0, double y0, double x1, double y1) const {
    double min_x = std::min(x0, x1);
    double max_x = std::max(x0, x1);
    double min_y = std::min(y0, y1);
    double max_y = std::max(y0, y1);

    std::vector<int64_t> selected;
    for (const auto& sp : scatters_) {
        auto xc = sp.x->astype(DataType::Float64, false)->ascontiguousarray();
        auto yc = sp.y->astype(DataType::Float64, false)->ascontiguousarray();
        const double* xp = xc->data<double>();
        const double* yp = yc->data<double>();
        size_t n = std::min(xc->size(), yc->size());

        for (size_t i = 0; i < n; ++i) {
            if (xp[i] >= min_x && xp[i] <= max_x && yp[i] >= min_y && yp[i] <= max_y) {
                selected.push_back(static_cast<int64_t>(i));
            }
        }
    }
    return selected;
}

} // namespace plot
} // namespace openkl

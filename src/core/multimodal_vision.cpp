#include "openkl/multimodal/vision.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cstring>

namespace openkl {
namespace multimodal {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

std::shared_ptr<NDArray> affine_grid(const NDArray& theta,
                                     const std::vector<int64_t>& size,
                                     bool align_corners) {
    if (size.size() != 4) {
        throw std::invalid_argument("size must be [N, C, H, W]");
    }
    int64_t N = size[0];
    int64_t H = size[2];
    int64_t W = size[3];

    const auto& th_shape = theta.shape();
    if (th_shape.size() != 3 || th_shape[1] != 2 || th_shape[2] != 3) {
        throw std::invalid_argument("theta must be [N, 2, 3]");
    }

    auto out = NDArray::create({N, H, W, 2}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* th_ptr = static_cast<const float*>(theta.raw_data());

    for (int64_t n = 0; n < N; ++n) {
        const float* m = th_ptr + n * 6;
        float m00 = m[0], m01 = m[1], m02 = m[2];
        float m10 = m[3], m11 = m[4], m12 = m[5];

        for (int64_t h = 0; h < H; ++h) {
            float y = align_corners
                ? (H > 1 ? -1.0f + 2.0f * h / (H - 1) : 0.0f)
                : (-static_cast<float>(H) + 1.0f + 2.0f * h) / static_cast<float>(H);

            for (int64_t w = 0; w < W; ++w) {
                float x = align_corners
                    ? (W > 1 ? -1.0f + 2.0f * w / (W - 1) : 0.0f)
                    : (-static_cast<float>(W) + 1.0f + 2.0f * w) / static_cast<float>(W);

                float src_x = m00 * x + m01 * y + m02;
                float src_y = m10 * x + m11 * y + m12;

                int64_t idx = ((n * H + h) * W + w) * 2;
                out_ptr[idx + 0] = src_x;
                out_ptr[idx + 1] = src_y;
            }
        }
    }

    return out;
}

static inline float get_pixel_value(const float* img,
                                    int64_t c,
                                    int64_t h,
                                    int64_t w,
                                    [[maybe_unused]] int64_t C,
                                    int64_t H,
                                    int64_t W,
                                    GridPadMode pad_mode) {
    if (h < 0 || h >= H || w < 0 || w >= W) {
        if (pad_mode == GridPadMode::Zeros) {
            return 0.0f;
        } else if (pad_mode == GridPadMode::Border) {
            h = std::clamp(h, int64_t(0), H - 1);
            w = std::clamp(w, int64_t(0), W - 1);
        } else if (pad_mode == GridPadMode::Reflection) {
            if (H > 1) {
                h = std::abs(h);
                int64_t m = h / (H - 1);
                h = h % (H - 1);
                if (m % 2 != 0) h = (H - 1) - h;
            } else {
                h = 0;
            }
            if (W > 1) {
                w = std::abs(w);
                int64_t m = w / (W - 1);
                w = w % (W - 1);
                if (m % 2 != 0) w = (W - 1) - w;
            } else {
                w = 0;
            }
        }
    }
    return img[(c * H + h) * W + w];
}

// Bicubic interpolation weight kernel
static inline float cubic_weight(float x) {
    constexpr float a = -0.75f;
    x = std::abs(x);
    if (x <= 1.0f) {
        return (a + 2.0f) * x * x * x - (a + 3.0f) * x * x + 1.0f;
    } else if (x < 2.0f) {
        return a * x * x * x - 5.0f * a * x * x + 8.0f * a * x - 4.0f * a;
    }
    return 0.0f;
}

std::shared_ptr<NDArray> grid_sample(const NDArray& input,
                                     const NDArray& grid,
                                     InterpolationMode mode,
                                     GridPadMode pad_mode,
                                     bool align_corners) {
    const auto& in_shape = input.shape();
    const auto& g_shape = grid.shape();

    if (in_shape.size() != 4 || g_shape.size() != 4) {
        throw std::invalid_argument("input must be [N, C, H, W] and grid must be [N, H_out, W_out, 2]");
    }

    int64_t N = in_shape[0];
    int64_t C = in_shape[1];
    int64_t H_in = in_shape[2];
    int64_t W_in = in_shape[3];

    int64_t H_out = g_shape[1];
    int64_t W_out = g_shape[2];

    auto out = NDArray::create({N, C, H_out, W_out}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());
    const float* g_ptr = static_cast<const float*>(grid.raw_data());

    for (int64_t n = 0; n < N; ++n) {
        const float* in_n = in_ptr + n * (C * H_in * W_in);
        const float* g_n = g_ptr + n * (H_out * W_out * 2);
        float* out_n = out_ptr + n * (C * H_out * W_out);

        for (int64_t h = 0; h < H_out; ++h) {
            for (int64_t w = 0; w < W_out; ++w) {
                int64_t g_idx = (h * W_out + w) * 2;
                float x = g_n[g_idx + 0];
                float y = g_n[g_idx + 1];

                float u = align_corners
                    ? (x + 1.0f) * 0.5f * (W_in - 1)
                    : ((x + 1.0f) * W_in - 1.0f) * 0.5f;
                float v = align_corners
                    ? (y + 1.0f) * 0.5f * (H_in - 1)
                    : ((y + 1.0f) * H_in - 1.0f) * 0.5f;

                if (mode == InterpolationMode::Nearest) {
                    int64_t u_int = static_cast<int64_t>(std::round(u));
                    int64_t v_int = static_cast<int64_t>(std::round(v));
                    for (int64_t c = 0; c < C; ++c) {
                        float val = get_pixel_value(in_n, c, v_int, u_int, C, H_in, W_in, pad_mode);
                        out_n[(c * H_out + h) * W_out + w] = val;
                    }
                } else if (mode == InterpolationMode::Bilinear) {
                    int64_t x0 = static_cast<int64_t>(std::floor(u));
                    int64_t y0 = static_cast<int64_t>(std::floor(v));
                    int64_t x1 = x0 + 1;
                    int64_t y1 = y0 + 1;

                    float alpha = u - x0;
                    float beta = v - y0;

                    float w00 = (1.0f - alpha) * (1.0f - beta);
                    float w01 = alpha * (1.0f - beta);
                    float w10 = (1.0f - alpha) * beta;
                    float w11 = alpha * beta;

                    for (int64_t c = 0; c < C; ++c) {
                        float p00 = get_pixel_value(in_n, c, y0, x0, C, H_in, W_in, pad_mode);
                        float p01 = get_pixel_value(in_n, c, y0, x1, C, H_in, W_in, pad_mode);
                        float p10 = get_pixel_value(in_n, c, y1, x0, C, H_in, W_in, pad_mode);
                        float p11 = get_pixel_value(in_n, c, y1, x1, C, H_in, W_in, pad_mode);

                        out_n[(c * H_out + h) * W_out + w] = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11;
                    }
                } else if (mode == InterpolationMode::Bicubic) {
                    int64_t x0 = static_cast<int64_t>(std::floor(u));
                    int64_t y0 = static_cast<int64_t>(std::floor(v));

                    for (int64_t c = 0; c < C; ++c) {
                        float sum = 0.0f;
                        float w_sum = 0.0f;
                        for (int64_t j = -1; j <= 2; ++j) {
                            float wy = cubic_weight((y0 + j) - v);
                            for (int64_t i = -1; i <= 2; ++i) {
                                float wx = cubic_weight((x0 + i) - u);
                                float w_tot = wx * wy;
                                sum += w_tot * get_pixel_value(in_n, c, y0 + j, x0 + i, C, H_in, W_in, pad_mode);
                                w_sum += w_tot;
                            }
                        }
                        out_n[(c * H_out + h) * W_out + w] = (w_sum > 1e-4f) ? (sum / w_sum) : sum;
                    }
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> resize(const NDArray& input,
                                int64_t out_h,
                                int64_t out_w,
                                InterpolationMode mode) {
    int64_t N = input.shape()[0];
    int64_t C = input.shape()[1];
    std::vector<float> theta_data(N * 6, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        theta_data[n * 6 + 0] = 1.0f; // m00
        theta_data[n * 6 + 4] = 1.0f; // m11
    }
    auto theta = NDArray::from_raw_data(theta_data.data(), {N, 2, 3}, DataType::Float32);
    auto grid = affine_grid(*theta, {N, C, out_h, out_w}, false);
    return grid_sample(input, *grid, mode, GridPadMode::Border, false);
}

std::shared_ptr<NDArray> rotate(const NDArray& input,
                                double angle_degrees,
                                InterpolationMode mode) {
    int64_t N = input.shape()[0];
    int64_t C = input.shape()[1];
    int64_t H = input.shape()[2];
    int64_t W = input.shape()[3];

    double rad = angle_degrees * M_PI / 180.0;
    float cos_a = static_cast<float>(std::cos(rad));
    float sin_a = static_cast<float>(std::sin(rad));

    std::vector<float> theta_data(N * 6, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        theta_data[n * 6 + 0] = cos_a;
        theta_data[n * 6 + 1] = -sin_a;
        theta_data[n * 6 + 3] = sin_a;
        theta_data[n * 6 + 4] = cos_a;
    }
    auto theta = NDArray::from_raw_data(theta_data.data(), {N, 2, 3}, DataType::Float32);
    auto grid = affine_grid(*theta, {N, C, H, W}, true);
    return grid_sample(input, *grid, mode, GridPadMode::Zeros, true);
}

std::shared_ptr<NDArray> translate(const NDArray& input,
                                   double dx,
                                   double dy,
                                   InterpolationMode mode) {
    int64_t N = input.shape()[0];
    int64_t C = input.shape()[1];
    int64_t H = input.shape()[2];
    int64_t W = input.shape()[3];

    float tx = -2.0f * static_cast<float>(dx) / static_cast<float>(W);
    float ty = -2.0f * static_cast<float>(dy) / static_cast<float>(H);

    std::vector<float> theta_data(N * 6, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        theta_data[n * 6 + 0] = 1.0f;
        theta_data[n * 6 + 2] = tx;
        theta_data[n * 6 + 4] = 1.0f;
        theta_data[n * 6 + 5] = ty;
    }
    auto theta = NDArray::from_raw_data(theta_data.data(), {N, 2, 3}, DataType::Float32);
    auto grid = affine_grid(*theta, {N, C, H, W}, false);
    return grid_sample(input, *grid, mode, GridPadMode::Zeros, false);
}

std::shared_ptr<NDArray> scale(const NDArray& input,
                               double sx,
                               double sy,
                               InterpolationMode mode) {
    int64_t N = input.shape()[0];
    int64_t C = input.shape()[1];
    int64_t H = input.shape()[2];
    int64_t W = input.shape()[3];

    float inv_sx = sx != 0.0 ? static_cast<float>(1.0 / sx) : 1.0f;
    float inv_sy = sy != 0.0 ? static_cast<float>(1.0 / sy) : 1.0f;

    std::vector<float> theta_data(N * 6, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        theta_data[n * 6 + 0] = inv_sx;
        theta_data[n * 6 + 4] = inv_sy;
    }
    auto theta = NDArray::from_raw_data(theta_data.data(), {N, 2, 3}, DataType::Float32);
    auto grid = affine_grid(*theta, {N, C, H, W}, true);
    return grid_sample(input, *grid, mode, GridPadMode::Border, true);
}

// Phase 259: Color Space & Augmentations
std::shared_ptr<NDArray> rgb_to_grayscale(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0];
    int64_t C = s[1];
    int64_t H = s[2];
    int64_t W = s[3];
    if (C < 3) throw std::invalid_argument("Input image must have at least 3 channels (RGB)");

    auto out = NDArray::create({N, 1, H, W}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    int64_t hw = H * W;
    for (int64_t n = 0; n < N; ++n) {
        const float* r = in_ptr + (n * C + 0) * hw;
        const float* g = in_ptr + (n * C + 1) * hw;
        const float* b = in_ptr + (n * C + 2) * hw;
        float* o = out_ptr + n * hw;

        for (int64_t i = 0; i < hw; ++i) {
            o[i] = 0.2989f * r[i] + 0.5870f * g[i] + 0.1140f * b[i];
        }
    }
    return out;
}

std::shared_ptr<NDArray> grayscale_to_rgb(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0];
    int64_t H = s[2];
    int64_t W = s[3];

    auto out = NDArray::create({N, 3, H, W}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    int64_t hw = H * W;
    for (int64_t n = 0; n < N; ++n) {
        const float* gray = in_ptr + n * hw;
        float* r = out_ptr + (n * 3 + 0) * hw;
        float* g = out_ptr + (n * 3 + 1) * hw;
        float* b = out_ptr + (n * 3 + 2) * hw;

        std::memcpy(r, gray, hw * sizeof(float));
        std::memcpy(g, gray, hw * sizeof(float));
        std::memcpy(b, gray, hw * sizeof(float));
    }
    return out;
}

std::shared_ptr<NDArray> rgb_to_bgr(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0];
    int64_t C = s[1];
    int64_t H = s[2];
    int64_t W = s[3];
    if (C < 3) throw std::invalid_argument("Input image must have 3 channels");

    auto out = NDArray::create(s, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    int64_t hw = H * W;
    for (int64_t n = 0; n < N; ++n) {
        const float* in_r = in_ptr + (n * C + 0) * hw;
        const float* in_g = in_ptr + (n * C + 1) * hw;
        const float* in_b = in_ptr + (n * C + 2) * hw;

        float* out_b = out_ptr + (n * C + 0) * hw;
        float* out_g = out_ptr + (n * C + 1) * hw;
        float* out_r = out_ptr + (n * C + 2) * hw;

        std::memcpy(out_b, in_b, hw * sizeof(float));
        std::memcpy(out_g, in_g, hw * sizeof(float));
        std::memcpy(out_r, in_r, hw * sizeof(float));
    }
    return out;
}

std::shared_ptr<NDArray> bgr_to_rgb(const NDArray& input) {
    return rgb_to_bgr(input); // Swapping 0 and 2 is symmetric
}

std::shared_ptr<NDArray> rgb_to_hsv(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0], C = s[1], H = s[2], W = s[3];
    if (C != 3) throw std::invalid_argument("Input must have 3 channels");

    auto out = NDArray::create(s, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    int64_t hw = H * W;
    for (int64_t n = 0; n < N; ++n) {
        const float* r = in_ptr + (n * 3 + 0) * hw;
        const float* g = in_ptr + (n * 3 + 1) * hw;
        const float* b = in_ptr + (n * 3 + 2) * hw;

        float* h_out = out_ptr + (n * 3 + 0) * hw;
        float* s_out = out_ptr + (n * 3 + 1) * hw;
        float* v_out = out_ptr + (n * 3 + 2) * hw;

        for (int64_t i = 0; i < hw; ++i) {
            float cmax = std::max({r[i], g[i], b[i]});
            float cmin = std::min({r[i], g[i], b[i]});
            float delta = cmax - cmin;

            // Value
            v_out[i] = cmax;

            // Saturation
            s_out[i] = (cmax > 1e-5f) ? (delta / cmax) : 0.0f;

            // Hue
            float hue = 0.0f;
            if (delta > 1e-5f) {
                if (cmax == r[i]) {
                    hue = 60.0f * std::fmod((g[i] - b[i]) / delta, 6.0f);
                } else if (cmax == g[i]) {
                    hue = 60.0f * (((b[i] - r[i]) / delta) + 2.0f);
                } else {
                    hue = 60.0f * (((r[i] - g[i]) / delta) + 4.0f);
                }
            }
            if (hue < 0.0f) hue += 360.0f;
            h_out[i] = hue / 360.0f; // Normalized to [0, 1]
        }
    }
    return out;
}

std::shared_ptr<NDArray> hsv_to_rgb(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0], C = s[1], H = s[2], W = s[3];
    if (C != 3) throw std::invalid_argument("Input must have 3 channels");

    auto out = NDArray::create(s, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    int64_t hw = H * W;
    for (int64_t n = 0; n < N; ++n) {
        const float* h_in = in_ptr + (n * 3 + 0) * hw;
        const float* s_in = in_ptr + (n * 3 + 1) * hw;
        const float* v_in = in_ptr + (n * 3 + 2) * hw;

        float* r = out_ptr + (n * 3 + 0) * hw;
        float* g = out_ptr + (n * 3 + 1) * hw;
        float* b = out_ptr + (n * 3 + 2) * hw;

        for (int64_t i = 0; i < hw; ++i) {
            float hue = h_in[i] * 360.0f;
            float sat = s_in[i];
            float val = v_in[i];

            float c = val * sat;
            float x = c * (1.0f - std::abs(std::fmod(hue / 60.0f, 2.0f) - 1.0f));
            float m = val - c;

            float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
            if (hue < 60.0f)       { r1 = c; g1 = x; b1 = 0.0f; }
            else if (hue < 120.0f) { r1 = x; g1 = c; b1 = 0.0f; }
            else if (hue < 180.0f) { r1 = 0.0f; g1 = c; b1 = x; }
            else if (hue < 240.0f) { r1 = 0.0f; g1 = x; b1 = c; }
            else if (hue < 300.0f) { r1 = x; g1 = 0.0f; b1 = c; }
            else                   { r1 = c; g1 = 0.0f; b1 = x; }

            r[i] = r1 + m;
            g[i] = g1 + m;
            b[i] = b1 + m;
        }
    }
    return out;
}

std::shared_ptr<NDArray> convert_color(const NDArray& input, ColorSpace src, ColorSpace dst) {
    if (src == dst) return input.ascontiguousarray();
    if (src == ColorSpace::RGB && dst == ColorSpace::Grayscale) return rgb_to_grayscale(input);
    if (src == ColorSpace::Grayscale && dst == ColorSpace::RGB) return grayscale_to_rgb(input);
    if (src == ColorSpace::RGB && dst == ColorSpace::BGR) return rgb_to_bgr(input);
    if (src == ColorSpace::BGR && dst == ColorSpace::RGB) return bgr_to_rgb(input);
    if (src == ColorSpace::RGB && dst == ColorSpace::HSV) return rgb_to_hsv(input);
    if (src == ColorSpace::HSV && dst == ColorSpace::RGB) return hsv_to_rgb(input);
    throw std::runtime_error("Unsupported color space conversion");
}

std::shared_ptr<NDArray> color_jitter(const NDArray& input,
                                      double brightness,
                                      double contrast,
                                      double saturation,
                                      double hue) {
    auto img = input.ascontiguousarray();

    // 1. Brightness
    if (std::abs(brightness) > 1e-5) {
        float b = static_cast<float>(brightness);
        float* data = static_cast<float*>(img->raw_data());
        int64_t sz = img->size();
        for (int64_t i = 0; i < sz; ++i) {
            data[i] = std::clamp(data[i] + b, 0.0f, 1.0f);
        }
    }

    // 2. Contrast
    if (std::abs(contrast) > 1e-5) {
        float c = 1.0f + static_cast<float>(contrast);
        float* data = static_cast<float*>(img->raw_data());
        int64_t sz = img->size();
        double sum = 0.0;
        for (int64_t i = 0; i < sz; ++i) sum += data[i];
        float mean = static_cast<float>(sum / sz);

        for (int64_t i = 0; i < sz; ++i) {
            data[i] = std::clamp((data[i] - mean) * c + mean, 0.0f, 1.0f);
        }
    }

    // 3. Saturation & Hue via HSV
    if (std::abs(saturation) > 1e-5 || std::abs(hue) > 1e-5) {
        auto hsv = rgb_to_hsv(*img);
        float* hsv_ptr = static_cast<float*>(hsv->raw_data());
        int64_t N = img->shape()[0], H = img->shape()[2], W = img->shape()[3];
        int64_t hw = H * W;

        for (int64_t n = 0; n < N; ++n) {
            float* h = hsv_ptr + (n * 3 + 0) * hw;
            float* s = hsv_ptr + (n * 3 + 1) * hw;

            for (int64_t i = 0; i < hw; ++i) {
                h[i] = std::fmod(h[i] + static_cast<float>(hue) + 1.0f, 1.0f);
                s[i] = std::clamp(s[i] * (1.0f + static_cast<float>(saturation)), 0.0f, 1.0f);
            }
        }
        img = hsv_to_rgb(*hsv);
    }

    return img;
}

std::shared_ptr<NDArray> normalize(const NDArray& input,
                                   const std::vector<double>& mean,
                                   const std::vector<double>& std_dev) {
    const auto& s = input.shape();
    int64_t N = s[0], C = s[1], H = s[2], W = s[3];
    if (static_cast<size_t>(C) != mean.size() || static_cast<size_t>(C) != std_dev.size()) {
        throw std::invalid_argument("mean and std must have size equal to num channels");
    }

    auto out = NDArray::create(s, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    int64_t hw = H * W;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            float m = static_cast<float>(mean[c]);
            float sd = static_cast<float>(std_dev[c] != 0.0 ? std_dev[c] : 1.0);
            const float* in_c = in_ptr + (n * C + c) * hw;
            float* out_c = out_ptr + (n * C + c) * hw;

            for (int64_t i = 0; i < hw; ++i) {
                out_c[i] = (in_c[i] - m) / sd;
            }
        }
    }
    return out;
}

std::shared_ptr<NDArray> horizontal_flip(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0], C = s[1], H = s[2], W = s[3];
    auto out = NDArray::create(s, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                const float* in_row = in_ptr + ((n * C + c) * H + h) * W;
                float* out_row = out_ptr + ((n * C + c) * H + h) * W;
                for (int64_t w = 0; w < W; ++w) {
                    out_row[w] = in_row[W - 1 - w];
                }
            }
        }
    }
    return out;
}

std::shared_ptr<NDArray> vertical_flip(const NDArray& input) {
    const auto& s = input.shape();
    int64_t N = s[0], C = s[1], H = s[2], W = s[3];
    auto out = NDArray::create(s, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                const float* in_row = in_ptr + ((n * C + c) * H + h) * W;
                float* out_row = out_ptr + ((n * C + c) * H + (H - 1 - h)) * W;
                std::memcpy(out_row, in_row, W * sizeof(float));
            }
        }
    }
    return out;
}

std::shared_ptr<NDArray> crop(const NDArray& input,
                              int64_t top,
                              int64_t left,
                              int64_t height,
                              int64_t width) {
    const auto& s = input.shape();
    int64_t N = s[0], C = s[1], H = s[2], W = s[3];
    if (top < 0 || left < 0 || top + height > H || left + width > W) {
        throw std::out_of_range("Crop window is outside input bounds");
    }

    auto out = NDArray::create({N, C, height, width}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in_ptr = static_cast<const float*>(input.raw_data());

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < height; ++h) {
                const float* in_row = in_ptr + ((n * C + c) * H + (top + h)) * W + left;
                float* out_row = out_ptr + ((n * C + c) * height + h) * width;
                std::memcpy(out_row, in_row, width * sizeof(float));
            }
        }
    }
    return out;
}

} // namespace multimodal
} // namespace openkl

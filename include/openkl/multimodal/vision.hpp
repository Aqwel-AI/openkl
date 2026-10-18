#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace multimodal {

enum class InterpolationMode {
    Bilinear = 0,
    Bicubic,
    Nearest
};

enum class GridPadMode {
    Zeros = 0,
    Border,
    Reflection
};

enum class ColorSpace {
    RGB = 0,
    BGR,
    Grayscale,
    HSV,
    YCbCr
};

// Phase 258: Spatial Transformations & Grid Sampling
// Generates 2D sampling grid [N, H_out, W_out, 2] from affine matrices [N, 2, 3]
std::shared_ptr<NDArray> affine_grid(const NDArray& theta,
                                     const std::vector<int64_t>& size,
                                     bool align_corners = false);

// Samples input tensor [N, C, H_in, W_in] using sampling grid [N, H_out, W_out, 2]
std::shared_ptr<NDArray> grid_sample(const NDArray& input,
                                     const NDArray& grid,
                                     InterpolationMode mode = InterpolationMode::Bilinear,
                                     GridPadMode pad_mode = GridPadMode::Zeros,
                                     bool align_corners = false);

// 2D Spatial resize to [N, C, out_h, out_w]
std::shared_ptr<NDArray> resize(const NDArray& input,
                                int64_t out_h,
                                int64_t out_w,
                                InterpolationMode mode = InterpolationMode::Bilinear);

// 2D Spatial rotation around image center (angle in degrees)
std::shared_ptr<NDArray> rotate(const NDArray& input,
                                double angle_degrees,
                                InterpolationMode mode = InterpolationMode::Bilinear);

// 2D Translation by (dx, dy) pixels
std::shared_ptr<NDArray> translate(const NDArray& input,
                                   double dx,
                                   double dy,
                                   InterpolationMode mode = InterpolationMode::Bilinear);

// 2D Scale by (sx, sy) factors
std::shared_ptr<NDArray> scale(const NDArray& input,
                               double sx,
                               double sy,
                               InterpolationMode mode = InterpolationMode::Bilinear);

// Phase 259: Color Space Conversions & Vision Augmentations
std::shared_ptr<NDArray> convert_color(const NDArray& input,
                                       ColorSpace src,
                                       ColorSpace dst);

std::shared_ptr<NDArray> rgb_to_grayscale(const NDArray& input);
std::shared_ptr<NDArray> grayscale_to_rgb(const NDArray& input);
std::shared_ptr<NDArray> rgb_to_bgr(const NDArray& input);
std::shared_ptr<NDArray> bgr_to_rgb(const NDArray& input);
std::shared_ptr<NDArray> rgb_to_hsv(const NDArray& input);
std::shared_ptr<NDArray> hsv_to_rgb(const NDArray& input);

// Color Jitter adjustments: brightness, contrast, saturation in [-1.0, 1.0], hue in [-0.5, 0.5]
std::shared_ptr<NDArray> color_jitter(const NDArray& input,
                                      double brightness = 0.0,
                                      double contrast = 0.0,
                                      double saturation = 0.0,
                                      double hue = 0.0);

// Channel-wise normalization: (input - mean) / std
std::shared_ptr<NDArray> normalize(const NDArray& input,
                                   const std::vector<double>& mean,
                                   const std::vector<double>& std);

// Geometric flips & crops
std::shared_ptr<NDArray> horizontal_flip(const NDArray& input);
std::shared_ptr<NDArray> vertical_flip(const NDArray& input);
std::shared_ptr<NDArray> crop(const NDArray& input,
                              int64_t top,
                              int64_t left,
                              int64_t height,
                              int64_t width);

} // namespace multimodal
} // namespace openkl

#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace diffusion {

// ============================================================================
// Phase 269: Tensor Patchification & De-Patchification (PatchEmbed / Unpatchify)
// ============================================================================

// 2D Image Patchification:
// Decomposes image tensors [B, C, H, W] into flattened patch tokens [B, N, D_patch],
// where N = (H / patch_h) * (W / patch_w) and D_patch = C * patch_h * patch_w.
//
// Arguments:
// - input: [B, C, H, W] if channels_first is true, or [B, H, W, C] if channels_first is false
// - patch_h: patch height (H must be divisible by patch_h)
// - patch_w: patch width (W must be divisible by patch_w)
// - channels_first: whether input format is NCHW (true) or NHWC (false)
//
// Returns:
// - patches: [B, N, C * patch_h * patch_w]
std::shared_ptr<NDArray> patchify_2d(const NDArray& input,
                                     int64_t patch_h,
                                     int64_t patch_w,
                                     bool channels_first = true);

// 2D Exact Inverse Unpatchify:
// Reconstructs spatial image tensor [B, C, H, W] from patch tokens [B, N, D_patch].
// Satisfies: unpatchify_2d(patchify_2d(X)) == X
//
// Arguments:
// - patches: [B, N, D_patch]
// - H: target image height
// - W: target image width
// - patch_h: patch height
// - patch_w: patch width
// - C: target number of channels
// - channels_first: whether output format should be NCHW (true) or NHWC (false)
std::shared_ptr<NDArray> unpatchify_2d(const NDArray& patches,
                                       int64_t H,
                                       int64_t W,
                                       int64_t patch_h,
                                       int64_t patch_w,
                                       int64_t C,
                                       bool channels_first = true);

// 3D Spatio-Temporal Video Tubelet Patchification:
// Decomposes video tensor [B, C, T, H, W] into tubelet tokens [B, N, D_tubelet],
// where N = (T / pt) * (H / ph) * (W / pw) and D_tubelet = C * pt * ph * pw.
std::shared_ptr<NDArray> patchify_3d(const NDArray& input,
                                     int64_t pt,
                                     int64_t ph,
                                     int64_t pw,
                                     bool channels_first = true);

// 3D Spatio-Temporal Exact Inverse Unpatchify:
// Reconstructs video tensor [B, C, T, H, W] from tubelet tokens.
std::shared_ptr<NDArray> unpatchify_3d(const NDArray& patches,
                                       int64_t T,
                                       int64_t H,
                                       int64_t W,
                                       int64_t pt,
                                       int64_t ph,
                                       int64_t pw,
                                       int64_t C,
                                       bool channels_first = true);

// Patch Embedding Layer Kernel:
// Projects patches through linear weight and adds optional positional embedding:
// 1. patches = patchify_2d(input, patch_h, patch_w) -> [B, N, D_patch]
// 2. tokens = patches @ weight.T + bias -> [B, N, D_model]
// 3. if pos_embed != nullptr: tokens += pos_embed
//
// Arguments:
// - input: [B, C, H, W]
// - weight: linear projection weights [D_model, D_patch]
// - bias: optional projection bias [D_model]
// - patch_h, patch_w: patch dimensions
// - pos_embed: optional learned position embeddings [1, N, D_model]
std::shared_ptr<NDArray> patch_embed(const NDArray& input,
                                     const NDArray& weight,
                                     const NDArray* bias = nullptr,
                                     int64_t patch_h = 2,
                                     int64_t patch_w = 2,
                                     const NDArray* pos_embed = nullptr,
                                     bool channels_first = true);

} // namespace diffusion
} // namespace openkl

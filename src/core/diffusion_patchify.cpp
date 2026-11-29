#include "openkl/diffusion/patchify.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace diffusion {

std::shared_ptr<NDArray> patchify_2d(const NDArray& input,
                                     int64_t patch_h,
                                     int64_t patch_w,
                                     bool channels_first) {
    if (input.ndim() != 4) {
        throw std::invalid_argument("patchify_2d: input must be 4D tensor ([B, C, H, W] or [B, H, W, C])");
    }
    if (patch_h <= 0 || patch_w <= 0) {
        throw std::invalid_argument("patchify_2d: patch dimensions must be positive");
    }

    int64_t B = input.shape()[0];
    int64_t C = channels_first ? input.shape()[1] : input.shape()[3];
    int64_t H = channels_first ? input.shape()[2] : input.shape()[1];
    int64_t W = channels_first ? input.shape()[3] : input.shape()[2];

    if (H % patch_h != 0 || W % patch_w != 0) {
        throw std::invalid_argument("patchify_2d: Image dimensions (" + std::to_string(H) + "x" +
                                    std::to_string(W) + ") not divisible by patch (" +
                                    std::to_string(patch_h) + "x" + std::to_string(patch_w) + ")");
    }

    int64_t N_h = H / patch_h;
    int64_t N_w = W / patch_w;
    int64_t N = N_h * N_w;
    int64_t D_patch = C * patch_h * patch_w;

    auto out = NDArray::create({B, N, D_patch}, DataType::Float32);
    const float* pin = static_cast<const float*>(input.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t nh = 0; nh < N_h; ++nh) {
            for (int64_t nw = 0; nw < N_w; ++nw) {
                int64_t token_idx = nh * N_w + nw;
                float* token_out = pout + (b * N + token_idx) * D_patch;

                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t ph = 0; ph < patch_h; ++ph) {
                        int64_t y = nh * patch_h + ph;
                        int64_t feat_offset = (c * patch_h + ph) * patch_w;

                        if (channels_first) {
                            const float* in_row = pin + ((b * C + c) * H + y) * W + (nw * patch_w);
                            #pragma clang loop vectorize(enable)
                            for (int64_t pw = 0; pw < patch_w; ++pw) {
                                token_out[feat_offset + pw] = in_row[pw];
                            }
                        } else {
                            for (int64_t pw = 0; pw < patch_w; ++pw) {
                                int64_t x = nw * patch_w + pw;
                                token_out[feat_offset + pw] = pin[((b * H + y) * W + x) * C + c];
                            }
                        }
                    }
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> unpatchify_2d(const NDArray& patches,
                                       int64_t H,
                                       int64_t W,
                                       int64_t patch_h,
                                       int64_t patch_w,
                                       int64_t C,
                                       bool channels_first) {
    if (patches.ndim() != 3) {
        throw std::invalid_argument("unpatchify_2d: patches must be 3D tensor [B, N, D_patch]");
    }
    if (patch_h <= 0 || patch_w <= 0 || H <= 0 || W <= 0 || C <= 0) {
        throw std::invalid_argument("unpatchify_2d: dimensions must be positive");
    }
    if (H % patch_h != 0 || W % patch_w != 0) {
        throw std::invalid_argument("unpatchify_2d: H and W must be divisible by patch sizes");
    }

    int64_t B = patches.shape()[0];
    int64_t N = patches.shape()[1];
    int64_t D_patch = patches.shape()[2];

    int64_t N_h = H / patch_h;
    int64_t N_w = W / patch_w;

    if (N != N_h * N_w) {
        throw std::invalid_argument("unpatchify_2d: N (" + std::to_string(N) +
                                    ") does not match (H/ph)*(W/pw) = " + std::to_string(N_h * N_w));
    }
    if (D_patch != C * patch_h * patch_w) {
        throw std::invalid_argument("unpatchify_2d: D_patch (" + std::to_string(D_patch) +
                                    ") does not match C*ph*pw = " + std::to_string(C * patch_h * patch_w));
    }

    std::vector<int64_t> out_shape = channels_first ? std::vector<int64_t>{B, C, H, W}
                                                    : std::vector<int64_t>{B, H, W, C};
    auto out = NDArray::create(out_shape, DataType::Float32);
    const float* pin = static_cast<const float*>(patches.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t nh = 0; nh < N_h; ++nh) {
            for (int64_t nw = 0; nw < N_w; ++nw) {
                int64_t token_idx = nh * N_w + nw;
                const float* token_in = pin + (b * N + token_idx) * D_patch;

                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t ph = 0; ph < patch_h; ++ph) {
                        int64_t y = nh * patch_h + ph;
                        int64_t feat_offset = (c * patch_h + ph) * patch_w;

                        if (channels_first) {
                            float* out_row = pout + ((b * C + c) * H + y) * W + (nw * patch_w);
                            #pragma clang loop vectorize(enable)
                            for (int64_t pw = 0; pw < patch_w; ++pw) {
                                out_row[pw] = token_in[feat_offset + pw];
                            }
                        } else {
                            for (int64_t pw = 0; pw < patch_w; ++pw) {
                                int64_t x = nw * patch_w + pw;
                                pout[((b * H + y) * W + x) * C + c] = token_in[feat_offset + pw];
                            }
                        }
                    }
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> patchify_3d(const NDArray& input,
                                     int64_t pt,
                                     int64_t ph,
                                     int64_t pw,
                                     bool channels_first) {
    if (input.ndim() != 5) {
        throw std::invalid_argument("patchify_3d: input must be 5D tensor ([B, C, T, H, W] or [B, T, H, W, C])");
    }
    int64_t B = input.shape()[0];
    int64_t C = channels_first ? input.shape()[1] : input.shape()[4];
    int64_t T = channels_first ? input.shape()[2] : input.shape()[1];
    int64_t H = channels_first ? input.shape()[3] : input.shape()[2];
    int64_t W = channels_first ? input.shape()[4] : input.shape()[3];

    if (T % pt != 0 || H % ph != 0 || W % pw != 0) {
        throw std::invalid_argument("patchify_3d: Dimensions not divisible by tubelet shape");
    }

    int64_t N_t = T / pt;
    int64_t N_h = H / ph;
    int64_t N_w = W / pw;
    int64_t N = N_t * N_h * N_w;
    int64_t D_tubelet = C * pt * ph * pw;

    auto out = NDArray::create({B, N, D_tubelet}, DataType::Float32);
    const float* pin = static_cast<const float*>(input.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t nt = 0; nt < N_t; ++nt) {
            for (int64_t nh = 0; nh < N_h; ++nh) {
                for (int64_t nw = 0; nw < N_w; ++nw) {
                    int64_t token_idx = (nt * N_h + nh) * N_w + nw;
                    float* token_out = pout + (b * N + token_idx) * D_tubelet;

                    for (int64_t c = 0; c < C; ++c) {
                        for (int64_t dt = 0; dt < pt; ++dt) {
                            int64_t t_idx = nt * pt + dt;
                            for (int64_t dh = 0; dh < ph; ++dh) {
                                int64_t y = nh * ph + dh;
                                int64_t feat_offset = ((c * pt + dt) * ph + dh) * pw;

                                if (channels_first) {
                                    const float* in_row = pin + (((b * C + c) * T + t_idx) * H + y) * W + (nw * pw);
                                    #pragma clang loop vectorize(enable)
                                    for (int64_t dw = 0; dw < pw; ++dw) {
                                        token_out[feat_offset + dw] = in_row[dw];
                                    }
                                } else {
                                    for (int64_t dw = 0; dw < pw; ++dw) {
                                        int64_t x = nw * pw + dw;
                                        token_out[feat_offset + dw] = pin[(((b * T + t_idx) * H + y) * W + x) * C + c];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> unpatchify_3d(const NDArray& patches,
                                       int64_t T,
                                       int64_t H,
                                       int64_t W,
                                       int64_t pt,
                                       int64_t ph,
                                       int64_t pw,
                                       int64_t C,
                                       bool channels_first) {
    if (patches.ndim() != 3) {
        throw std::invalid_argument("unpatchify_3d: patches must be 3D tensor [B, N, D_tubelet]");
    }
    int64_t B = patches.shape()[0];
    int64_t N = patches.shape()[1];
    int64_t D_tubelet = patches.shape()[2];

    int64_t N_t = T / pt;
    int64_t N_h = H / ph;
    int64_t N_w = W / pw;

    if (N != N_t * N_h * N_w) {
        throw std::invalid_argument("unpatchify_3d: N mismatch with target spatio-temporal grid");
    }
    if (D_tubelet != C * pt * ph * pw) {
        throw std::invalid_argument("unpatchify_3d: D_tubelet mismatch with C*pt*ph*pw");
    }

    std::vector<int64_t> out_shape = channels_first ? std::vector<int64_t>{B, C, T, H, W}
                                                    : std::vector<int64_t>{B, T, H, W, C};
    auto out = NDArray::create(out_shape, DataType::Float32);
    const float* pin = static_cast<const float*>(patches.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t nt = 0; nt < N_t; ++nt) {
            for (int64_t nh = 0; nh < N_h; ++nh) {
                for (int64_t nw = 0; nw < N_w; ++nw) {
                    int64_t token_idx = (nt * N_h + nh) * N_w + nw;
                    const float* token_in = pin + (b * N + token_idx) * D_tubelet;

                    for (int64_t c = 0; c < C; ++c) {
                        for (int64_t dt = 0; dt < pt; ++dt) {
                            int64_t t_idx = nt * pt + dt;
                            for (int64_t dh = 0; dh < ph; ++dh) {
                                int64_t y = nh * ph + dh;
                                int64_t feat_offset = ((c * pt + dt) * ph + dh) * pw;

                                if (channels_first) {
                                    float* out_row = pout + (((b * C + c) * T + t_idx) * H + y) * W + (nw * pw);
                                    #pragma clang loop vectorize(enable)
                                    for (int64_t dw = 0; dw < pw; ++dw) {
                                        out_row[dw] = token_in[feat_offset + dw];
                                    }
                                } else {
                                    for (int64_t dw = 0; dw < pw; ++dw) {
                                        int64_t x = nw * pw + dw;
                                        pout[(((b * T + t_idx) * H + y) * W + x) * C + c] = token_in[feat_offset + dw];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> patch_embed(const NDArray& input,
                                     const NDArray& weight,
                                     const NDArray* bias,
                                     int64_t patch_h,
                                     int64_t patch_w,
                                     const NDArray* pos_embed,
                                     bool channels_first) {
    auto patches = patchify_2d(input, patch_h, patch_w, channels_first);
    int64_t B = patches->shape()[0];
    int64_t N = patches->shape()[1];
    int64_t D_patch = patches->shape()[2];

    if (weight.ndim() != 2) {
        throw std::invalid_argument("patch_embed: weight must be 2D [D_model, D_patch]");
    }
    int64_t D_model = weight.shape()[0];
    if (weight.shape()[1] != D_patch) {
        throw std::invalid_argument("patch_embed: weight in_features (" + std::to_string(weight.shape()[1]) +
                                    ") must match D_patch (" + std::to_string(D_patch) + ")");
    }

    auto out = NDArray::create({B, N, D_model}, DataType::Float32);
    const float* pP = static_cast<const float*>(patches->raw_data());
    const float* pW = static_cast<const float*>(weight.raw_data());
    const float* pB = bias ? static_cast<const float*>(bias->raw_data()) : nullptr;
    const float* pPos = pos_embed ? static_cast<const float*>(pos_embed->raw_data()) : nullptr;
    float* pOut = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t n = 0; n < N; ++n) {
            const float* patch_vec = pP + (b * N + n) * D_patch;
            float* out_vec = pOut + (b * N + n) * D_model;

            for (int64_t m = 0; m < D_model; ++m) {
                const float* w_row = pW + m * D_patch;
                float dot = pB ? pB[m] : 0.0f;
                #pragma clang loop vectorize(enable)
                for (int64_t d = 0; d < D_patch; ++d) {
                    dot += patch_vec[d] * w_row[d];
                }
                if (pPos) {
                    // pos_embed: [1, N, D_model] or [B, N, D_model]
                    int64_t pos_idx = (pos_embed->size() == B * N * D_model) ? (b * N + n) * D_model + m
                                                                             : (n * D_model + m);
                    dot += pPos[pos_idx];
                }
                out_vec[m] = dot;
            }
        }
    }

    return out;
}

} // namespace diffusion
} // namespace openkl

#include <metal_stdlib>
using namespace metal;

// Phase 311: 1.58-bit Ternary BitNet GEMM Kernels ({-1, 0, +1} Precision)
// Eliminates floating-point multiplications: Y = sum_{w=+1} X - sum_{w=-1} X

kernel void bitnet_ternary_gemm(
    device const float* X          [[buffer(0)]],
    device const uchar* W_packed   [[buffer(1)]],
    device float* Y                [[buffer(2)]],
    constant uint& M               [[buffer(3)]],
    constant uint& K               [[buffer(4)]],
    constant uint& N               [[buffer(5)]],
    constant float& scale          [[buffer(6)]],
    device const float* bias       [[buffer(7)]],
    constant bool& has_bias        [[buffer(8)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint m = gid.y;
    uint n = gid.x;
    if (m >= M || n >= N) return;

    uint bytes_per_k = (K + 3) / 4;
    device const float* x_row = X + (m * K);
    device const uchar* w_col = W_packed + (n * bytes_per_k);

    float acc = 0.0f;
    uint full_bytes = K / 4;
    uint kb = 0;

    for (; kb < full_bytes; ++kb) {
        uchar byte = w_col[kb];
        uint k = kb * 4;

        uchar b0 = (byte >> 0) & 0x3;
        uchar b1 = (byte >> 2) & 0x3;
        uchar b2 = (byte >> 4) & 0x3;
        uchar b3 = (byte >> 6) & 0x3;

        acc += (b0 == 1) ? x_row[k + 0] : ((b0 == 2) ? -x_row[k + 0] : 0.0f);
        acc += (b1 == 1) ? x_row[k + 1] : ((b1 == 2) ? -x_row[k + 1] : 0.0f);
        acc += (b2 == 1) ? x_row[k + 2] : ((b2 == 2) ? -x_row[k + 2] : 0.0f);
        acc += (b3 == 1) ? x_row[k + 3] : ((b3 == 2) ? -x_row[k + 3] : 0.0f);
    }

    if (K % 4 != 0) {
        uchar byte = w_col[kb];
        uint k = kb * 4;
        uint rem = K % 4;
        for (uint b = 0; b < rem; ++b) {
            uchar code = (byte >> (b * 2)) & 0x3;
            if (code == 1) acc += x_row[k + b];
            else if (code == 2) acc -= x_row[k + b];
        }
    }

    acc *= scale;
    if (has_bias) {
        acc += bias[n];
    }
    Y[m * N + n] = acc;
}

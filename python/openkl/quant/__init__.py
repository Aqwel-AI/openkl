"""
OpenKL Advanced Low-Bit Quantization & Weight-Only Kernels (Track N, Phases 271–275).

Provides:
- Phase 271: Activation-Aware Weight Quantization (AWQ)
- Phase 272: Generalized Post-Training Quantization (GPTQ)
- Phase 273: SmoothQuant W8A8 Quantization
- Phase 274: Fused Low-Bit GEMV Micro-Kernels (INT4 / INT3 / INT2)
- Phase 275: Quantized Model Loader & Serving Engine
"""

from .awq import (
    AWQQuantResult,
    awq_profile_activations,
    awq_compute_scale_factors,
    awq_quantize,
    awq_quantize_layer,
)

from .gptq import (
    GPTQQuantResult,
    gptq_compute_hessian,
    gptq_invert_hessian,
    gptq_quantize,
    gptq_quantize_layer,
)

from .smoothquant import (
    SmoothQuantResult,
    smoothquant_compute_scales,
    smoothquant_transform,
    quantize_int8_per_tensor,
    quantize_int8_per_channel,
    w8a8_gemm,
)

from .gemv import (
    pack_int4,
    unpack_int4,
    pack_int2,
    unpack_int2,
    pack_int3,
    unpack_int3,
    gemv_int4,
    gemv_int3,
    gemv_int2,
    gemv_lowbit,
)

from .loader import (
    QuantizedLinearWeights,
    QuantizedModelArchive,
    quantized_linear_forward,
)

__all__ = [
    # AWQ
    "AWQQuantResult",
    "awq_profile_activations",
    "awq_compute_scale_factors",
    "awq_quantize",
    "awq_quantize_layer",
    # GPTQ
    "GPTQQuantResult",
    "gptq_compute_hessian",
    "gptq_invert_hessian",
    "gptq_quantize",
    "gptq_quantize_layer",
    # SmoothQuant
    "SmoothQuantResult",
    "smoothquant_compute_scales",
    "smoothquant_transform",
    "quantize_int8_per_tensor",
    "quantize_int8_per_channel",
    "w8a8_gemm",
    # GEMV
    "pack_int4",
    "unpack_int4",
    "pack_int2",
    "unpack_int2",
    "pack_int3",
    "unpack_int3",
    "gemv_int4",
    "gemv_int3",
    "gemv_int2",
    "gemv_lowbit",
    # Serving
    "QuantizedLinearWeights",
    "QuantizedModelArchive",
    "quantized_linear_forward",
]

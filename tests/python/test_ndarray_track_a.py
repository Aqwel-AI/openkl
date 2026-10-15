import pytest
import math
import openkl as kl
import openkl.numpy as knp

def test_bf16_creation_and_properties():
    """Phase 164: Brain Floating Point (bfloat16) creation and properties."""
    data = [1.0, -2.5, 4.0, 0.125]
    arr = knp.array(data, dtype=knp.bfloat16)
    assert arr.dtype == "bfloat16"
    assert arr.itemsize == 2
    assert arr.size == 4
    assert arr.nbytes == 8
    assert arr.ndim == 1
    assert arr.shape == (4,)
    
    # Check values reconstructed via tolist()
    res = arr.tolist()
    assert len(res) == 4
    for orig, val in zip(data, res):
        assert abs(orig - val) < 1e-2

def test_bf16_zeros_ones_multidim():
    """Phase 164: BF16 multidimensional zeros, ones, and reshaping."""
    z = knp.zeros((3, 4), dtype=knp.bfloat16)
    assert z.dtype == "bfloat16"
    assert z.shape == (3, 4)
    assert z.nbytes == 24
    assert all(x == 0.0 for row in z.tolist() for x in row)
    
    o = knp.ones((2, 3), dtype=knp.bfloat16)
    assert o.dtype == "bfloat16"
    assert o.shape == (2, 3)
    assert all(x == 1.0 for row in o.tolist() for x in row)

def test_bf16_vector_arithmetic():
    """Phase 165: BFloat16 Vector Math (+, -, *, /) and Reductions."""
    a = knp.array([1.0, 2.0, 3.0, 4.0], dtype=knp.bfloat16)
    b = knp.array([0.5, 1.5, 2.5, 3.5], dtype=knp.bfloat16)
    
    # Addition
    c_add = a + b
    assert c_add.dtype == "bfloat16"
    assert [round(x, 2) for x in c_add.tolist()] == [1.5, 3.5, 5.5, 7.5]
    
    # Subtraction
    c_sub = a - b
    assert c_sub.dtype == "bfloat16"
    assert [round(x, 2) for x in c_sub.tolist()] == [0.5, 0.5, 0.5, 0.5]
    
    # Multiplication
    c_mul = a * b
    assert c_mul.dtype == "bfloat16"
    assert [round(x, 2) for x in c_mul.tolist()] == [0.5, 3.0, 7.5, 14.0]
    
    # Division
    c_div = a / b
    assert c_div.dtype == "bfloat16"
    assert [round(x, 2) for x in c_div.tolist()] == [2.0, 1.34, 1.2, 1.14]

def test_bf16_type_promotion():
    """Phase 165: Type promotion rules for BFloat16."""
    bf = knp.array([1.0, 2.0], dtype=knp.bfloat16)
    f32 = knp.array([3.0, 4.0], dtype=knp.float32)
    f64 = knp.array([5.0, 6.0], dtype=knp.float64)
    
    res32 = bf + f32
    assert res32.dtype == "float32"
    
    res64 = bf + f64
    assert res64.dtype == "float64"
    
    # Casting
    casted_f32 = bf.astype("float32")
    assert casted_f32.dtype == "float32"
    assert [round(x, 1) for x in casted_f32.tolist()] == [1.0, 2.0]
    
    casted_back = casted_f32.astype("bfloat16")
    assert casted_back.dtype == "bfloat16"

def test_bf16_pytorch_dlpack_zero_copy():
    """Phase 165/166: Bidirectional zero-copy DLPack interop with torch.bfloat16."""
    try:
        import torch
    except ImportError:
        pytest.skip("PyTorch not installed")
        
    t = torch.tensor([1.5, -2.0, 3.25, 4.0], dtype=torch.bfloat16)
    arr = knp.from_dlpack(t)
    assert arr.dtype == "bfloat16"
    assert arr.shape == (4,)
    assert arr.data_ptr == t.data_ptr()
    
    # Check values
    assert [round(x, 2) for x in arr.tolist()] == [1.5, -2.0, 3.25, 4.0]
    
    # Export back to torch
    t2 = torch.from_dlpack(arr)
    assert t2.dtype == torch.bfloat16
    assert t2.data_ptr() == arr.data_ptr
    assert torch.allclose(t, t2)

def test_int8_quantization_symmetric():
    """Phase 166: INT8 Symmetric Quantization and Dequantization."""
    orig = knp.array([-10.0, -5.0, 0.0, 5.0, 10.0], dtype=knp.float32)
    q_arr, scale, zp = knp.quantize_int8(orig, symmetric=True)
    
    assert q_arr.dtype == "int8"
    assert zp == 0
    assert scale > 0
    
    deq = knp.dequantize_int8(q_arr, scale, zp, dtype="float32")
    for o, d in zip(orig.tolist(), deq.tolist()):
        assert abs(o - d) <= scale * 1.5

def test_int8_quantization_asymmetric():
    """Phase 166: INT8 Asymmetric Quantization and Dequantization."""
    orig = knp.array([2.0, 3.5, 7.0, 11.2, 15.0], dtype=knp.float32)
    q_arr, scale, zp = knp.quantize_int8(orig, symmetric=False)
    
    assert q_arr.dtype == "int8"
    assert scale > 0
    
    deq = knp.dequantize_int8(q_arr, scale, zp, dtype="float32")
    for o, d in zip(orig.tolist(), deq.tolist()):
        assert abs(o - d) <= scale * 1.5

def test_int4_packed_quantization():
    """Phase 167: 4-Bit Sub-Byte Packed Quantization (INT4 / Q4_0)."""
    raw_vals = [float(i) * 0.5 for i in range(32)]
    orig = knp.array(raw_vals, dtype=knp.float32)
    
    packed, scales, zeros = knp.quantize_int4(orig, block_size=16)
    
    # 32 elements packed into 4-bit nibbles = 16 bytes
    assert packed.size == 16
    assert packed.nbytes == 16
    assert scales.size == 2
    
    # Dequantize
    deq = knp.dequantize_int4(packed, scales, zeros, original_shape=orig.shape, block_size=16)
    assert deq.shape == (32,)
    assert deq.dtype == "float32"
    
    # Verify reconstruction accuracy
    for o, d in zip(orig.tolist(), deq.tolist()):
        assert abs(o - d) <= 1.0

def test_fp8_e4m3_and_e5m2_formats():
    """Phase 168: Microscaling FP8 E4M3 and E5M2 Formats."""
    data = [1.0, 2.0, -0.5, 4.0]
    
    # FP8 E4M3
    arr_e4m3 = knp.array(data, dtype=knp.fp8_e4m3)
    assert arr_e4m3.dtype == "fp8_e4m3"
    assert arr_e4m3.itemsize == 1
    assert arr_e4m3.nbytes == 4
    
    e4m3_floats = arr_e4m3.tolist()
    assert len(e4m3_floats) == 4
    for orig, f in zip(data, e4m3_floats):
        assert abs(orig - f) < 0.2
        
    # FP8 E5M2
    arr_e5m2 = knp.array(data, dtype=knp.fp8_e5m2)
    assert arr_e5m2.dtype == "fp8_e5m2"
    assert arr_e5m2.itemsize == 1
    assert arr_e5m2.nbytes == 4
    
    e5m2_floats = arr_e5m2.tolist()
    assert len(e5m2_floats) == 4
    for orig, f in zip(data, e5m2_floats):
        assert abs(orig - f) < 0.3
        
    # Cast to float32
    c_f32 = arr_e4m3.astype("float32")
    assert c_f32.dtype == "float32"

def test_fused_dynamic_dequantize_matmul():
    """Phase 169 & 170: Fused Dequantize-MatMul Mixed-Precision GEMM."""
    A = knp.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    W = knp.array([[0.5, -1.0], [2.0, 1.5]], dtype="float32")
    
    expected = A @ W
    
    # Quantize W with INT8
    q_w, scale, zp = knp.quantize_int8(W, symmetric=True)
    res_int8 = knp.matmul_quantized(A, q_w, scale, zp, is_int4=False)
    
    assert res_int8.shape == (2, 2)
    assert res_int8.dtype == "float32"
    for r_row, e_row in zip(res_int8.tolist(), expected.tolist()):
        for r_val, e_val in zip(r_row, e_row):
            assert abs(r_val - e_val) < 0.2
            
    # Quantize W with INT4
    packed_w, s_w, z_w = knp.quantize_int4(W, block_size=4)
    res_int4 = knp.matmul_quantized(A, packed_w, s_w, z_w, is_int4=True, original_shape=W.shape, block_size=4)
    assert res_int4.shape == (2, 2)
    assert res_int4.dtype == "float32"

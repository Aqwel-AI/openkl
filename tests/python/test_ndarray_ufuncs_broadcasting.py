import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp

def test_phase_111_broadcasting_shapes_and_zero_copy_strides():
    """
    Phase 111: Generalized N-Dimensional Broadcasting Iterator.
    Verify dimension expansion, prepended singleton axes, and 0-stride zero-copy views.
    """
    # 1D to 2D broadcast
    a = knp.array([1.0, 2.0, 3.0, 4.0])
    b = a.broadcast_to((3, 4))
    assert b.shape == (3, 4)
    assert b.strides == (0, 8)  # Stride 0 along expanded dimension!
    assert b.has_base
    assert b.data_ptr == a.data_ptr

    # Compare values against numpy
    np_a = np.array([1.0, 2.0, 3.0, 4.0])
    np_b = np.broadcast_to(np_a, (3, 4))
    assert np.allclose(b.to_numpy(), np_b)

    # broadcast_arrays
    x = knp.array([[10.0], [20.0], [30.0]])  # (3, 1)
    y = knp.array([1.0, 2.0, 3.0, 4.0])       # (4,) -> (1, 4)
    bx, by = knp.broadcast_arrays(x, y)
    assert bx.shape == (3, 4)
    assert by.shape == (3, 4)
    assert bx.strides == (8, 0)
    assert by.strides == (0, 8)

    # Incompatible shapes should raise ValueError/invalid_argument
    with pytest.raises(Exception):
        a.broadcast_to((3, 5))

def test_phase_112_vectorized_arithmetic_kernels():
    """
    Phase 112: Vectorized SIMD Arithmetic (+, -, *, /, //, %, **, neg, abs).
    Differential verification against NumPy baseline.
    """
    np_x = np.array([10.0, 20.0, 35.0, 42.0], dtype=np.float64)
    np_y = np.array([2.0, 4.0, 5.0, 8.0], dtype=np.float64)

    kx = knp.array(np_x)
    ky = knp.array(np_y)

    # Addition
    assert np.allclose((kx + ky).to_numpy(), np_x + np_y)
    assert np.allclose(knp.add(kx, ky).to_numpy(), np.add(np_x, np_y))

    # Subtraction
    assert np.allclose((kx - ky).to_numpy(), np_x - np_y)
    assert np.allclose(knp.subtract(kx, ky).to_numpy(), np.subtract(np_x, np_y))

    # Multiplication
    assert np.allclose((kx * ky).to_numpy(), np_x * np_y)
    assert np.allclose(knp.multiply(kx, ky).to_numpy(), np.multiply(np_x, np_y))

    # Division (True divide)
    assert np.allclose((kx / ky).to_numpy(), np_x / np_y)
    assert np.allclose(knp.divide(kx, ky).to_numpy(), np.divide(np_x, np_y))

    # Floor Division
    assert np.allclose((kx // ky).to_numpy(), np_x // np_y)
    assert np.allclose(knp.floor_divide(kx, ky).to_numpy(), np.floor_divide(np_x, np_y))

    # Modulo / Remainder
    assert np.allclose((kx % ky).to_numpy(), np_x % np_y)
    assert np.allclose(knp.remainder(kx, ky).to_numpy(), np.remainder(np_x, np_y))

    # Power
    assert np.allclose((kx ** ky).to_numpy(), np_x ** np_y)
    assert np.allclose(knp.power(kx, ky).to_numpy(), np.power(np_x, np_y))

    # Unary negation & abs
    assert np.allclose((-kx).to_numpy(), -np_x)
    assert np.allclose(knp.negative(kx).to_numpy(), np.negative(np_x))
    assert np.allclose(abs(-kx).to_numpy(), np.abs(-np_x))

def test_phase_113_metal_gpu_arithmetic():
    """
    Phase 113: Apple Metal GPU Shading Language Arithmetic Kernels.
    """
    dev_name = okl.get_device_info()
    if "Metal" in dev_name:
        np_a = np.ones((500, 500), dtype=np.float32) * 1.5
        np_b = np.ones((500, 500), dtype=np.float32) * 2.5

        ka = knp.array(np_a, dtype="float32", device="metal")
        kb = knp.array(np_b, dtype="float32", device="metal")
        assert ka.device.lower() == "metal"
        assert kb.device.lower() == "metal"

        kc = ka + kb
        assert kc.device.lower() == "metal"
        assert np.allclose(kc.to_numpy(), np_a + np_b)

        k_mul = ka * kb
        assert np.allclose(k_mul.to_numpy(), np_a * np_b)

def test_phase_114_multidimensional_and_scalar_broadcasting():
    """
    Phase 114: Multidimensional N-D Grid Broadcasting & Scalar Arithmetic.
    (3, 1) + (1, 4) -> (3, 4)
    (2, 3, 4) * (4,) -> (2, 3, 4)
    """
    # 2D Grid broadcasting
    np_col = np.array([[1.0], [2.0], [3.0]], dtype=np.float64)  # (3, 1)
    np_row = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float64)  # (1, 4)

    k_col = knp.array(np_col)
    k_row = knp.array(np_row)

    res = k_col + k_row
    assert res.shape == (3, 4)
    assert np.allclose(res.to_numpy(), np_col + np_row)

    # Scalar arithmetic (left & right)
    s_add = k_col + 100.0
    assert np.allclose(s_add.to_numpy(), np_col + 100.0)

    s_radd = 100.0 + k_col
    assert np.allclose(s_radd.to_numpy(), 100.0 + np_col)

    s_sub = k_col - 5.0
    assert np.allclose(s_sub.to_numpy(), np_col - 5.0)

    s_rsub = 50.0 - k_col
    assert np.allclose(s_rsub.to_numpy(), 50.0 - np_col)

    s_mul = k_col * 3.5
    assert np.allclose(s_mul.to_numpy(), np_col * 3.5)

    s_div = k_col / 2.0
    assert np.allclose(s_div.to_numpy(), np_col / 2.0)

    s_rdiv = 12.0 / k_col
    assert np.allclose(s_rdiv.to_numpy(), 12.0 / np_col)

    # 3D broadcasting
    np_3d = np.ones((2, 3, 4), dtype=np.float64)
    np_1d = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    k_3d = knp.array(np_3d)
    k_1d = knp.array(np_1d)

    res_3d = k_3d * k_1d
    assert res_3d.shape == (2, 3, 4)
    assert np.allclose(res_3d.to_numpy(), np_3d * np_1d)

def test_phase_114_mixed_type_promotion_arithmetic():
    """
    Phase 114: Automatic type promotion during arithmetic.
    int32 + float32 -> float64
    int8 + uint8 -> int16
    """
    np_i = np.array([1, 2, 3], dtype=np.int32)
    np_f = np.array([0.5, 1.5, 2.5], dtype=np.float32)

    ki = knp.array(np_i, dtype="int32")
    kf = knp.array(np_f, dtype="float32")

    res = ki + kf
    assert res.dtype == "float64"
    assert np.allclose(res.to_numpy(), np_i + np_f)

def test_phase_115_transcendental_math_functions():
    """
    Phase 115: Transcendental Math Functions.
    Differential verification against NumPy baseline.
    """
    np_v = np.array([0.1, 0.5, 0.9, 1.5, 2.5], dtype=np.float64)
    kv = knp.array(np_v)

    # Trigonometric
    assert np.allclose(knp.sin(kv).to_numpy(), np.sin(np_v))
    assert np.allclose(knp.cos(kv).to_numpy(), np.cos(np_v))
    assert np.allclose(knp.tan(kv).to_numpy(), np.tan(np_v))
    assert np.allclose(knp.arcsin(kv[:3]).to_numpy(), np.arcsin(np_v[:3]))
    assert np.allclose(knp.arccos(kv[:3]).to_numpy(), np.arccos(np_v[:3]))
    assert np.allclose(knp.arctan(kv).to_numpy(), np.arctan(np_v))

    # Exponential & Logarithmic
    assert np.allclose(knp.exp(kv).to_numpy(), np.exp(np_v))
    assert np.allclose(knp.log(kv).to_numpy(), np.log(np_v))
    assert np.allclose(knp.log2(kv).to_numpy(), np.log2(np_v))
    assert np.allclose(knp.log10(kv).to_numpy(), np.log10(np_v))
    assert np.allclose(knp.sqrt(kv).to_numpy(), np.sqrt(np_v))

    # Hyperbolic
    assert np.allclose(knp.sinh(kv).to_numpy(), np.sinh(np_v))
    assert np.allclose(knp.cosh(kv).to_numpy(), np.cosh(np_v))
    assert np.allclose(knp.tanh(kv).to_numpy(), np.tanh(np_v))

def test_phase_116_comparisons_bitwise_where():
    """
    Phase 116: Bitwise, Logical & Comparison Operators + Where Selection.
    """
    np_a = np.array([1, 5, 10, 15, 20], dtype=np.int64)
    np_b = np.array([2, 5, 8, 15, 25], dtype=np.int64)
    ka = knp.array(np_a)
    kb = knp.array(np_b)

    # Comparisons
    assert np.array_equal((ka == kb).to_numpy(), np_a == np_b)
    assert np.array_equal((ka != kb).to_numpy(), np_a != np_b)
    assert np.array_equal((ka < kb).to_numpy(), np_a < np_b)
    assert np.array_equal((ka <= kb).to_numpy(), np_a <= np_b)
    assert np.array_equal((ka > kb).to_numpy(), np_a > np_b)
    assert np.array_equal((ka >= kb).to_numpy(), np_a >= kb.to_numpy())

    # Bitwise
    assert np.array_equal((ka & kb).to_numpy(), np_a & np_b)
    assert np.array_equal((ka | kb).to_numpy(), np_a | np_b)
    assert np.array_equal((ka ^ kb).to_numpy(), np_a ^ np_b)
    assert np.array_equal((~ka).to_numpy(), ~np_a)
    assert np.array_equal((ka << 2).to_numpy(), np_a << 2)
    assert np.array_equal((ka >> 1).to_numpy(), np_a >> 1)

    # Where Selection
    cond = ka > 8
    np_cond = np_a > 8
    res = knp.where(cond, ka, kb * 10)
    np_res = np.where(np_cond, np_a, np_b * 10)
    assert np.array_equal(res.to_numpy(), np_res)

def test_phase_117_custom_python_vectorize():
    """
    Phase 117: Custom Python UFunc Vectorization.
    """
    fn = lambda x, y: x**2 + 2*y + 1
    v_okl = knp.vectorize(fn)

    np_x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    np_y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

    kx = knp.array(np_x)
    ky = knp.array(np_y)

    res_okl = v_okl(kx, ky)
    res_np = np.vectorize(fn)(np_x, np_y)
    assert np.allclose(res_okl.to_numpy(), res_np)

def test_phase_118_rounding_and_clipping():
    """
    Phase 118: Floating-point Rounding & Clipping Kernels.
    """
    np_vals = np.array([-2.7, -1.2, 0.0, 1.3, 2.8, 5.5], dtype=np.float64)
    k_vals = knp.array(np_vals)

    assert np.allclose(knp.floor(k_vals).to_numpy(), np.floor(np_vals))
    assert np.allclose(knp.ceil(k_vals).to_numpy(), np.ceil(np_vals))
    assert np.allclose(knp.trunc(k_vals).to_numpy(), np.trunc(np_vals))
    assert np.allclose(knp.round_(k_vals).to_numpy(), np.round(np_vals))

    # Clip
    assert np.allclose(knp.clip(k_vals, -1.0, 3.0).to_numpy(), np.clip(np_vals, -1.0, 3.0))

    # Copysign
    np_signs = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    k_signs = knp.array(np_signs)
    assert np.allclose(knp.copysign(k_vals, k_signs).to_numpy(), np.copysign(np_vals, np_signs))

def test_phase_119_inplace_arithmetic_and_aliasing():
    """
    Phase 119: In-place Arithmetic (+=, -=, *=, /=) & Aliasing Detection.
    """
    a = knp.array([10.0, 20.0, 30.0, 40.0])
    b = knp.array([1.0, 2.0, 3.0, 4.0])

    # Check aliasing
    assert knp.shares_memory(a, a)
    assert not knp.shares_memory(a, b)
    slice_a = a[1:3]
    assert knp.shares_memory(a, slice_a)

    # In-place operations
    orig_ptr = a.data_ptr
    a += b
    assert a.data_ptr == orig_ptr  # 0 allocations!
    assert np.allclose(a.to_numpy(), [11.0, 22.0, 33.0, 44.0])

    a -= b
    assert a.data_ptr == orig_ptr
    assert np.allclose(a.to_numpy(), [10.0, 20.0, 30.0, 40.0])

    a *= 2.0
    assert a.data_ptr == orig_ptr
    assert np.allclose(a.to_numpy(), [20.0, 40.0, 60.0, 80.0])

    a /= 2.0
    assert a.data_ptr == orig_ptr
    assert np.allclose(a.to_numpy(), [10.0, 20.0, 30.0, 40.0])

def test_phase_120_generalized_reductions():
    """
    Phase 120: Generalized Reduction Engine (sum, prod, min, max, mean, cumsum, outer).
    """
    np_mat = np.arange(1, 13, dtype=np.float64).reshape((3, 4))
    k_mat = knp.array(np_mat)

    # Global sum, prod, min, max, mean
    assert np.isclose(knp.sum(k_mat).to_numpy().item(), np.sum(np_mat))
    assert np.isclose(knp.amin(k_mat).to_numpy().item(), np.amin(np_mat))
    assert np.isclose(knp.amax(k_mat).to_numpy().item(), np.amax(np_mat))
    assert np.isclose(knp.mean(k_mat).to_numpy().item(), np.mean(np_mat))

    # Axis 0 reductions
    assert np.allclose(knp.sum(k_mat, axis=0).to_numpy(), np.sum(np_mat, axis=0))
    assert np.allclose(knp.mean(k_mat, axis=0).to_numpy(), np.mean(np_mat, axis=0))

    # Axis 1 reductions
    assert np.allclose(knp.sum(k_mat, axis=1).to_numpy(), np.sum(np_mat, axis=1))
    assert np.allclose(knp.mean(k_mat, axis=1).to_numpy(), np.mean(np_mat, axis=1))

    # Cumsum
    assert np.allclose(knp.cumsum(k_mat).to_numpy(), np.cumsum(np_mat))

    # Outer product
    u = knp.array([1.0, 2.0, 3.0])
    v = knp.array([10.0, 20.0])
    assert np.allclose(knp.outer(u, v).to_numpy(), np.outer([1.0, 2.0, 3.0], [10.0, 20.0]))

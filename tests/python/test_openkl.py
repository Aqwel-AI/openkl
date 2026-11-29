import sys
import os
import numpy as np

# Ensure openkl package is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))

import openkl as okl

def test_device_info():
    info = okl.get_device_info()
    print(f"Device Info: {info}")
    print(f"Metal available: {okl.is_metal_available()}")
    assert len(info) > 0

def test_series_creation():
    s = okl.Series([1.0, 2.0, 3.0, 4.0, 5.0], name="test_series")
    assert len(s) == 5
    assert s.name == "test_series"
    assert s[0] == 1.0
    assert s[-1] == 5.0
    print(f"\nSeries representation:\n{s}")

def test_reductions():
    data = np.linspace(1.0, 100.0, 10000, dtype=np.float32)
    s = okl.Series(data, name="numbers")

    np_sum = float(np.sum(data))
    okl_sum = s.sum()
    print(f"NumPy Sum: {np_sum:.4f}, OpenKL Sum: {okl_sum:.4f}")
    assert np.isclose(okl_sum, np_sum, rtol=1e-3)

    np_mean = float(np.mean(data))
    okl_mean = s.mean()
    print(f"NumPy Mean: {np_mean:.4f}, OpenKL Mean: {okl_mean:.4f}")
    assert np.isclose(okl_mean, np_mean, rtol=1e-3)

    assert np.isclose(s.min(), float(np.min(data)), rtol=1e-4)
    assert np.isclose(s.max(), float(np.max(data)), rtol=1e-4)
    assert np.isclose(s.var(ddof=1), float(np.var(data, ddof=1)), rtol=1e-3)
    assert np.isclose(s.std(ddof=1), float(np.std(data, ddof=1)), rtol=1e-3)

    # Cumsum
    s_small = okl.Series([1.0, 2.0, 3.0, 4.0])
    cs = s_small.cumsum()
    assert np.allclose(cs.to_numpy(), [1.0, 3.0, 6.0, 10.0])
    print("[PASS] Reductions & Statistics (sum, mean, min, max, var, std, cumsum)")

def test_arithmetic():
    s1 = okl.Series([10.0, 20.0, 30.0])
    s2 = okl.Series([2.0, 4.0, 5.0])

    # Addition
    assert np.allclose((s1 + s2).to_numpy(), [12.0, 24.0, 35.0])
    assert np.allclose((s1 + 5.0).to_numpy(), [15.0, 25.0, 35.0])
    assert np.allclose((5.0 + s1).to_numpy(), [15.0, 25.0, 35.0])

    # Subtraction
    assert np.allclose((s1 - s2).to_numpy(), [8.0, 16.0, 25.0])
    assert np.allclose((s1 - 5.0).to_numpy(), [5.0, 15.0, 25.0])
    assert np.allclose((50.0 - s1).to_numpy(), [40.0, 30.0, 20.0])

    # Multiplication
    assert np.allclose((s1 * s2).to_numpy(), [20.0, 80.0, 150.0])
    assert np.allclose((s1 * 3.0).to_numpy(), [30.0, 60.0, 90.0])
    assert np.allclose((3.0 * s1).to_numpy(), [30.0, 60.0, 90.0])

    # Division
    assert np.allclose((s1 / s2).to_numpy(), [5.0, 5.0, 6.0])
    assert np.allclose((s1 / 2.0).to_numpy(), [5.0, 10.0, 15.0])
    assert np.allclose((60.0 / s1).to_numpy(), [6.0, 3.0, 2.0])

    # Modulo
    assert np.allclose((s1 % s2).to_numpy(), [0.0, 0.0, 0.0])
    s_mod = okl.Series([14.0, 23.0])
    assert np.allclose((s_mod % 5.0).to_numpy(), [4.0, 3.0])

    # Power
    s_base = okl.Series([2.0, 3.0, 4.0])
    assert np.allclose((s_base ** 2.0).to_numpy(), [4.0, 9.0, 16.0])
    assert np.allclose((2.0 ** s_base).to_numpy(), [4.0, 8.0, 16.0])

    # Negation
    assert np.allclose((-s1).to_numpy(), [-10.0, -20.0, -30.0])
    print("[PASS] Extended Arithmetic (+, -, *, /, %, **, neg)")

def test_math_functions():
    s = okl.Series([-4.0, 9.0, -16.0])
    assert np.allclose(s.abs().to_numpy(), [4.0, 9.0, 16.0])

    s_pos = okl.Series([4.0, 16.0, 25.0])
    assert np.allclose(s_pos.sqrt().to_numpy(), [2.0, 4.0, 5.0])

    s_zero = okl.Series([0.0, 1.0])
    assert np.allclose(s_zero.exp().to_numpy(), [1.0, np.e])

    s_exp = okl.Series([1.0, np.e])
    assert np.allclose(s_exp.log().to_numpy(), [0.0, 1.0])
    print("[PASS] Unary Math Functions (abs, sqrt, exp, log)")

def test_comparisons_and_predicates():
    s = okl.Series([10.0, 20.0, 30.0, 40.0, 50.0])

    # Comparisons
    gt = s > 25.0
    assert np.allclose(gt.to_numpy(), [0, 0, 1, 1, 1])

    lt = s < 30.0
    assert np.allclose(lt.to_numpy(), [1, 1, 0, 0, 0])

    ge = s >= 30.0
    assert np.allclose(ge.to_numpy(), [0, 0, 1, 1, 1])

    le = s <= 20.0
    assert np.allclose(le.to_numpy(), [1, 1, 0, 0, 0])

    eq = s == 30.0
    assert np.allclose(eq.to_numpy(), [0, 0, 1, 0, 0])

    ne = s != 30.0
    assert np.allclose(ne.to_numpy(), [1, 1, 0, 1, 1])

    # Compound Boolean predicates: (&, |, ~, ^)
    cond1 = s > 15.0
    cond2 = s < 45.0
    and_mask = cond1 & cond2
    assert np.allclose(and_mask.to_numpy(), [0, 1, 1, 1, 0])

    or_mask = (s <= 10.0) | (s >= 50.0)
    assert np.allclose(or_mask.to_numpy(), [1, 0, 0, 0, 1])

    not_mask = ~cond1
    assert np.allclose(not_mask.to_numpy(), [1, 0, 0, 0, 0])

    xor_mask = cond1 ^ cond2
    assert np.allclose(xor_mask.to_numpy(), [1, 0, 0, 0, 1])

    # Filtering with compound expression: s[(s > 15) & (s < 45)]
    filtered = s[(s > 15.0) & (s < 45.0)]
    assert np.allclose(filtered.to_numpy(), [20.0, 30.0, 40.0])
    print("[PASS] Comparisons (<, <=, ==, !=, >=, >) & Compound Boolean (&, |, ~, ^)")

def test_cuda_diagnostics():
    cuda_avail = okl.is_cuda_available()
    print(f"CUDA available: {cuda_avail}")
    assert isinstance(cuda_avail, bool)

    # Test CUDA device enum and fallback/execution
    s = okl.Series([10.0, 20.0, 30.0, 40.0], device=okl.DeviceType.CUDA, name="cuda_test")
    assert len(s) == 4
    total = s.sum(device=okl.DeviceType.CUDA)
    assert np.isclose(total, 100.0)

    res = (s * 2.0).to_numpy()
    assert np.allclose(res, [20.0, 40.0, 60.0, 80.0])
    print("[PASS] NVIDIA CUDA Backend Diagnostics & Fallback Execution")

if __name__ == "__main__":
    print("Running OpenKL Python tests...")
    test_device_info()
    test_series_creation()
    test_reductions()
    test_arithmetic()
    test_math_functions()
    test_comparisons_and_predicates()
    test_cuda_diagnostics()
    print("\nAll Python tests PASSED successfully!")

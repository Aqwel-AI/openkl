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

def test_arithmetic():
    s1 = okl.Series([10.0, 20.0, 30.0])
    s2 = okl.Series([1.0, 2.0, 3.0])

    s3 = s1 + s2
    expected = [11.0, 22.0, 33.0]
    assert np.allclose(s3.to_numpy(), expected)

    s4 = s1 + 5.0
    expected_scalar = [15.0, 25.0, 35.0]
    assert np.allclose(s4.to_numpy(), expected_scalar)
    print("Arithmetic tests passed!")

def test_filter():
    s = okl.Series([1.0, 10.0, 3.0, 25.0, 2.0])
    mask = s > 5.0
    filtered = s.filter(mask)
    print(f"Filtered result (> 5.0):\n{filtered}")
    assert len(filtered) == 2
    assert np.allclose(filtered.to_numpy(), [10.0, 25.0])

if __name__ == "__main__":
    print("Running OpenKL Python tests...")
    test_device_info()
    test_series_creation()
    test_reductions()
    test_arithmetic()
    test_filter()
    print("\nAll Python tests PASSED successfully!")

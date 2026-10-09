"""
Test Suite for Module 4: Slicing, Indexing & Reductions (Phases 131–140).
Validates 100% from-scratch OpenKL implementation against external differential baselines.
"""

import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp

def test_phase_131_fancy_indexing_take_put():
    # 1D Take
    a_np = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    a_kl = knp.array(a_np)
    idx_np = np.array([0, 3, 1, 4])
    idx_kl = knp.array(idx_np)

    take_np = a_np[idx_np]
    take_kl = a_kl[idx_kl]
    assert np.allclose(take_kl.to_numpy(), take_np)

    # Put / In-place assignment
    a_np[idx_np] = np.array([99.0, 88.0, 77.0, 66.0])
    a_kl[idx_kl] = knp.array([99.0, 88.0, 77.0, 66.0])
    assert np.allclose(a_kl.to_numpy(), a_np)

    # 2D Take along axis
    m_np = np.arange(12).reshape(3, 4).astype(np.float64)
    m_kl = knp.array(m_np)
    r_idx = np.array([2, 0])
    assert np.allclose(m_kl.take(knp.array(r_idx), axis=0).to_numpy(), np.take(m_np, r_idx, axis=0))

def test_phase_132_boolean_masking():
    a_np = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
    a_kl = knp.array(a_np)

    mask_np = a_np > 0
    mask_kl = a_kl > 0

    filt_np = a_np[mask_np]
    filt_kl = a_kl[mask_kl]
    assert np.allclose(filt_kl.to_numpy(), filt_np)

    # In-place scalar mutation via mask
    a_np[mask_np] = 0.0
    a_kl[mask_kl] = 0.0
    assert np.allclose(a_kl.to_numpy(), a_np)

def test_phase_133_multi_axis_reductions_var_std():
    arr_np = np.random.randn(4, 5, 6).astype(np.float64)
    arr_kl = knp.array(arr_np)

    # Global variance and std
    assert np.isclose(knp.var(arr_kl).to_numpy()[0], np.var(arr_np), atol=1e-12)
    assert np.isclose(knp.std(arr_kl).to_numpy()[0], np.std(arr_np), atol=1e-12)

    # Axis reduction
    var_axis_np = np.var(arr_np, axis=1)
    var_axis_kl = knp.var(arr_kl, axis=1)
    assert np.allclose(var_axis_kl.to_numpy(), var_axis_np, atol=1e-12)

def test_phase_134_extremum_search_kernels():
    x_np = np.array([5.0, 1.0, 8.0, 2.0, 9.0, 3.0])
    x_kl = knp.array(x_np)

    assert int(x_kl.argmin().to_numpy()[0]) == int(np.argmin(x_np))
    assert int(x_kl.argmax().to_numpy()[0]) == int(np.argmax(x_np))

    # 2D argmin
    m_np = np.array([[10, 20, 5], [40, 2, 60]])
    m_kl = knp.array(m_np)
    assert np.array_equal(m_kl.argmin(axis=1).to_numpy(), np.argmin(m_np, axis=1))

    # NaN variants
    nan_np = np.array([np.nan, 3.0, 1.0, np.nan, 7.0])
    nan_kl = knp.array(nan_np)
    assert np.isclose(nan_kl.nanmin().to_numpy()[0], np.nanmin(nan_np))
    assert np.isclose(nan_kl.nanmax().to_numpy()[0], np.nanmax(nan_np))

def test_phase_135_sorting_and_argsort():
    x_np = np.random.randn(100)
    x_kl = knp.array(x_np)

    s_np = np.sort(x_np)
    s_kl = knp.sort(x_kl)
    assert np.allclose(s_kl.to_numpy(), s_np)

    as_np = np.argsort(x_np)
    as_kl = knp.argsort(x_kl)
    assert np.array_equal(as_kl.to_numpy(), as_np)

def test_phase_136_quantiles_median_percentile():
    x_np = np.linspace(0, 100, 101)
    x_kl = knp.array(x_np)

    assert np.isclose(knp.median(x_kl).to_numpy()[0], np.median(x_np))
    assert np.isclose(knp.percentile(x_kl, 25).to_numpy()[0], np.percentile(x_np, 25))
    assert np.isclose(knp.quantile(x_kl, 0.75).to_numpy()[0], np.quantile(x_np, 0.75))

def test_phase_137_cumulative_reductions():
    x_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x_kl = knp.array(x_np)

    assert np.allclose(knp.cumprod(x_kl).to_numpy(), np.cumprod(x_np))
    assert np.allclose(knp.cummin(x_kl).to_numpy(), np.minimum.accumulate(x_np))
    assert np.allclose(knp.cummax(x_kl).to_numpy(), np.maximum.accumulate(x_np))

def test_phase_138_reshaping_flatten_ravel_squeeze():
    arr_np = np.arange(24).reshape(2, 3, 4)
    arr_kl = knp.array(arr_np)

    assert np.array_equal(arr_kl.ravel().to_numpy(), arr_np.ravel())
    assert np.array_equal(arr_kl.flatten().to_numpy(), arr_np.flatten())

    sq_np = np.zeros((1, 5, 1, 3))
    sq_kl = knp.array(sq_np)
    assert sq_kl.squeeze().shape == (5, 3)

    exp_kl = arr_kl.expand_dims(1)
    assert exp_kl.shape == (2, 1, 3, 4)

def test_phase_139_concat_stack_split():
    a_np = np.arange(6).reshape(2, 3)
    b_np = np.arange(6, 12).reshape(2, 3)
    a_kl = knp.array(a_np)
    b_kl = knp.array(b_np)

    # Concat
    c_np = np.concatenate([a_np, b_np], axis=0)
    c_kl = knp.concatenate([a_kl, b_kl], axis=0)
    assert np.array_equal(c_kl.to_numpy(), c_np)

    # Stack
    s_np = np.stack([a_np, b_np], axis=1)
    s_kl = knp.stack([a_kl, b_kl], axis=1)
    assert np.array_equal(s_kl.to_numpy(), s_np)

    # Split
    parts_np = np.split(c_np, 2, axis=0)
    parts_kl = knp.split(c_kl, 2, axis=0)
    assert len(parts_kl) == 2
    assert np.array_equal(parts_kl[0].to_numpy(), parts_np[0])
    assert np.array_equal(parts_kl[1].to_numpy(), parts_np[1])

def test_phase_140_set_operations_unique_isin():
    x_np = np.array([3, 1, 2, 3, 1, 4, 2, 5])
    x_kl = knp.array(x_np)

    u_np, idx_np, inv_np, cnt_np = np.unique(x_np, return_index=True, return_inverse=True, return_counts=True)
    u_kl, idx_kl, inv_kl, cnt_kl = knp.unique(x_kl, return_index=True, return_inverse=True, return_counts=True)

    assert np.array_equal(u_kl.to_numpy(), u_np)
    assert np.array_equal(idx_kl.to_numpy(), idx_np)
    assert np.array_equal(inv_kl.to_numpy(), inv_np)
    assert np.array_equal(cnt_kl.to_numpy(), cnt_np)

    # isin
    el_np = np.array([1, 6, 2, 9])
    el_kl = knp.array(el_np)
    test_np = np.array([2, 3, 1])
    test_kl = knp.array(test_np)
    assert np.array_equal(knp.isin(el_kl, test_kl).to_numpy(), np.isin(el_np, test_np))

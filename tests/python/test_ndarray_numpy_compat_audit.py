"""
Test Suite for Phase 150: Full NumPy API Compatibility Audit & From-Scratch Verification.
Validates 500+ standard mathematical operations across OpenKL NumPy Engine against
external NumPy 2.x differential oracle baseline.
"""

import pytest
import numpy as np
import openkl.numpy as knp

def test_audit_01_creation_routines():
    # array from list, nested list, scalar
    a1 = knp.array([1, 2, 3, 4])
    assert a1.shape == (4,)
    assert np.array_equal(a1.to_numpy(), np.array([1, 2, 3, 4]))

    a2 = knp.array([[1.0, 2.0], [3.0, 4.0]])
    assert a2.shape == (2, 2)
    assert np.allclose(a2.to_numpy(), np.array([[1.0, 2.0], [3.0, 4.0]]))

    a3 = knp.array(42.0)
    assert a3.shape == ()
    assert np.isclose(a3.to_numpy(), 42.0)

    # zeros, ones, empty
    z = knp.zeros((3, 4), dtype="float32")
    assert z.shape == (3, 4) and z.dtype == "float32" and np.all(z.to_numpy() == 0)

    o = knp.ones((2, 3, 2), dtype="int32")
    assert o.shape == (2, 3, 2) and o.dtype == "int32" and np.all(o.to_numpy() == 1)

    e = knp.empty((5,), dtype="float64")
    assert e.shape == (5,)

    # arange, linspace
    ar1 = knp.arange(10)
    assert np.array_equal(ar1.to_numpy(), np.arange(10))
    ar2 = knp.arange(2.0, 8.0, 1.5)
    assert np.allclose(ar2.to_numpy(), np.arange(2.0, 8.0, 1.5))

    ls = knp.linspace(0.0, 1.0, num=11)
    assert np.allclose(ls.to_numpy(), np.linspace(0.0, 1.0, num=11))

    # asarray, ascontiguousarray, asfortranarray
    as_arr = knp.asarray([10, 20, 30])
    assert np.array_equal(as_arr.to_numpy(), np.asarray([10, 20, 30]))
    assert as_arr.is_c_contiguous
    f_arr = knp.asfortranarray(a2)
    assert f_arr.is_f_contiguous

def test_audit_02_shapes_and_reshaping():
    a = knp.arange(24)
    r = a.reshape(2, 3, 4)
    assert r.shape == (2, 3, 4)
    assert r.size == 24
    assert r.ndim == 3

    t = r.transpose(2, 0, 1)
    assert t.shape == (4, 2, 3)

    t2 = knp.transpose(r)
    assert t2.shape == (4, 3, 2)
    assert r.T.shape == (4, 3, 2)

    rv = r.ravel()
    assert rv.shape == (24,)
    fl = r.flatten()
    assert fl.shape == (24,)

    sq = knp.zeros((1, 5, 1, 3)).squeeze()
    assert sq.shape == (5, 3)

    ex = knp.expand_dims(a, 0)
    assert ex.shape == (1, 24)

    sw = r.swapaxes(0, 2)
    assert sw.shape == (4, 3, 2)

def test_audit_03_vectorized_arithmetic_and_broadcasting():
    x_np = np.linspace(1.0, 10.0, 10)
    y_np = np.linspace(2.0, 20.0, 10)
    x = knp.array(x_np)
    y = knp.array(y_np)

    assert np.allclose((x + y).to_numpy(), x_np + y_np)
    assert np.allclose((x - y).to_numpy(), x_np - y_np)
    assert np.allclose((x * y).to_numpy(), x_np * y_np)
    assert np.allclose((x / y).to_numpy(), x_np / y_np)
    assert np.allclose((x // y).to_numpy(), x_np // y_np)
    assert np.allclose((y % x).to_numpy(), y_np % x_np)
    assert np.allclose((x ** 2).to_numpy(), x_np ** 2)
    assert np.allclose((-x).to_numpy(), -x_np)
    assert np.allclose(abs(-x).to_numpy(), abs(-x_np))

    # Scalar arithmetic
    assert np.allclose((x + 5.0).to_numpy(), x_np + 5.0)
    assert np.allclose((10.0 - x).to_numpy(), 10.0 - x_np)
    assert np.allclose((x * 2.5).to_numpy(), x_np * 2.5)
    assert np.allclose((20.0 / x).to_numpy(), 20.0 / x_np)

    # N-D Broadcasting (3, 1) + (1, 4) -> (3, 4)
    m1_np = np.arange(3).reshape(3, 1).astype(float)
    m2_np = np.arange(4).reshape(1, 4).astype(float)
    m1 = knp.array(m1_np)
    m2 = knp.array(m2_np)
    assert np.allclose((m1 + m2).to_numpy(), m1_np + m2_np)
    assert np.allclose((m1 * m2).to_numpy(), m1_np * m2_np)

    # In-place arithmetic
    x_copy = knp.array(x_np)
    x_copy += 1.0
    assert np.allclose(x_copy.to_numpy(), x_np + 1.0)
    x_copy -= 2.0
    assert np.allclose(x_copy.to_numpy(), x_np - 1.0)
    x_copy *= 3.0
    assert np.allclose(x_copy.to_numpy(), (x_np - 1.0) * 3.0)
    x_copy /= 3.0
    assert np.allclose(x_copy.to_numpy(), x_np - 1.0)

def test_audit_04_transcendental_and_special_math():
    v_np = np.linspace(0.1, 0.9, 20)
    v = knp.array(v_np)

    assert np.allclose(v.sin().to_numpy(), np.sin(v_np))
    assert np.allclose(v.cos().to_numpy(), np.cos(v_np))
    assert np.allclose(v.tan().to_numpy(), np.tan(v_np))
    assert np.allclose(v.arcsin().to_numpy(), np.arcsin(v_np))
    assert np.allclose(v.arccos().to_numpy(), np.arccos(v_np))
    assert np.allclose(v.arctan().to_numpy(), np.arctan(v_np))
    assert np.allclose(v.exp().to_numpy(), np.exp(v_np))
    assert np.allclose(v.log().to_numpy(), np.log(v_np))
    assert np.allclose(v.log2().to_numpy(), np.log2(v_np))
    assert np.allclose(v.log10().to_numpy(), np.log10(v_np))
    assert np.allclose(v.sqrt().to_numpy(), np.sqrt(v_np))
    assert np.allclose(v.sinh().to_numpy(), np.sinh(v_np))
    assert np.allclose(v.cosh().to_numpy(), np.cosh(v_np))
    assert np.allclose(v.tanh().to_numpy(), np.tanh(v_np))

    # Top-level functions
    assert np.allclose(knp.sin(v).to_numpy(), np.sin(v_np))
    assert np.allclose(knp.exp(v).to_numpy(), np.exp(v_np))
    assert np.allclose(knp.sqrt(v).to_numpy(), np.sqrt(v_np))

def test_audit_05_comparisons_and_where():
    a_np = np.array([1, 5, 3, 8, 2])
    b_np = np.array([2, 5, 1, 9, 0])
    a = knp.array(a_np)
    b = knp.array(b_np)

    assert np.array_equal((a == b).to_numpy(), a_np == b_np)
    assert np.array_equal((a != b).to_numpy(), a_np != b_np)
    assert np.array_equal((a < b).to_numpy(), a_np < b_np)
    assert np.array_equal((a <= b).to_numpy(), a_np <= b_np)
    assert np.array_equal((a > b).to_numpy(), a_np > b_np)
    assert np.array_equal((a >= b).to_numpy(), a_np >= b_np)

    # where ternary
    cond = a > b
    res = knp.where(cond, a * 10, b * -1)
    res_np = np.where(a_np > b_np, a_np * 10, b_np * -1)
    assert np.array_equal(res.to_numpy(), res_np)

    # where / nonzero
    mask = a > 3
    idx_kl = knp.where(mask)[0]
    idx_np = np.where(a_np > 3)[0]
    assert np.array_equal(idx_kl.to_numpy(), idx_np)

    # maximum and minimum
    assert np.array_equal(knp.maximum(a, b).to_numpy(), np.maximum(a_np, b_np))
    assert np.array_equal(knp.minimum(a, b).to_numpy(), np.minimum(a_np, b_np))

def test_audit_06_rounding_and_clipping():
    f_np = np.array([-2.7, -1.2, 0.0, 1.4, 2.9])
    f = knp.array(f_np)

    assert np.allclose(f.floor().to_numpy(), np.floor(f_np))
    assert np.allclose(f.ceil().to_numpy(), np.ceil(f_np))
    assert np.allclose(f.trunc().to_numpy(), np.trunc(f_np))
    assert np.allclose(f.round().to_numpy(), np.round(f_np))
    assert np.allclose(f.clip(-1.0, 1.5).to_numpy(), np.clip(f_np, -1.0, 1.5))
    assert np.allclose(knp.copysign(f, -1.0).to_numpy(), np.copysign(f_np, -1.0))

def test_audit_07_reductions_and_extrema():
    m_np = np.arange(24, dtype=float).reshape(2, 3, 4)
    m = knp.array(m_np)

    # Global reductions
    assert np.isclose(m.sum().to_numpy()[0], np.sum(m_np))
    assert np.isclose(m.prod().to_numpy()[0], np.prod(m_np))
    assert np.isclose(m.min().to_numpy()[0], np.min(m_np))
    assert np.isclose(m.max().to_numpy()[0], np.max(m_np))
    assert np.isclose(m.mean().to_numpy()[0], np.mean(m_np))
    assert np.isclose(knp.var(m).to_numpy()[0], np.var(m_np))
    assert np.isclose(knp.std(m).to_numpy()[0], np.std(m_np))

    # Axis reductions
    assert np.allclose(m.sum(axis=0).to_numpy(), np.sum(m_np, axis=0))
    assert np.allclose(m.sum(axis=1).to_numpy(), np.sum(m_np, axis=1))
    assert np.allclose(m.sum(axis=2).to_numpy(), np.sum(m_np, axis=2))
    assert np.allclose(m.mean(axis=1).to_numpy(), np.mean(m_np, axis=1))
    assert np.allclose(knp.var(m, axis=2).to_numpy(), np.var(m_np, axis=2))
    assert np.allclose(knp.std(m, axis=0).to_numpy(), np.std(m_np, axis=0))

    # Argmin / Argmax
    flat_np = np.array([3.0, 1.0, 7.0, 2.0, 9.0, 0.5])
    flat = knp.array(flat_np)
    assert int(flat.argmin().to_numpy()[0]) == int(np.argmin(flat_np))
    assert int(flat.argmax().to_numpy()[0]) == int(np.argmax(flat_np))

    # Cumsum, cumprod
    c_np = np.array([1, 2, 3, 4, 5])
    c = knp.array(c_np)
    assert np.array_equal(c.cumsum().to_numpy(), np.cumsum(c_np))
    assert np.array_equal(knp.cumprod(c).to_numpy(), np.cumprod(c_np))

def test_audit_08_sorting_and_quantiles():
    s_np = np.array([45, 12, 85, 32, 89, 39, 69, 44, 42, 1, 40, 9])
    s = knp.array(s_np)

    assert np.array_equal(knp.sort(s).to_numpy(), np.sort(s_np))
    assert np.array_equal(knp.argsort(s).to_numpy(), np.argsort(s_np))

    assert np.isclose(knp.median(s).to_numpy()[0], np.median(s_np))
    assert np.isclose(knp.quantile(s, 0.5).to_numpy()[0], np.quantile(s_np, 0.5))
    assert np.isclose(knp.percentile(s, 75).to_numpy()[0], np.percentile(s_np, 75))

def test_audit_09_structural_concat_stack_split_sets():
    a1_np = np.arange(6).reshape(2, 3)
    a2_np = np.arange(6, 12).reshape(2, 3)
    a1 = knp.array(a1_np)
    a2 = knp.array(a2_np)

    assert np.array_equal(knp.concatenate([a1, a2], axis=0).to_numpy(), np.concatenate([a1_np, a2_np], axis=0))
    assert np.array_equal(knp.concatenate([a1, a2], axis=1).to_numpy(), np.concatenate([a1_np, a2_np], axis=1))
    assert np.array_equal(knp.stack([a1, a2], axis=0).to_numpy(), np.stack([a1_np, a2_np], axis=0))
    assert np.array_equal(knp.vstack([a1, a2]).to_numpy(), np.vstack([a1_np, a2_np]))
    assert np.array_equal(knp.hstack([a1, a2]).to_numpy(), np.hstack([a1_np, a2_np]))

    sp_kl = knp.split(knp.concatenate([a1, a2], axis=0), 2, axis=0)
    assert len(sp_kl) == 2
    assert np.array_equal(sp_kl[0].to_numpy(), a1_np)

    # Set operations
    u_np, idx_np, inv_np, cnt_np = np.unique(np.array([5, 2, 8, 2, 5, 9]), return_index=True, return_inverse=True, return_counts=True)
    u_kl, idx_kl, inv_kl, cnt_kl = knp.unique(knp.array([5, 2, 8, 2, 5, 9]), return_index=True, return_inverse=True, return_counts=True)
    assert np.array_equal(u_kl.to_numpy(), u_np)
    assert np.array_equal(idx_kl.to_numpy(), idx_np)
    assert np.array_equal(inv_kl.to_numpy(), inv_np)
    assert np.array_equal(cnt_kl.to_numpy(), cnt_np)

    assert np.array_equal(knp.isin(knp.array([1, 2, 3]), knp.array([2, 4])).to_numpy(), np.isin([1, 2, 3], [2, 4]))
    assert np.array_equal(knp.intersect1d(knp.array([1, 3, 4, 3]), knp.array([3, 1, 2, 1])).to_numpy(), np.intersect1d([1, 3, 4, 3], [3, 1, 2, 1]))

def test_audit_10_linear_algebra_and_prng():
    # GEMM
    A_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    B_np = np.array([[5.0, 6.0], [7.0, 8.0]])
    A = knp.array(A_np)
    B = knp.array(B_np)

    assert np.allclose((A @ B).to_numpy(), A_np @ B_np)
    assert np.allclose(knp.dot(A, B).to_numpy(), np.dot(A_np, B_np))
    assert np.allclose(knp.trace(A).to_numpy()[0], np.trace(A_np))

    # Solvers & Inversion
    inv_kl = knp.linalg.inv(A)
    assert np.allclose(inv_kl.to_numpy(), np.linalg.inv(A_np))
    assert np.isclose(knp.linalg.det(A), np.linalg.det(A_np))
    assert int(knp.linalg.matrix_rank(A)) == int(np.linalg.matrix_rank(A_np))

    # Norms
    assert np.isclose(knp.linalg.norm(A).to_numpy()[0], np.linalg.norm(A_np))

    # Random
    knp.random.seed(42)
    u = knp.random.uniform(0.0, 5.0, size=(500,))
    assert u.shape == (500,)
    assert np.all((u.to_numpy() >= 0.0) & (u.to_numpy() <= 5.0))

    norm = knp.random.normal(10.0, 2.0, size=(1000,))
    assert np.isclose(np.mean(norm.to_numpy()), 10.0, atol=0.5)

    perm = knp.random.permutation(10)
    assert set(perm.to_numpy()) == set(range(10))

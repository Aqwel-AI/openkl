"""Numerical reconstruction contracts for every compiled LAPACK backend."""
import numpy as np
import pytest
import openkl
from openkl.numpy import linalg

pytestmark = pytest.mark.skipif(
    not getattr(openkl._openkl, "linalg_has_lapack", lambda: False)(),
    reason="LAPACK is not compiled in",
)


def numpy(value):
    return value.to_numpy()


def test_cholesky_eigen_and_solve():
    a = np.array([[6., 2., 1.], [2., 5., -1.], [1., -1., 4.]])
    lower = numpy(linalg.cholesky(a))
    np.testing.assert_allclose(lower @ lower.T, a, atol=1e-12)
    upper = numpy(linalg.cholesky(a, upper=True))
    np.testing.assert_allclose(upper.T @ upper, a, atol=1e-12)
    w, v = map(numpy, linalg.eigh(a))
    np.testing.assert_allclose(a @ v, v * w, atol=1e-12)
    b = np.array([[1., 2.], [3., 4.], [5., 6.]])
    np.testing.assert_allclose(a @ numpy(linalg.solve(a, b)), b, atol=1e-12)


def test_lu_inverse_and_determinant():
    a = np.array([[0., 2., 3.], [4., 5., 6.], [7., 8., 10.]])
    p, lower, upper = map(numpy, linalg.lu(a))
    np.testing.assert_allclose(p @ a, lower @ upper, atol=1e-12)
    np.testing.assert_allclose(numpy(linalg.inv(a)) @ a, np.eye(3), atol=1e-12)
    assert linalg.det(a) == pytest.approx(np.linalg.det(a))


@pytest.mark.parametrize("shape", [(5, 3), (3, 5), (3, 3)])
def test_svd_qr_and_pseudoinverse(shape):
    a = np.random.default_rng(782).normal(size=shape)
    u, s, vh = map(numpy, linalg.svd(a, full_matrices=False))
    np.testing.assert_allclose((u * s) @ vh, a, atol=1e-12)
    np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), atol=1e-12)
    q, r = map(numpy, linalg.qr(a))
    np.testing.assert_allclose(q @ r, a, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)
    np.testing.assert_allclose(a @ numpy(linalg.pinv(a)) @ a, a, atol=1e-12)


def test_invalid_and_unsupported_inputs_fail_explicitly():
    with pytest.raises(RuntimeError):
        linalg.inv(np.array([[1., 2.], [2., 4.]]))
    with pytest.raises(RuntimeError):
        linalg.cholesky(np.array([[1., 2.], [2., 1.]]))
    with pytest.raises(ValueError, match="nonsymmetric"):
        linalg.eig(np.array([[1., 3.], [0., 2.]]))
    with pytest.raises(ValueError, match="2D square"):
        linalg.cholesky(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="right-hand side"):
        linalg.solve(np.eye(2), np.array(1.))
    for operation in (linalg.lu, linalg.svd, linalg.qr):
        with pytest.raises(ValueError, match="positive LAPACK"):
            operation(np.empty((0, 2)))


def test_tall_complete_qr_uses_its_own_workspace():
    a = np.random.default_rng(621).normal(size=(100, 2))
    q, r = map(numpy, linalg.qr(a, mode="complete"))
    assert q.shape == (100, 100)
    np.testing.assert_allclose(q @ r, a, atol=1e-12)
    np.testing.assert_allclose(q.T @ q, np.eye(100), atol=1e-12)

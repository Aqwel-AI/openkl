import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.sparse import (
    csr_matrix,
    csc_matrix,
    coo_matrix,
    bsr_matrix,
    eye,
    diags,
    spmv,
    spmm,
    spgemm,
    cg,
    bicgstab,
    laplacian,
    gcn_norm,
    from_edges,
    to_torch_sparse,
    from_torch_sparse,
    to_scipy_sparse,
    from_scipy_sparse,
)


def test_phase236_sparse_compressed_formats():
    """Phase 236: Sparse Compressed Formats (CSR, CSC, COO, BSR)."""
    np_dense = np.array([
        [5.0, 0.0, 2.0, 0.0],
        [0.0, 8.0, 0.0, 0.0],
        [3.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 9.0],
    ], dtype=np.float64)

    # 1. CSR Matrix
    csr = csr_matrix(np_dense)
    assert csr.shape == (4, 4)
    assert csr.nnz == 6
    np.testing.assert_allclose(csr.to_numpy(), np_dense)

    # 2. COO Matrix
    coo = csr.to_coo()
    assert coo.shape == (4, 4)
    assert coo.nnz == 6
    np.testing.assert_allclose(coo.to_numpy(), np_dense)

    # Reconstruct CSR from COO
    csr_from_coo = coo.to_csr()
    np.testing.assert_allclose(csr_from_coo.to_numpy(), np_dense)

    # 3. CSC Matrix
    csc = csr.to_csc()
    assert csc.shape == (4, 4)
    assert csc.nnz == 6
    np.testing.assert_allclose(csc.to_numpy(), np_dense)

    # 4. Transpose
    csr_t = csr.T
    assert csr_t.shape == (4, 4)
    np.testing.assert_allclose(csr_t.to_numpy(), np_dense.T)

    # 5. Row Slicing
    sliced = csr[1:3]
    assert sliced.shape == (2, 4)
    np.testing.assert_allclose(sliced.to_numpy(), np_dense[1:3])

    # 6. Linear Combinations
    added = csr + csr
    np.testing.assert_allclose(added.to_numpy(), 2.0 * np_dense)

    subbed = csr - csr
    np.testing.assert_allclose(subbed.to_numpy(), np.zeros((4, 4)))

    scaled = 3.5 * csr
    np.testing.assert_allclose(scaled.to_numpy(), 3.5 * np_dense)

    # 7. Eye and Diags
    id_mat = eye(4)
    np.testing.assert_allclose(id_mat.to_numpy(), np.eye(4))

    diag_mat = diags([1.0, 2.0, 3.0], offsets=0)
    np.testing.assert_allclose(diag_mat.to_numpy(), np.diag([1.0, 2.0, 3.0]))

    # 8. BSR Matrix
    bsr = csr.to_bsr(blocksize=(2, 2))
    assert bsr.blocksize == (2, 2)
    np.testing.assert_allclose(bsr.to_dense().to_numpy(), np_dense)


def test_phase237_spmv_spmm_bsr():
    """Phase 237: Hardware Sparse-Dense Matrix & Vector Multiply (SpMM, SpMV)."""
    np_A = np.array([
        [0.0, 2.0, 0.0, 1.0],
        [4.0, 0.0, 3.0, 0.0],
        [0.0, 5.0, 0.0, 0.0],
    ], dtype=np.float64)

    A = csr_matrix(np_A)

    # 1. SpMV: y = A @ x
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_expected = np_A @ x
    y = A.dot(x)
    np.testing.assert_allclose(y.to_numpy(), y_expected)

    y_spmv = spmv(A, x)
    np.testing.assert_allclose(y_spmv.to_numpy(), y_expected)

    # 2. SpMM: C = A @ B
    np_B = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ], dtype=np.float64)
    c_expected = np_A @ np_B
    C = A @ np_B
    np.testing.assert_allclose(C.to_numpy(), c_expected)

    C_func = spmm(A, np_B)
    np.testing.assert_allclose(C_func.to_numpy(), c_expected)

    # 3. Dense @ Sparse: np_B.T @ A.T
    dense_X = np.random.randn(2, 3)
    c_dense_sparse = dense_X @ A
    np.testing.assert_allclose(c_dense_sparse.to_numpy(), dense_X @ np_A)

    # 4. BSR SpMM
    np_sq = np.array([
        [1.0, 0.0, 2.0, 0.0],
        [0.0, 1.0, 0.0, 2.0],
        [3.0, 0.0, 4.0, 0.0],
        [0.0, 3.0, 0.0, 4.0],
    ], dtype=np.float64)
    A_bsr = csr_matrix(np_sq).to_bsr(blocksize=(2, 2))
    B_vec = np.random.randn(4, 2)
    bsr_out = A_bsr @ B_vec
    np.testing.assert_allclose(bsr_out.to_numpy(), np_sq @ B_vec)


def test_phase238_spgemm():
    """Phase 238: Sparse-Sparse SpGEMM & Sparse Addition."""
    np_A = np.array([
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
        [4.0, 0.0, 0.0],
    ], dtype=np.float64)

    np_B = np.array([
        [0.0, 0.0, 7.0],
        [5.0, 0.0, 0.0],
        [0.0, 6.0, 0.0],
    ], dtype=np.float64)

    A = csr_matrix(np_A)
    B = csr_matrix(np_B)

    # SpGEMM
    C = A @ B
    c_expected = np_A @ np_B
    assert C.nnz == 3
    np.testing.assert_allclose(C.to_numpy(), c_expected)

    C_spgemm = spgemm(A, B)
    np.testing.assert_allclose(C_spgemm.to_numpy(), c_expected)


def test_phase239_krylov_solvers():
    """Phase 239: Iterative Krylov Subspace Solvers (CG & BiCGSTAB)."""
    # 1D Tridiagonal Laplacian (symmetric positive-definite)
    n = 10
    diag_main = 2.0 * np.ones(n)
    diag_off = -1.0 * np.ones(n - 1)
    A_dense = np.diag(diag_main) + np.diag(diag_off, 1) + np.diag(diag_off, -1)
    A = csr_matrix(A_dense)
    b = np.ones(n, dtype=np.float64)

    # Conjugate Gradient without preconditioning
    x_cg, info_cg = cg(A, b, tol=1e-6)
    assert info_cg == 0
    np.testing.assert_allclose(A.dot(x_cg).to_numpy(), b, rtol=1e-4, atol=1e-5)

    # Conjugate Gradient with Jacobi preconditioning
    x_cg_jacobi, info_jacobi = cg(A, b, tol=1e-6, M="jacobi")
    assert info_jacobi == 0
    np.testing.assert_allclose(A.dot(x_cg_jacobi).to_numpy(), b, rtol=1e-4, atol=1e-5)

    # BiCGSTAB on non-symmetric matrix
    A_nonsym = A_dense.copy()
    A_nonsym[0, 3] = 0.5
    A_nonsym[2, 0] = -0.3
    A_ns = csr_matrix(A_nonsym)

    x_bicg, info_bicg = bicgstab(A_ns, b, tol=1e-6)
    assert info_bicg == 0
    np.testing.assert_allclose(A_ns.dot(x_bicg).to_numpy(), b, rtol=1e-4, atol=1e-5)


def test_phase240_graph_neural_algebra():
    """Phase 240: Graph Neural Network Algebra & GCNConv Layer."""
    # 1. Graph Laplacian on 4-node cycle
    src = [0, 1, 2, 3]
    dst = [1, 2, 3, 0]
    adj = from_edges(src, dst, symmetric=True)
    assert adj.shape == (4, 4)
    assert adj.nnz == 8

    # Unnormalized Laplacian: L = D - A. Row sums must be 0
    L = laplacian(adj, normed=False)
    L_dense = L.to_numpy()
    row_sums = np.sum(L_dense, axis=1)
    np.testing.assert_allclose(row_sums, np.zeros(4), atol=1e-8)

    # GCN normalized adjacency
    a_norm = gcn_norm(adj, add_self_loops=True)
    assert a_norm.nnz == 12
    a_dense = a_norm.to_numpy()
    np.testing.assert_allclose(np.diag(a_dense), np.full(4, 1.0 / 3.0), atol=1e-6)

    # 2. GCNConv Neural Network Layer in openkl.nn
    import openkl.nn as nn
    num_nodes = 4
    in_feat = 6
    out_feat = 3

    gcn = nn.GCNConv(in_features=in_feat, out_features=out_feat, bias=True)
    x = knp.array(np.random.randn(num_nodes, in_feat).astype(np.float32))

    out = gcn(x, adj)
    assert out.shape == (num_nodes, out_feat)
    assert not np.isnan(out.to_numpy()).any()


def test_sparse_torch_and_scipy_interop():
    """Zero-copy / Fast interop with PyTorch and SciPy sparse formats."""
    np_dense = np.array([
        [1.0, 0.0, 2.0],
        [0.0, 3.0, 0.0],
        [4.0, 0.0, 5.0],
    ], dtype=np.float64)
    csr = csr_matrix(np_dense)

    # SciPy Interop
    try:
        import scipy.sparse as sp
        sp_mat = to_scipy_sparse(csr)
        assert isinstance(sp_mat, sp.csr_matrix)
        np.testing.assert_allclose(sp_mat.toarray(), np_dense)

        csr_from_sp = from_scipy_sparse(sp_mat)
        np.testing.assert_allclose(csr_from_sp.to_numpy(), np_dense)
    except ImportError:
        pass

    # PyTorch Interop
    try:
        import torch
        t_sparse = to_torch_sparse(csr)
        assert t_sparse.is_sparse_csr
        np.testing.assert_allclose(t_sparse.to_dense().numpy(), np_dense)

        csr_from_torch = from_torch_sparse(t_sparse)
        np.testing.assert_allclose(csr_from_torch.to_numpy(), np_dense)
    except ImportError:
        pass


def test_openkl_numpy_sparse_namespace():
    """Verify knp.sparse and okl.sparse namespaces."""
    assert hasattr(knp, "sparse")
    assert hasattr(okl, "sparse")
    assert knp.sparse.csr_matrix is csr_matrix
    assert okl.sparse.csr_matrix is csr_matrix

    mat = knp.sparse.eye(5)
    assert mat.shape == (5, 5)
    assert mat.nnz == 5

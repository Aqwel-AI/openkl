import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp

def test_phase_121_matmul_gemm_and_dot():
    """
    Phase 121: Hardware BLAS / GEMM Integration (Apple MPS & Accelerate).
    Verify 2D @ 2D, 2D @ 1D, 1D @ 2D, 1D @ 1D (dot).
    """
    np.random.seed(42)
    A_np = np.random.randn(20, 30).astype(np.float64)
    B_np = np.random.randn(30, 15).astype(np.float64)

    A_kl = knp.array(A_np)
    B_kl = knp.array(B_np)

    # 2D @ 2D
    C_kl = A_kl @ B_kl
    C_np = A_np @ B_np
    assert np.allclose(C_kl.to_numpy(), C_np, atol=1e-8)
    assert np.allclose(knp.matmul(A_kl, B_kl).to_numpy(), C_np, atol=1e-8)
    assert np.allclose(A_kl.matmul(B_kl).to_numpy(), C_np, atol=1e-8)

    # 2D @ 1D
    v_np = np.random.randn(30).astype(np.float64)
    v_kl = knp.array(v_np)
    Cv_kl = A_kl @ v_kl
    Cv_np = A_np @ v_np
    assert np.allclose(Cv_kl.to_numpy(), Cv_np, atol=1e-8)

    # 1D @ 2D
    u_np = np.random.randn(20).astype(np.float64)
    u_kl = knp.array(u_np)
    uB_kl = u_kl @ A_kl
    uB_np = u_np @ A_np
    assert np.allclose(uB_kl.to_numpy(), uB_np, atol=1e-8)

    # 1D @ 1D (Dot product)
    dot_kl = knp.dot(v_kl, v_kl)
    dot_np = np.dot(v_np, v_np)
    assert np.isclose(dot_kl.to_numpy().item(), dot_np, atol=1e-8)

    # Float32 GEMM
    A32_np = A_np.astype(np.float32)
    B32_np = B_np.astype(np.float32)
    A32_kl = knp.array(A32_np)
    B32_kl = knp.array(B32_np)
    assert np.allclose((A32_kl @ B32_kl).to_numpy(), A32_np @ B32_np, atol=1e-5)

def test_phase_122_batched_matrix_multiplication():
    """
    Phase 122: Batch Matrix Multiplication (bmm) & Higher-Order Contractions.
    Verify (B, M, K) @ (B, K, N) and broadcasted batches.
    """
    np.random.seed(42)
    # 3D batches: (8, 5, 4) @ (8, 4, 6) -> (8, 5, 6)
    A_np = np.random.randn(8, 5, 4).astype(np.float64)
    B_np = np.random.randn(8, 4, 6).astype(np.float64)

    A_kl = knp.array(A_np)
    B_kl = knp.array(B_np)

    C_kl = A_kl @ B_kl
    C_np = A_np @ B_np
    assert C_kl.shape == (8, 5, 6)
    assert np.allclose(C_kl.to_numpy(), C_np, atol=1e-8)
    assert np.allclose(knp.linalg.bmm(A_kl, B_kl).to_numpy(), C_np, atol=1e-8)

    # 4D batches: (2, 4, 3, 5) @ (2, 4, 5, 2) -> (2, 4, 3, 2)
    A4_np = np.random.randn(2, 4, 3, 5).astype(np.float64)
    B4_np = np.random.randn(2, 4, 5, 2).astype(np.float64)
    A4_kl = knp.array(A4_np)
    B4_kl = knp.array(B4_np)
    assert np.allclose((A4_kl @ B4_kl).to_numpy(), A4_np @ B4_np, atol=1e-8)

def test_phase_123_cholesky_and_lu():
    """
    Phase 123: Cholesky & LU Decomposition.
    """
    np.random.seed(42)
    # Generate positive definite matrix A = B @ B.T + n * I
    M = np.random.randn(6, 6)
    SPD_np = M @ M.T + 6 * np.eye(6)
    SPD_kl = knp.array(SPD_np)

    # Cholesky: A = L @ L.T
    L_kl = knp.linalg.cholesky(SPD_kl, upper=False)
    L_np = np.linalg.cholesky(SPD_np)
    assert np.allclose(L_kl.to_numpy(), L_np, atol=1e-8)
    # Verify reconstruction
    rec = L_kl @ L_kl.T
    assert np.allclose(rec.to_numpy(), SPD_np, atol=1e-8)

    # LU Decomposition: P @ A = L @ U
    A_lu_np = np.random.randn(5, 5).astype(np.float64)
    A_lu_kl = knp.array(A_lu_np)
    P_kl, L_lu, U_lu = knp.linalg.lu(A_lu_kl)

    # Verify P @ A == L @ U
    left = P_kl @ A_lu_kl
    right = L_lu @ U_lu
    assert np.allclose(left.to_numpy(), right.to_numpy(), atol=1e-8)

def test_phase_124_svd():
    """
    Phase 124: Singular Value Decomposition (SVD).
    Verify A = U @ diag(S) @ Vh
    """
    np.random.seed(42)
    A_np = np.random.randn(7, 5).astype(np.float64)
    A_kl = knp.array(A_np)

    U_kl, S_kl, Vh_kl = knp.linalg.svd(A_kl, full_matrices=False)
    U_np, S_np, Vh_np = np.linalg.svd(A_np, full_matrices=False)

    # Singular values must match exactly
    assert np.allclose(S_kl.to_numpy(), S_np, atol=1e-8)

    # Verify reconstruction: A == U @ diag(S) @ Vh
    S_diag = np.diag(S_kl.to_numpy())
    A_rec = U_kl.to_numpy() @ S_diag @ Vh_kl.to_numpy()
    assert np.allclose(A_rec, A_np, atol=1e-8)

    # Singular values only
    S_only = knp.linalg.svd(A_kl, compute_uv=False)
    assert np.allclose(S_only.to_numpy(), S_np, atol=1e-8)

def test_phase_125_qr():
    """
    Phase 125: QR Factorization.
    Verify A = Q @ R and Q.T @ Q = I
    """
    np.random.seed(42)
    A_np = np.random.randn(8, 4).astype(np.float64)
    A_kl = knp.array(A_np)

    Q_kl, R_kl = knp.linalg.qr(A_kl, mode="reduced")
    assert Q_kl.shape == (8, 4)
    assert R_kl.shape == (4, 4)

    # Verify orthogonality: Q.T @ Q == I
    Qt_Q = Q_kl.T @ Q_kl
    assert np.allclose(Qt_Q.to_numpy(), np.eye(4), atol=1e-7)

    # Verify reconstruction: A == Q @ R
    rec = Q_kl @ R_kl
    assert np.allclose(rec.to_numpy(), A_np, atol=1e-7)

def test_phase_126_eigenvalues_and_vectors():
    """
    Phase 126: Eigenvalue & Eigenvector Solvers (eigh).
    Verify A @ v == w * v
    """
    np.random.seed(42)
    M = np.random.randn(5, 5)
    Sym_np = (M + M.T) / 2.0
    Sym_kl = knp.array(Sym_np)

    w_kl, v_kl = knp.linalg.eigh(Sym_kl)
    w_np, v_np = np.linalg.eigh(Sym_np)

    # Eigenvalues must match
    assert np.allclose(w_kl.to_numpy(), w_np, atol=1e-8)

    # Verify Av = lambda v for each eigenpair
    A_mat = Sym_kl.to_numpy()
    W_vals = w_kl.to_numpy()
    V_vecs = v_kl.to_numpy()
    for i in range(5):
        vi = V_vecs[:, i]
        wi = W_vals[i]
        assert np.allclose(A_mat @ vi, wi * vi, atol=1e-7)

def test_phase_127_matrix_inversion_pinv_det():
    """
    Phase 127: Matrix Inversion, Pseudo-Inverse, Determinant, Rank & Cond.
    """
    np.random.seed(42)
    A_np = np.array([[4.0, 7.0], [2.0, 6.0]], dtype=np.float64)
    A_kl = knp.array(A_np)

    # Inversion: A @ A_inv == I
    A_inv_kl = knp.linalg.inv(A_kl)
    assert np.allclose(A_inv_kl.to_numpy(), np.linalg.inv(A_np), atol=1e-8)
    assert np.allclose((A_kl @ A_inv_kl).to_numpy(), np.eye(2), atol=1e-8)

    # Determinant
    det_kl = knp.linalg.det(A_kl)
    assert np.isclose(det_kl, np.linalg.det(A_np), atol=1e-8)

    # Rank
    rank_kl = knp.linalg.matrix_rank(A_kl)
    assert rank_kl == np.linalg.matrix_rank(A_np)

    # Pseudo-inverse of rectangular matrix
    Rect_np = np.random.randn(6, 4).astype(np.float64)
    Rect_kl = knp.array(Rect_np)
    pinv_kl = knp.linalg.pinv(Rect_kl)
    pinv_np = np.linalg.pinv(Rect_np)
    assert np.allclose(pinv_kl.to_numpy(), pinv_np, atol=1e-7)

    # Condition number
    cond_kl = knp.linalg.cond(A_kl)
    cond_np = np.linalg.cond(A_np)
    assert np.isclose(cond_kl, cond_np, atol=1e-7)

def test_phase_128_linear_solvers_and_lstsq():
    """
    Phase 128: Linear System Solvers & Least Squares (solve, lstsq).
    """
    np.random.seed(42)
    # Square system: A x = b
    A_np = np.random.randn(5, 5).astype(np.float64)
    b_np = np.random.randn(5).astype(np.float64)
    A_kl = knp.array(A_np)
    b_kl = knp.array(b_np)

    x_kl = knp.linalg.solve(A_kl, b_kl)
    x_np = np.linalg.solve(A_np, b_np)
    assert np.allclose(x_kl.to_numpy(), x_np, atol=1e-8)

    # Least squares: overdetermined system (8 equations, 3 unknowns)
    A_over = np.random.randn(8, 3).astype(np.float64)
    b_over = np.random.randn(8).astype(np.float64)
    A_okl = knp.array(A_over)
    b_okl = knp.array(b_over)

    x_lsq_kl, res_kl, rank_kl, s_kl = knp.linalg.lstsq(A_okl, b_okl)
    x_lsq_np, res_np, rank_np, s_np = np.linalg.lstsq(A_over, b_over, rcond=None)
    assert np.allclose(x_lsq_kl.to_numpy(), x_lsq_np, atol=1e-7)

def test_phase_129_einsum_and_trace():
    """
    Phase 129: Einstein Summation Convention & Matrix Trace.
    """
    np.random.seed(42)
    a = np.random.randn(4, 5)
    b = np.random.randn(5, 3)
    ka = knp.array(a)
    kb = knp.array(b)

    # 'ij,jk->ik'
    assert np.allclose(knp.einsum("ij,jk->ik", ka, kb).to_numpy(), np.einsum("ij,jk->ik", a, b))

    # 'i,j->ij' (outer)
    u = np.array([1.0, 2.0, 3.0])
    v = np.array([4.0, 5.0])
    assert np.allclose(knp.einsum("i,j->ij", knp.array(u), knp.array(v)).to_numpy(), np.einsum("i,j->ij", u, v))

    # 'i,i->' (inner)
    assert np.isclose(knp.einsum("i,i->", knp.array(u), knp.array(u)).to_numpy().item(), np.einsum("i,i->", u, u))

    # Trace: 'ii->' and knp.trace
    sq = np.array([[1.0, 2.0], [3.0, 4.0]])
    ksq = knp.array(sq)
    assert np.isclose(knp.trace(ksq).to_numpy().item(), np.trace(sq))
    assert np.isclose(knp.einsum("ii->", ksq).to_numpy().item(), np.trace(sq))

def test_phase_130_norms():
    """
    Phase 130: Vector & Matrix Norms (linalg.norm).
    """
    # Vector norms
    v_np = np.array([3.0, -4.0, 0.0])
    v_kl = knp.array(v_np)

    assert np.isclose(knp.linalg.norm(v_kl, ord=2).to_numpy().item(), np.linalg.norm(v_np, ord=2))
    assert np.isclose(knp.linalg.norm(v_kl, ord=1).to_numpy().item(), np.linalg.norm(v_np, ord=1))
    assert np.isclose(knp.linalg.norm(v_kl, ord=np.inf).to_numpy().item(), np.linalg.norm(v_np, ord=np.inf))

    # Matrix Frobenius norm
    M_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    M_kl = knp.array(M_np)
    assert np.isclose(knp.linalg.norm(M_kl).to_numpy().item(), np.linalg.norm(M_np))

    # Norm along axis
    assert np.allclose(knp.linalg.norm(M_kl, axis=0).to_numpy(), np.linalg.norm(M_np, axis=0))
    assert np.allclose(knp.linalg.norm(M_kl, axis=1).to_numpy(), np.linalg.norm(M_np, axis=1))

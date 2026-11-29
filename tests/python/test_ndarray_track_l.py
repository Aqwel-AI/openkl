import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.mamba import (
    ScanOp,
    DiscretizeMethod,
    parallel_prefix_scan,
    parallel_associative_recurrence,
    discretize_A,
    discretize_B,
    selective_scan,
    selective_state_update,
    causal_conv1d,
    causal_conv1d_update,
    MambaConfig,
    MambaBlockState,
    MambaBlock
)
from openkl.nn import MambaBlock as NNMambaBlock


def test_phase_261_parallel_prefix_scan_and_recurrence():
    x_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    x = knp.array(x_np, dtype="float32")

    # Inclusive and exclusive sum scan
    sum_inc = parallel_prefix_scan(x, axis=-1, op="sum", exclusive=False)
    sum_exc = parallel_prefix_scan(x, axis=-1, op="sum", exclusive=True)

    np.testing.assert_allclose(sum_inc.to_numpy(), np.cumsum(x_np), atol=1e-5)
    np.testing.assert_allclose(sum_exc.to_numpy(), np.array([0.0, 1.0, 3.0, 6.0, 10.0]), atol=1e-5)

    # Prefix product scan
    prod_inc = parallel_prefix_scan(x, axis=-1, op="prod", exclusive=False)
    np.testing.assert_allclose(prod_inc.to_numpy(), np.cumprod(x_np), atol=1e-5)

    # Prefix min and max scan
    min_inc = parallel_prefix_scan(x, axis=-1, op="min", exclusive=False)
    max_inc = parallel_prefix_scan(x, axis=-1, op="max", exclusive=False)
    np.testing.assert_allclose(min_inc.to_numpy(), np.minimum.accumulate(x_np), atol=1e-5)
    np.testing.assert_allclose(max_inc.to_numpy(), np.maximum.accumulate(x_np), atol=1e-5)

    # First-order recurrence: h_t = a_t * h_{t-1} + b_t
    a_np = np.array([[[0.5, 0.5, 0.5]]], dtype=np.float32)
    b_np = np.array([[[1.0, 1.0, 1.0]]], dtype=np.float32)
    a = knp.array(a_np, dtype="float32")
    b = knp.array(b_np, dtype="float32")

    rec = parallel_associative_recurrence(a, b, axis=-1)
    # Expected: [1.0, 1.5, 1.75]
    np.testing.assert_allclose(rec.to_numpy(), np.array([[[1.0, 1.5, 1.75]]]), atol=1e-5)


def test_phase_262_state_space_discretization():
    B, D, L, N = 1, 2, 4, 3
    dt_np = np.full((B, D, L), 0.1, dtype=np.float32)
    A_np = np.array([[-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0]], dtype=np.float32)
    B_mat_np = np.ones((B, N, L), dtype=np.float32)

    dt = knp.array(dt_np, dtype="float32")
    A = knp.array(A_np, dtype="float32")
    B_mat = knp.array(B_mat_np, dtype="float32")

    # ZOH: A_bar = exp(dt * A)
    A_bar_zoh = discretize_A(dt, A, method="zoh")
    assert A_bar_zoh.shape == (B, D, L, N)
    expected_az = np.exp(dt_np[:, :, :, None] * A_np[None, :, None, :])
    np.testing.assert_allclose(A_bar_zoh.to_numpy(), expected_az, atol=1e-5)

    # Bilinear: A_bar = (1 + 0.5 * dt * A) / (1 - 0.5 * dt * A)
    A_bar_bil = discretize_A(dt, A, method="bilinear")
    expected_ab = (1.0 + 0.5 * dt_np[:, :, :, None] * A_np[None, :, None, :]) / (
        1.0 - 0.5 * dt_np[:, :, :, None] * A_np[None, :, None, :]
    )
    np.testing.assert_allclose(A_bar_bil.to_numpy(), expected_ab, atol=1e-5)

    # Discretize B
    B_bar = discretize_B(dt, A, B_mat)
    assert B_bar.shape == (B, D, L, N)


def test_phase_263_hardware_fused_selective_scan():
    B, D, L, N = 2, 4, 8, 16
    u_np = np.full((B, D, L), 0.5, dtype=np.float32)
    dt_np = np.full((B, D, L), 0.1, dtype=np.float32)
    A_np = np.full((D, N), -1.0, dtype=np.float32)
    B_np = np.full((B, N, L), 0.2, dtype=np.float32)
    C_np = np.full((B, N, L), 0.3, dtype=np.float32)
    D_np = np.full((D,), 0.1, dtype=np.float32)
    z_np = np.full((B, D, L), 1.0, dtype=np.float32)

    u = knp.array(u_np, dtype="float32")
    dt = knp.array(dt_np, dtype="float32")
    A = knp.array(A_np, dtype="float32")
    B_mat = knp.array(B_np, dtype="float32")
    C_mat = knp.array(C_np, dtype="float32")
    D_vec = knp.array(D_np, dtype="float32")
    z = knp.array(z_np, dtype="float32")

    # Sequence selective scan
    scan_out = selective_scan(u, dt, A, B_mat, C_mat, D=D_vec, z=z, delta_softplus=False)
    assert scan_out.shape == (B, D, L)
    scan_np = scan_out.to_numpy()
    assert np.all(scan_np > 0.0)

    # Single-step autoregressive decode equivalence
    state = knp.zeros((B, D, N), dtype="float32")
    u0 = knp.array(u_np[:, :, 0], dtype="float32")
    dt0 = knp.array(dt_np[:, :, 0], dtype="float32")
    b0 = knp.array(B_np[:, :, 0], dtype="float32")
    c0 = knp.array(C_np[:, :, 0], dtype="float32")
    z0 = knp.array(z_np[:, :, 0], dtype="float32")

    step_out = selective_state_update(state, u0, dt0, A, b0, c0, D=D_vec, z_t=z0, delta_softplus=False)
    assert step_out.shape == (B, D)
    np.testing.assert_allclose(step_out.to_numpy(), scan_np[:, :, 0], atol=1e-4)


def test_phase_264_causal_1d_convolution_and_state():
    B, D, L, K = 2, 4, 10, 3
    x_np = np.random.randn(B, D, L).astype(np.float32)
    w_np = np.random.randn(D, 1, K).astype(np.float32)
    b_np = np.random.randn(D).astype(np.float32)

    x = knp.array(x_np, dtype="float32")
    w = knp.array(w_np, dtype="float32")
    b = knp.array(b_np, dtype="float32")

    # Sequence forward pass
    conv_out = causal_conv1d(x, w, bias=b, activation="silu")
    assert conv_out.shape == (B, D, L)
    seq_np = conv_out.to_numpy()

    # Autoregressive sequential step decode
    conv_state = knp.zeros((B, D, K - 1), dtype="float32")
    for t in range(L):
        xt = knp.array(x_np[:, :, t], dtype="float32")
        yt = causal_conv1d_update(xt, conv_state, w, bias=b, activation="silu")
        assert yt.shape == (B, D)
        np.testing.assert_allclose(yt.to_numpy(), seq_np[:, :, t], atol=1e-4)


def test_phase_265_mamba_block_and_autoregressive_inference():
    B, L, d_model = 2, 6, 16
    d_state = 8
    d_conv = 4
    expand = 2

    # Verify NN module alias
    assert NNMambaBlock is MambaBlock

    block = MambaBlock(
        d_model=d_model,
        d_state=d_state,
        d_conv=d_conv,
        expand=expand,
        bias=False,
        conv_bias=True
    )

    # Test parameter collection
    params = block.parameters()
    assert len(params) > 0

    x_np = np.random.randn(B, L, d_model).astype(np.float32)
    x = knp.array(x_np, dtype="float32")

    # Full sequence forward pass
    out = block(x)
    assert out.shape == (B, L, d_model)
    out_np = out.to_numpy()

    # Step-by-step autoregressive inference
    cache = block.allocate_inference_cache(batch_size=B)
    assert cache.conv_state.shape == (B, block.d_inner, d_conv - 1)
    assert cache.ssm_state.shape == (B, block.d_inner, d_state)

    step_outputs = []
    for t in range(L):
        xt = knp.array(x_np[:, t, :], dtype="float32")
        yt = block.step(xt, cache)
        assert yt.shape == (B, d_model)
        step_outputs.append(yt.to_numpy())

    step_all = np.stack(step_outputs, axis=1)  # [B, L, d_model]
    np.testing.assert_allclose(step_all, out_np, atol=1e-4)

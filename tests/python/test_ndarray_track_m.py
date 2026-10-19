import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.nn as nn
from openkl.diffusion import (
    ODESolverMethod,
    ot_interpolate,
    ot_interpolate_batched,
    ot_target_velocity,
    flow_step_euler,
    flow_step_midpoint,
    flow_step_heun,
    flow_step_rk4,
    flow_integrate,
    ScheduleType,
    DiffusionSchedule,
    make_linear_schedule,
    make_cosine_schedule,
    make_sigmoid_schedule,
    make_scaled_linear_schedule,
    q_sample,
    q_sample_batched,
    ddpm_step,
    ddim_step,
    apply_cfg,
    adaln_modulate,
    adaln_scale_shift,
    gated_residual,
    spatial_cross_attention,
    spatial_self_attention,
    patchify_2d,
    unpatchify_2d,
    patchify_3d,
    unpatchify_3d,
    patch_embed,
    DiffusionPipelineConfig,
    FlowMatchingSampler,
    DiffusionSampler,
    DiffusionPipeline,
)


def test_phase_266_ot_interpolants_and_target_velocity():
    x0_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    x1_np = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    x0 = knp.array(x0_np, dtype="float32")
    x1 = knp.array(x1_np, dtype="float32")

    # t = 0 -> x0
    xt0 = ot_interpolate(x0, x1, 0.0)
    np.testing.assert_allclose(xt0.to_numpy(), x0_np, atol=1e-5)

    # t = 1 -> x1
    xt1 = ot_interpolate(x0, x1, 1.0)
    np.testing.assert_allclose(xt1.to_numpy(), x1_np, atol=1e-5)

    # t = 0.5 -> 0.5*(x0 + x1)
    xt_mid = ot_interpolate(x0, x1, 0.5)
    np.testing.assert_allclose(xt_mid.to_numpy(), 0.5 * (x0_np + x1_np), atol=1e-5)

    # Target velocity: v = x1 - x0
    v = ot_target_velocity(x0, x1)
    np.testing.assert_allclose(v.to_numpy(), x1_np - x0_np, atol=1e-5)

    # Batched OT interpolation
    t_batched = knp.array([0.0, 1.0], dtype="float32")
    xt_b = ot_interpolate_batched(x0, x1, t_batched)
    expected_b = np.vstack([x0_np[0:1], x1_np[1:2]])
    np.testing.assert_allclose(xt_b.to_numpy(), expected_b, atol=1e-5)


def test_phase_266_flow_ode_solvers_and_integration():
    x_init_np = np.ones((2, 3), dtype=np.float32) * 2.0
    x_init = knp.array(x_init_np, dtype="float32")

    # Linear constant velocity ODE: dx/dt = 3.0 => x(t) = x(0) + 3*t
    v_const = knp.array(np.full((2, 3), 3.0, dtype=np.float32))

    # Single-step Euler
    x_next_euler = flow_step_euler(x_init, v_const, 0.1)
    np.testing.assert_allclose(x_next_euler.to_numpy(), x_init_np + 0.3, atol=1e-5)

    # Decay ODE: dx/dt = -x => exact solution x(t) = x(0) * exp(-t)
    def decay_model(x: knp.NDArray, t: float):
        return x * (-1.0)

    # Single step Midpoint, Heun, RK4
    dt = 0.1
    x_mid = flow_step_midpoint(x_init, 0.0, dt, decay_model)
    x_heun = flow_step_heun(x_init, 0.0, dt, decay_model)
    x_rk4 = flow_step_rk4(x_init, 0.0, dt, decay_model)

    exact_step = x_init_np * np.exp(-dt)
    # RK4 should be extremely accurate for step of 0.1
    np.testing.assert_allclose(x_rk4.to_numpy(), exact_step, atol=1e-4)

    # Full trajectory flow_integrate from t=0 to t=1 with 20 steps
    steps_tracked = []

    def progress_callback(step: int, t: float, latent: knp.NDArray):
        steps_tracked.append((step, t, latent.shape))

    x_final = flow_integrate(
        x_init,
        num_steps=20,
        model_fn=decay_model,
        method=ODESolverMethod.RK4,
        t_start=0.0,
        t_end=1.0,
        callback=progress_callback
    )
    exact_final = x_init_np * np.exp(-1.0)
    np.testing.assert_allclose(x_final.to_numpy(), exact_final, atol=1e-3)
    assert len(steps_tracked) == 21
    assert steps_tracked[0][0] == 0
    assert steps_tracked[-1][0] == 20


def test_phase_267_noise_schedules():
    T = 100
    # Linear schedule
    sched_lin = make_linear_schedule(num_timesteps=T, beta_start=1e-4, beta_end=0.02)
    assert sched_lin.num_timesteps == T
    betas_lin = sched_lin.betas.to_numpy()
    assert betas_lin[0] == pytest.approx(1e-4, abs=1e-5)
    assert betas_lin[-1] == pytest.approx(0.02, abs=1e-3)
    assert np.all(np.diff(betas_lin) >= 0)  # Monotonic increasing

    alphas_cumprod_lin = sched_lin.alphas_cumprod.to_numpy()
    assert alphas_cumprod_lin[0] > alphas_cumprod_lin[-1]
    assert np.all(np.diff(alphas_cumprod_lin) <= 0)  # Monotonic decreasing

    # Cosine schedule
    sched_cos = make_cosine_schedule(num_timesteps=T)
    alphas_cos = sched_cos.alphas_cumprod.to_numpy()
    assert alphas_cos[0] > 0.9
    assert alphas_cos[-1] < 0.1

    # Sigmoid schedule
    sched_sig = make_sigmoid_schedule(num_timesteps=T)
    assert sched_sig.num_timesteps == T

    # Scaled linear schedule
    sched_scaled = make_scaled_linear_schedule(num_timesteps=T)
    assert sched_scaled.num_timesteps == T
    assert sched_scaled.get_alpha_cumprod(0) == pytest.approx(alphas_cumprod_lin[0], abs=0.05)


def test_phase_267_forward_diffusion_and_reverse_steps():
    B, D = 2, 4
    x0_np = np.ones((B, D), dtype=np.float32) * 5.0
    noise_np = np.ones((B, D), dtype=np.float32) * 2.0
    x0 = knp.array(x0_np, dtype="float32")
    noise = knp.array(noise_np, dtype="float32")

    # q_sample: x_t = sqrt(alpha_bar) * x0 + sqrt(1 - alpha_bar) * noise
    alpha_bar = 0.64  # sqrt = 0.8, sqrt(1 - alpha_bar) = 0.6
    xt = q_sample(x0, noise, alpha_bar)
    expected_xt = 0.8 * 5.0 + 0.6 * 2.0
    np.testing.assert_allclose(xt.to_numpy(), np.full((B, D), expected_xt), atol=1e-5)

    # Batched q_sample
    alphas_b = knp.array([0.64, 0.36], dtype="float32")
    xt_b = q_sample_batched(x0, noise, alphas_b)
    # Row 0: 0.8 * 5 + 0.6 * 2 = 5.2
    # Row 1: 0.6 * 5 + 0.8 * 2 = 4.6
    np.testing.assert_allclose(xt_b.to_numpy()[0], np.full(D, 5.2), atol=1e-5)
    np.testing.assert_allclose(xt_b.to_numpy()[1], np.full(D, 4.6), atol=1e-5)

    # DDIM deterministic step (eta = 0.0)
    sched = make_linear_schedule(100)
    eps_pred = knp.array(noise_np, dtype="float32")
    ddim_out = ddim_step(xt, eps_pred, alpha_bar_t=0.64, alpha_bar_prev=0.81, eta=0.0)
    assert ddim_out.shape == (B, D)

    # DDPM stochastic step
    ddpm_out = ddpm_step(xt, eps_pred, t=50, sched=sched, noise=noise)
    assert ddpm_out.shape == (B, D)

    # Classifier-Free Guidance (CFG): out = eps_uncond + s * (eps_cond - eps_uncond)
    u_np = np.full((B, D), 1.0, dtype=np.float32)
    c_np = np.full((B, D), 3.0, dtype=np.float32)
    u = knp.array(u_np, dtype="float32")
    c = knp.array(c_np, dtype="float32")
    cfg_out = apply_cfg(u, c, guidance_scale=7.5)
    # 1.0 + 7.5 * (3.0 - 1.0) = 1.0 + 15.0 = 16.0
    np.testing.assert_allclose(cfg_out.to_numpy(), np.full((B, D), 16.0), atol=1e-5)


def test_phase_268_spatial_cross_attention_and_adaln():
    B, L_q, L_k, D = 2, 8, 4, 16
    num_heads = 4

    # Spatial cross-attention
    Q = knp.array(np.random.randn(B, L_q, D).astype(np.float32))
    K = knp.array(np.random.randn(B, L_k, D).astype(np.float32))
    V = knp.array(np.random.randn(B, L_k, D).astype(np.float32))

    attn_out = spatial_cross_attention(Q, K, V, num_heads=num_heads)
    assert attn_out.shape == (B, L_q, D)

    # Spatial self-attention
    self_out = spatial_self_attention(Q, num_heads=num_heads)
    assert self_out.shape == (B, L_q, D)

    # adaLN modulation: out = hat{x} * (1 + gamma) + beta
    # If gamma = 0, beta = 0, should match standard LayerNorm
    gamma_zero = knp.array(np.zeros((B, D), dtype=np.float32))
    beta_zero = knp.array(np.zeros((B, D), dtype=np.float32))
    mod_out = adaln_modulate(Q, gamma_zero, beta_zero)
    # Check that each token has mean approx 0 and std approx 1
    mod_np = mod_out.to_numpy()
    np.testing.assert_allclose(mod_np.mean(axis=-1), 0.0, atol=1e-4)
    np.testing.assert_allclose(mod_np.std(axis=-1), 1.0, atol=1e-3)

    # Gated residual: out = x + alpha * branch
    alpha_one = knp.array(np.ones((B, D), dtype=np.float32))
    res = gated_residual(Q, attn_out, alpha_one)
    np.testing.assert_allclose(res.to_numpy(), Q.to_numpy() + attn_out.to_numpy(), atol=1e-5)

    # Neural network modules: SpatialCrossAttention and DiTBlock
    cross_layer = nn.SpatialCrossAttention(embed_dim=D, num_heads=num_heads, context_dim=D)
    nn_attn_out = cross_layer(Q, context=K)
    assert nn_attn_out.shape == (B, L_q, D)

    dit_block = nn.DiTBlock(embed_dim=D, num_heads=num_heads)
    cond_vec = knp.array(np.random.randn(B, D).astype(np.float32))
    dit_out = dit_block(Q, cond_vec)
    assert dit_out.shape == (B, L_q, D)


def test_phase_269_patchify_and_unpatchify_roundtrip():
    # 2D Image Patchification and Unpatchification roundtrip (NCHW)
    B, C, H, W = 2, 3, 8, 8
    patch_h, patch_w = 2, 2
    img_np = np.arange(B * C * H * W, dtype=np.float32).reshape(B, C, H, W)
    img = knp.array(img_np, dtype="float32")

    patches = patchify_2d(img, patch_h=patch_h, patch_w=patch_w, channels_first=True)
    expected_N = (H // patch_h) * (W // patch_w)  # 4 * 4 = 16
    expected_D = C * patch_h * patch_w            # 3 * 2 * 2 = 12
    assert patches.shape == (B, expected_N, expected_D)

    recon_img = unpatchify_2d(patches, H=H, W=W, patch_h=patch_h, patch_w=patch_w, C=C, channels_first=True)
    assert recon_img.shape == (B, C, H, W)
    np.testing.assert_allclose(recon_img.to_numpy(), img_np, atol=1e-5)

    # 2D Image Patchification and Unpatchification roundtrip (NHWC)
    img_nhwc_np = np.arange(B * H * W * C, dtype=np.float32).reshape(B, H, W, C)
    img_nhwc = knp.array(img_nhwc_np, dtype="float32")

    patches_nhwc = patchify_2d(img_nhwc, patch_h=patch_h, patch_w=patch_w, channels_first=False)
    assert patches_nhwc.shape == (B, expected_N, expected_D)

    recon_nhwc = unpatchify_2d(patches_nhwc, H=H, W=W, patch_h=patch_h, patch_w=patch_w, C=C, channels_first=False)
    assert recon_nhwc.shape == (B, H, W, C)
    np.testing.assert_allclose(recon_nhwc.to_numpy(), img_nhwc_np, atol=1e-5)

    # 3D Video Tubelet Patchification and Unpatchification roundtrip
    T = 4
    pt, ph, pw = 2, 2, 2
    video_np = np.random.randn(B, C, T, H, W).astype(np.float32)
    video = knp.array(video_np, dtype="float32")

    tubelets = patchify_3d(video, pt=pt, ph=ph, pw=pw, channels_first=True)
    expected_N3 = (T // pt) * (H // ph) * (W // pw)  # 2 * 4 * 4 = 32
    expected_D3 = C * pt * ph * pw                   # 3 * 2 * 2 * 2 = 24
    assert tubelets.shape == (B, expected_N3, expected_D3)

    recon_video = unpatchify_3d(tubelets, T=T, H=H, W=W, pt=pt, ph=ph, pw=pw, C=C, channels_first=True)
    assert recon_video.shape == (B, C, T, H, W)
    np.testing.assert_allclose(recon_video.to_numpy(), video_np, atol=1e-5)

    # PatchEmbed module
    patch_embed_layer = nn.PatchEmbed(in_channels=C, embed_dim=32, patch_size=2)
    emb_tokens = patch_embed_layer(img)
    assert emb_tokens.shape == (B, expected_N, 32)


def test_phase_270_diffusion_pipeline_and_samplers():
    B, C, H, W = 1, 3, 8, 8
    config = DiffusionPipelineConfig(
        height=H,
        width=W,
        channels=C,
        patch_size=2,
        num_inference_steps=5,
        guidance_scale=1.5,
        scheduler_type="flow_matching",
        ode_method="midpoint"
    )

    # Model velocity function: predicts constant slight decay
    def dummy_velocity_fn(x: knp.NDArray, t: float, cond=None):
        return x * (-0.1)

    # 1. FlowMatchingSampler
    fm_sampler = FlowMatchingSampler(method=ODESolverMethod.Midpoint)
    x_init = knp.array(np.random.randn(B, C, H, W).astype(np.float32))
    fm_sampled = fm_sampler.sample(
        x_init=x_init,
        num_steps=5,
        velocity_fn=dummy_velocity_fn,
        guidance_scale=1.0
    )
    assert fm_sampled.shape == (B, C, H, W)

    # 2. DiffusionSampler DDIM and DDPM
    sched = make_linear_schedule(10)
    diff_sampler = DiffusionSampler()

    def dummy_eps_fn(x: knp.NDArray, t: int, cond=None):
        return x * 0.05

    ddim_sampled = diff_sampler.sample_ddim(
        x_init=x_init,
        timesteps=[9, 6, 3, 0],
        sched=sched,
        eps_fn=dummy_eps_fn,
        guidance_scale=1.0,
        eta=0.0
    )
    assert ddim_sampled.shape == (B, C, H, W)

    ddpm_sampled = diff_sampler.sample_ddpm(
        x_init=x_init,
        sched=sched,
        eps_fn=dummy_eps_fn,
        guidance_scale=1.0
    )
    assert ddpm_sampled.shape == (B, C, H, W)

    # 3. High-level DiffusionPipeline
    pipe = DiffusionPipeline(
        model_fn=dummy_velocity_fn,
        config=config
    )
    generated = pipe(batch_size=2, seed=42)
    assert generated.shape == (2, C, H, W)

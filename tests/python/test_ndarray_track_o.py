"""
Test Suite for OpenKL Track O: Reinforcement Learning from Human Feedback (RLHF), DPO & Alignment (Phases 276–280).

Validates:
- Phase 276: Sequence Log-Likelihood & Logit Cross-Entropy with Masking
- Phase 277: Direct Preference Optimization (DPO) Loss & Reward Margins
- Phase 278: Generalized Advantage Estimation (GAE-lambda)
- Phase 279: Proximal Policy Optimization (PPO) Clipped Surrogate Loss & KL Divergence
- Phase 280: RLHF Pipeline Coordinator & Trainer Engine
"""

import pytest
import numpy as np
import openkl as okl
from openkl.ndarray import NDArray
import openkl.numpy as knp
import openkl.rlhf as rlhf


# ============================================================================
# Phase 276: Sequence Log-Likelihood & Token Cross-Entropy with Masking
# ============================================================================

def test_sequence_log_probs():
    B, L, V = 3, 5, 10
    np.random.seed(42)

    logits_np = np.random.randn(B, L, V).astype(np.float32)
    targets_np = np.random.randint(0, V, size=(B, L), dtype=np.int32)
    mask_np = np.ones((B, L), dtype=np.float32)
    mask_np[0, 3:] = 0.0 # Sequence 0 has 3 tokens
    mask_np[1, 4:] = 0.0 # Sequence 1 has 4 tokens

    logits = knp.array(logits_np)
    targets = knp.array(targets_np)
    mask = knp.array(mask_np)

    res = rlhf.compute_sequence_log_probs(logits, targets, mask=mask)
    assert isinstance(res, rlhf.SequenceLogProbResult)
    assert res.token_log_probs.shape == (B, L)
    assert res.sequence_log_prob.shape == (B,)
    assert res.sequence_lengths.shape == (B,)
    assert res.average_entropy.shape == (B,)

    # Verify token log-probs against numpy log_softmax
    shifted = logits_np - np.max(logits_np, axis=-1, keepdims=True)
    log_probs_np = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    target_logps_ref = np.take_along_axis(log_probs_np, targets_np[..., None], axis=-1).squeeze(-1)
    np.testing.assert_allclose(res.token_log_probs.to_numpy(), target_logps_ref, rtol=1e-5, atol=1e-5)

    # Verify cumulative sequence log probability
    seq_logps_ref = np.sum(target_logps_ref * mask_np, axis=-1)
    np.testing.assert_allclose(res.sequence_log_prob.to_numpy(), seq_logps_ref, rtol=1e-5, atol=1e-5)

    # Verify masked cross entropy loss
    loss = rlhf.masked_cross_entropy_loss(logits, targets, mask=mask)
    expected_ce = -np.sum(seq_logps_ref) / np.sum(mask_np)
    assert np.isclose(loss.to_numpy()[0], expected_ce, rtol=1e-5)

    # Verify per-token entropy
    ent = rlhf.compute_token_entropy(logits)
    assert ent.shape == (B, L)
    probs_np = np.exp(log_probs_np)
    ent_ref = -np.sum(probs_np * log_probs_np, axis=-1)
    np.testing.assert_allclose(ent.to_numpy(), ent_ref, rtol=1e-5, atol=1e-5)


# ============================================================================
# Phase 277: Direct Preference Optimization (DPO) Loss & Reward Margins
# ============================================================================

def test_dpo_loss_and_metrics():
    B = 8
    np.random.seed(42)

    # Chosen completions have higher log-probability than rejected completions
    ref_cw_np = np.full(B, -5.0, dtype=np.float32)
    ref_cl_np = np.full(B, -5.0, dtype=np.float32)
    pi_cw_np = np.array([-2.0, -3.0, -1.0, -4.0, -2.5, -3.5, -1.5, -2.0], dtype=np.float32)
    pi_cl_np = np.array([-6.0, -5.5, -7.0, -4.5, -6.5, -5.0, -6.0, -7.5], dtype=np.float32)

    pi_cw = knp.array(pi_cw_np)
    pi_cl = knp.array(pi_cl_np)
    ref_cw = knp.array(ref_cw_np)
    ref_cl = knp.array(ref_cl_np)

    beta = 0.1
    res = rlhf.compute_dpo_loss(pi_cw, pi_cl, ref_cw, ref_cl, beta=beta, loss_type="sigmoid")

    assert isinstance(res, rlhf.DPOResult)
    assert res.loss.shape == (B,)
    assert res.chosen_rewards.shape == (B,)
    assert res.rejected_rewards.shape == (B,)
    assert res.reward_margin.shape == (B,)
    assert res.accuracy.shape == (B,)

    # Accuracy must be 100% since pi_cw > pi_cl everywhere
    assert res.mean_accuracy == 1.0
    assert res.mean_reward_margin > 0.0

    # Test analytical backward gradients
    g_cw, g_cl = rlhf.dpo_loss_backward(pi_cw, pi_cl, ref_cw, ref_cl, beta=beta, loss_type="sigmoid")
    assert g_cw.shape == (B,)
    assert g_cl.shape == (B,)
    # dL/dpi_w must be negative (pushing chosen probability up)
    assert np.all(g_cw.to_numpy() < 0.0)
    # dL/dpi_l must be positive (pushing rejected probability down)
    assert np.all(g_cl.to_numpy() > 0.0)

    # Test IPO and Hinge loss formulations
    res_ipo = rlhf.compute_dpo_loss(pi_cw, pi_cl, ref_cw, ref_cl, beta=beta, loss_type="ipo")
    assert res_ipo.mean_loss >= 0.0

    res_hinge = rlhf.compute_dpo_loss(pi_cw, pi_cl, ref_cw, ref_cl, beta=beta, loss_type="hinge")
    assert res_hinge.mean_loss >= 0.0


# ============================================================================
# Phase 278: Generalized Advantage Estimation (GAE-lambda)
# ============================================================================

def test_gae_computation():
    B, T = 4, 10
    np.random.seed(42)

    rewards_np = np.random.randn(B, T).astype(np.float32)
    values_np = np.random.randn(B, T).astype(np.float32)
    dones_np = np.zeros((B, T), dtype=np.float32)
    dones_np[:, -1] = 1.0 # Terminal step

    rewards = knp.array(rewards_np)
    values = knp.array(values_np)
    dones = knp.array(dones_np)

    gamma = 0.99
    lambda_ = 0.95

    # Compute un-normalized GAE to verify recursive identity
    res_unnorm = rlhf.compute_gae(rewards, values, dones=dones, gamma=gamma, lambda_=lambda_, normalize=False)
    adv_np = res_unnorm.advantages.to_numpy()
    ret_np = res_unnorm.returns.to_numpy()
    td_np = res_unnorm.td_errors.to_numpy()

    # Invariant: Return_t = Advantage_t + Value_t
    np.testing.assert_allclose(ret_np, adv_np + values_np, rtol=1e-5, atol=1e-5)

    # Invariant: Advantage_t = delta_t + gamma * lambda * (1 - done_t) * Advantage_{t+1}
    for b in range(B):
        for t in range(T - 1):
            expected_adv = td_np[b, t] + gamma * lambda_ * (1.0 - dones_np[b, t]) * adv_np[b, t + 1]
            assert np.isclose(adv_np[b, t], expected_adv, atol=1e-4)

    # Compute normalized GAE
    res_norm = rlhf.compute_gae(rewards, values, dones=dones, gamma=gamma, lambda_=lambda_, normalize=True)
    norm_adv = res_norm.advantages.to_numpy()
    assert np.isclose(np.mean(norm_adv), 0.0, atol=1e-4)
    assert np.isclose(np.std(norm_adv), 1.0, atol=1e-4)


# ============================================================================
# Phase 279: Proximal Policy Optimization (PPO) Clipped Surrogate Loss
# ============================================================================

def test_ppo_loss_and_kl():
    B, T = 4, 8
    np.random.seed(42)

    old_log_probs_np = np.random.randn(B, T).astype(np.float32)
    # New log probs close to old ones
    log_probs_np = old_log_probs_np + 0.05 * np.random.randn(B, T).astype(np.float32)
    advantages_np = np.random.randn(B, T).astype(np.float32)
    values_np = np.random.randn(B, T).astype(np.float32)
    returns_np = values_np + advantages_np

    log_probs = knp.array(log_probs_np)
    old_log_probs = knp.array(old_log_probs_np)
    advantages = knp.array(advantages_np)
    values = knp.array(values_np)
    returns = knp.array(returns_np)

    ppo_res = rlhf.compute_ppo_loss(
        log_probs, old_log_probs, advantages, values, returns,
        clip_range=0.2, vf_coef=0.5, ent_coef=0.01
    )

    assert isinstance(ppo_res, rlhf.PPOResult)
    assert ppo_res.total_loss.shape == (B, T)
    assert ppo_res.policy_loss.shape == (B, T)
    assert ppo_res.value_loss.shape == (B, T)
    assert ppo_res.entropy.shape == (B, T)
    assert ppo_res.approx_kl.shape == (B, T)
    assert ppo_res.clip_fraction.shape == (B, T)

    assert ppo_res.mean_approx_kl >= 0.0
    assert 0.0 <= ppo_res.mean_clip_frac <= 1.0

    # Test KL divergence functions
    kl_std = rlhf.compute_kl_divergence(log_probs, old_log_probs, use_k3_estimator=False)
    assert kl_std.shape == (B, T)

    kl_k3 = rlhf.compute_kl_divergence(log_probs, old_log_probs, use_k3_estimator=True)
    assert kl_k3.shape == (B, T)
    # k3 estimator is always >= 0
    assert np.all(kl_k3.to_numpy() >= -1e-6)


# ============================================================================
# Phase 280: RLHF Trainer & Coordinator
# ============================================================================

def test_rlhf_coordinator():
    cfg = rlhf.RLHFConfig(
        beta=0.05,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        vf_coef=0.5,
        ent_coef=0.01
    )
    assert np.isclose(cfg.beta, 0.05)
    assert np.isclose(cfg.gamma, 0.99)

    coord = rlhf.RLHFCoordinator(cfg)

    # 1. Test DPO step
    B = 4
    pi_cw = knp.array(np.full(B, -1.0, dtype=np.float32))
    pi_cl = knp.array(np.full(B, -2.5, dtype=np.float32))
    ref_cw = knp.array(np.full(B, -2.0, dtype=np.float32))
    ref_cl = knp.array(np.full(B, -2.0, dtype=np.float32))

    dpo_res = coord.dpo_step(pi_cw, pi_cl, ref_cw, ref_cl, loss_type="sigmoid")
    assert dpo_res.mean_accuracy == 1.0
    assert dpo_res.mean_reward_margin > 0.0

    # 2. Test PPO rollout processing
    T = 6
    log_probs = knp.array(np.random.randn(B, T).astype(np.float32))
    old_log_probs = knp.array(np.random.randn(B, T).astype(np.float32))
    rewards = knp.array(np.ones((B, T), dtype=np.float32))
    values = knp.array(np.full((B, T), 0.5, dtype=np.float32))

    rollout = coord.process_ppo_rollout(log_probs, old_log_probs, rewards, values)
    assert isinstance(rollout, rlhf.PPORolloutResult)
    assert rollout.gae.advantages.shape == (B, T)
    assert rollout.ppo.total_loss.shape == (B, T)

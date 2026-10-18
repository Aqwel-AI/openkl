import math
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.nn import (
    FlashAttention,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    alibi_bias,
    PagedKVCache,
    QuantizedKVCache,
    SwiGLU,
    GeGLU,
    SpeculativeDecoder,
    TransformerBlock,
)


def _numpy_sdpa(q, k, v, scale=None, is_causal=False, softcap=0.0):
    """Reference implementation of Scaled Dot-Product Attention in NumPy."""
    B, H, S_q, D = q.shape
    _, _, S_k, _ = k.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    # Q @ K.T -> [B, H, S_q, S_k]
    scores = np.einsum("bhqd,bhkd->bhqk", q, k) * scale

    if softcap > 0.0:
        scores = softcap * np.tanh(scores / softcap)

    if is_causal:
        mask = np.triu(np.ones((S_q, S_k), dtype=bool), k=1)
        scores[:, :, mask] = -1e9

    # Stable Softmax along last dimension
    scores_max = np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores - scores_max)
    attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # Weights @ V -> [B, H, S_q, D]
    out = np.einsum("bhqk,bhkd->bhqd", attn_weights, v)
    return out


def test_phase241_flash_attention_forward():
    """Phase 241: Fused Memory-Efficient FlashAttention forward pass vs exact SDPA."""
    B, H, S, D = 2, 4, 32, 64
    np.random.seed(42)
    q_np = np.random.randn(B, H, S, D).astype(np.float32) * 0.5
    k_np = np.random.randn(B, H, S, D).astype(np.float32) * 0.5
    v_np = np.random.randn(B, H, S, D).astype(np.float32) * 0.5

    q_arr = knp.array(q_np)
    k_arr = knp.array(k_np)
    v_arr = knp.array(v_np)

    # 1. Non-causal FlashAttention
    cfg = okl._openkl.FlashAttentionConfig()
    cfg.scale = 1.0 / math.sqrt(D)
    cfg.is_causal = False
    cfg.block_r = 16
    cfg.block_c = 16

    res = okl._openkl.flash_attention_forward(q_arr._handle, k_arr._handle, v_arr._handle, cfg)
    out_openkl = knp.NDArray(res.output).to_numpy()
    ref_out = _numpy_sdpa(q_np, k_np, v_np, scale=cfg.scale, is_causal=False)
    np.testing.assert_allclose(out_openkl, ref_out, rtol=1e-4, atol=1e-5)

    # 2. Causal FlashAttention
    cfg.is_causal = True
    res_causal = okl._openkl.flash_attention_forward(q_arr._handle, k_arr._handle, v_arr._handle, cfg)
    out_causal = knp.NDArray(res_causal.output).to_numpy()
    ref_causal = _numpy_sdpa(q_np, k_np, v_np, scale=cfg.scale, is_causal=True)
    np.testing.assert_allclose(out_causal, ref_causal, rtol=1e-4, atol=1e-5)

    # 3. Logit Softcapping (Gemma-2 style)
    cfg.softcap = 30.0
    res_softcap = okl._openkl.flash_attention_forward(q_arr._handle, k_arr._handle, v_arr._handle, cfg)
    out_softcap = knp.NDArray(res_softcap.output).to_numpy()
    ref_softcap = _numpy_sdpa(q_np, k_np, v_np, scale=cfg.scale, is_causal=True, softcap=30.0)
    np.testing.assert_allclose(out_softcap, ref_softcap, rtol=1e-4, atol=1e-5)

    # 4. FlashAttention Module wrapper
    flash_module = FlashAttention(embed_dim=H * D, num_heads=H, causal=True, softcap=30.0)
    x_in = knp.array(np.random.randn(B, S, H * D).astype(np.float32))
    mod_out = flash_module(x_in)
    assert mod_out.shape == (B, S, H * D)
    assert np.all(np.isfinite(mod_out.to_numpy()))


def test_phase241_flash_attention_backward():
    """Phase 241: FlashAttention backward pass gradient computation."""
    B, H, S, D = 1, 2, 16, 32
    np.random.seed(123)
    q_np = np.random.randn(B, H, S, D).astype(np.float32)
    k_np = np.random.randn(B, H, S, D).astype(np.float32)
    v_np = np.random.randn(B, H, S, D).astype(np.float32)
    grad_out_np = np.random.randn(B, H, S, D).astype(np.float32)

    q_arr = knp.array(q_np)
    k_arr = knp.array(k_np)
    v_arr = knp.array(v_np)
    grad_out_arr = knp.array(grad_out_np)

    cfg = okl._openkl.FlashAttentionConfig()
    cfg.scale = 1.0 / math.sqrt(D)
    cfg.is_causal = True

    # Forward
    fwd_res = okl._openkl.flash_attention_forward(q_arr._handle, k_arr._handle, v_arr._handle, cfg)

    # Backward
    bwd_res = okl._openkl.flash_attention_backward(
        grad_out_arr._handle,
        q_arr._handle,
        k_arr._handle,
        v_arr._handle,
        fwd_res.output,
        fwd_res.logsumexp,
        cfg
    )

    grad_q = knp.NDArray(bwd_res.grad_q).to_numpy()
    grad_k = knp.NDArray(bwd_res.grad_k).to_numpy()
    grad_v = knp.NDArray(bwd_res.grad_v).to_numpy()

    assert grad_q.shape == (B, H, S, D)
    assert grad_k.shape == (B, H, S, D)
    assert grad_v.shape == (B, H, S, D)

    assert np.all(np.isfinite(grad_q))
    assert np.all(np.isfinite(grad_k))
    assert np.all(np.isfinite(grad_v))

    # Gradient should not be all zeros
    assert np.max(np.abs(grad_q)) > 1e-6
    assert np.max(np.abs(grad_k)) > 1e-6
    assert np.max(np.abs(grad_v)) > 1e-6


def test_phase242_rotary_position_embeddings_rope():
    """Phase 242: RoPE complex frequency generation, forward rotation & backward adjoint."""
    max_seq_len = 128
    dim = 64
    freqs = okl._openkl.compute_rope_freqs(max_seq_len, dim, base=10000.0, scale=1.0)
    cos = knp.NDArray(freqs.cos).to_numpy()
    sin = knp.NDArray(freqs.sin).to_numpy()

    assert cos.shape == (max_seq_len, dim // 2)
    assert sin.shape == (max_seq_len, dim // 2)
    # Identity: cos^2 + sin^2 == 1
    np.testing.assert_allclose(cos**2 + sin**2, 1.0, rtol=1e-5, atol=1e-5)

    # Test Norm Preservation under Rotation
    B, H, S, D = 2, 4, 32, dim
    x_np = np.random.randn(B, H, S, D).astype(np.float32)
    x_arr = knp.array(x_np)
    cos_arr = knp.NDArray(freqs.cos)
    sin_arr = knp.NDArray(freqs.sin)

    # 1. Split-half mode
    rot_split = okl._openkl.apply_rotary_pos_emb(x_arr._handle, cos_arr._handle, sin_arr._handle, "split_half")
    rot_split_np = knp.NDArray(rot_split).to_numpy()

    # Norm before and after rotation must match per head/token vector
    norm_before = np.linalg.norm(x_np, axis=-1)
    norm_after_split = np.linalg.norm(rot_split_np, axis=-1)
    np.testing.assert_allclose(norm_before, norm_after_split, rtol=1e-4, atol=1e-5)

    # 2. Interleaved mode
    rot_inter = okl._openkl.apply_rotary_pos_emb(x_arr._handle, cos_arr._handle, sin_arr._handle, "interleaved")
    rot_inter_np = knp.NDArray(rot_inter).to_numpy()
    norm_after_inter = np.linalg.norm(rot_inter_np, axis=-1)
    np.testing.assert_allclose(norm_before, norm_after_inter, rtol=1e-4, atol=1e-5)

    # 3. Adjoint / Backward verification
    grad_rot = okl._openkl.rope_backward(rot_split, cos_arr._handle, sin_arr._handle, "split_half")
    grad_rot_np = knp.NDArray(grad_rot).to_numpy()
    # Rotating and then applying adjoint (inverse rotation) must recover the original vector!
    np.testing.assert_allclose(x_np, grad_rot_np, rtol=1e-4, atol=1e-5)

    # 4. Test RotaryEmbedding Module
    rope_mod = RotaryEmbedding(dim=dim, max_seq_len=max_seq_len)
    mod_out = rope_mod(x_arr)
    assert mod_out.shape == (B, H, S, D)
    np.testing.assert_allclose(norm_before, np.linalg.norm(mod_out.to_numpy(), axis=-1), rtol=1e-4, atol=1e-5)


def test_phase242_alibi_bias():
    """Phase 242: ALiBi relative position slope and matrix computation."""
    num_heads = 8
    seq_len = 16
    bias = alibi_bias(num_heads=num_heads, seq_len_q=seq_len, seq_len_k=seq_len, causal=True)
    assert bias.shape == (num_heads, seq_len, seq_len)
    bias_np = bias.to_numpy()

    # For causal mask, upper triangle (j > i) must be -1e9
    for h in range(num_heads):
        for i in range(seq_len):
            for j in range(seq_len):
                if j > i:
                    assert bias_np[h, i, j] == -1e9
                elif j == i:
                    # Diagonal distance is 0 -> bias is 0
                    np.testing.assert_allclose(bias_np[h, i, j], 0.0, atol=1e-6)
                else:
                    # For j < i, distance (j - i) is negative, slope is positive -> bias < 0
                    assert bias_np[h, i, j] < 0.0


def test_phase243_paged_kv_cache():
    """Phase 243: PagedAttention virtual memory block allocation, COW prefix caching, decode attention."""
    num_heads = 4
    head_dim = 32
    block_size = 16
    total_blocks = 32

    cache = PagedKVCache(
        num_blocks=total_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim
    )
    assert cache.num_free_blocks() == total_blocks

    # 1. Allocate sequence 1
    seq1 = cache.create_sequence()
    assert cache.get_seq_length(seq1) == 0

    # 2. Append 35 tokens (should span ceil(35/16) = 3 physical blocks)
    num_tokens = 35
    keys_np = np.random.randn(num_tokens, num_heads, head_dim).astype(np.float32)
    vals_np = np.random.randn(num_tokens, num_heads, head_dim).astype(np.float32)

    cache.append_sequence(seq1, knp.array(keys_np), knp.array(vals_np))
    assert cache.get_seq_length(seq1) == num_tokens
    bt1 = cache.get_block_table(seq1)
    assert len(bt1) == 3
    assert cache.num_free_blocks() == total_blocks - 3

    # 3. Prefix Caching / Fork Sequence (COW prompt sharing)
    seq2 = cache.fork_sequence(seq1)
    assert cache.get_seq_length(seq2) == num_tokens
    bt2 = cache.get_block_table(seq2)
    assert bt1 == bt2
    # Forking should NOT consume any new physical blocks due to reference counting
    assert cache.num_free_blocks() == total_blocks - 3

    # Append 1 token to seq2
    new_k = knp.array(np.random.randn(1, num_heads, head_dim).astype(np.float32))
    new_v = knp.array(np.random.randn(1, num_heads, head_dim).astype(np.float32))
    cache.append_token(seq2, new_k, new_v)
    assert cache.get_seq_length(seq2) == 36
    assert cache.get_seq_length(seq1) == 35  # Parent sequence untouched

    # 4. Paged Decode Attention
    query_np = np.random.randn(1, num_heads, head_dim).astype(np.float32)
    q_arr = knp.array(query_np)
    out = cache.decode_attention(q_arr, [seq1])
    assert out.shape == (1, num_heads, head_dim)
    assert np.all(np.isfinite(out.to_numpy()))

    # Batched decode across multiple sequences [seq1, seq2]
    batch_q = knp.array(np.random.randn(2, num_heads, head_dim).astype(np.float32))
    batch_out = cache.decode_attention(batch_q, [seq1, seq2])
    assert batch_out.shape == (2, num_heads, head_dim)
    assert np.all(np.isfinite(batch_out.to_numpy()))

    # 5. Free sequences and verify memory reclamation
    cache.free_sequence(seq1)
    # Blocks still referenced by seq2 should not be freed yet
    assert cache.num_free_blocks() < total_blocks
    cache.free_sequence(seq2)
    # Now all blocks must be returned
    assert cache.num_free_blocks() == total_blocks


def test_phase244_quantized_kv_cache():
    """Phase 244: INT8 Quantized KV Cache with streaming dequantization and decode attention."""
    num_heads = 4
    head_dim = 32
    block_size = 16

    q_cache = QuantizedKVCache(
        num_blocks=32,
        block_size=block_size,
        num_heads=num_heads,
        head_dim=head_dim,
        quant_mode="INT8"
    )

    # Compression ratio includes per-head float32 scale factor overhead
    assert q_cache.compression_ratio() > 3.5

    seq_id = q_cache.create_sequence()
    num_tokens = 20

    # Append tokens one by one
    for _ in range(num_tokens):
        k_tok = knp.array(np.random.randn(1, num_heads, head_dim).astype(np.float32))
        v_tok = knp.array(np.random.randn(1, num_heads, head_dim).astype(np.float32))
        q_cache.append_token(seq_id, k_tok, v_tok)

    assert q_cache.get_seq_length(seq_id) == num_tokens

    # Decode attention with streaming dequantization
    query = knp.array(np.random.randn(1, num_heads, head_dim).astype(np.float32))
    attn_out = q_cache.decode_attention(query, [seq_id])

    assert attn_out.shape == (1, num_heads, head_dim)
    out_np = attn_out.to_numpy()
    assert np.all(np.isfinite(out_np))
    assert np.max(np.abs(out_np)) > 1e-6

    # Test sequence cleanup
    q_cache.free_sequence(seq_id)


def test_phase245_fused_swiglu_and_geglu():
    """Phase 245: Cache-blocked fused SwiGLU and GeGLU feed-forward networks."""
    B, S, in_dim, hidden_dim = 2, 8, 32, 64
    np.random.seed(99)

    x_np = np.random.randn(B * S, in_dim).astype(np.float32)
    w_gate_np = np.random.randn(hidden_dim, in_dim).astype(np.float32) * 0.1
    w_up_np = np.random.randn(hidden_dim, in_dim).astype(np.float32) * 0.1
    w_down_np = np.random.randn(in_dim, hidden_dim).astype(np.float32) * 0.1
    b_down_np = np.random.randn(in_dim).astype(np.float32) * 0.05

    with np.errstate(all='ignore'):
        # 1. SwiGLU: (x @ W_gate.T * silu(x @ W_up.T)) @ W_down.T + b_down
        gate = x_np @ w_gate_np.T
        up = x_np @ w_up_np.T
        silu_up = up / (1.0 + np.exp(-up))
        ref_swiglu = (gate * silu_up) @ w_down_np.T + b_down_np

    res_swiglu = okl._openkl.fused_swiglu(
        knp.array(x_np)._handle,
        knp.array(w_gate_np)._handle,
        knp.array(w_up_np)._handle,
        knp.array(w_down_np)._handle,
        knp.array(b_down_np)._handle
    )
    swiglu_np = knp.NDArray(res_swiglu).to_numpy()
    np.testing.assert_allclose(swiglu_np, ref_swiglu, rtol=1e-4, atol=1e-4)

    # 2. GeGLU: (x @ W_gate.T * gelu(x @ W_up.T)) @ W_down.T + b_down (tanh approximation)
    with np.errstate(all='ignore'):
        k_sqrt = math.sqrt(2.0 / math.pi)
        gelu_up = 0.5 * up * (1.0 + np.tanh(k_sqrt * (up + 0.044715 * (up ** 3))))
        ref_geglu = (gate * gelu_up) @ w_down_np.T + b_down_np

    res_geglu = okl._openkl.fused_geglu(
        knp.array(x_np)._handle,
        knp.array(w_gate_np)._handle,
        knp.array(w_up_np)._handle,
        knp.array(w_down_np)._handle,
        knp.array(b_down_np)._handle
    )
    geglu_np = knp.NDArray(res_geglu).to_numpy()
    np.testing.assert_allclose(geglu_np, ref_geglu, rtol=1e-4, atol=1e-4)

    # 3. Test Modules
    swiglu_layer = SwiGLU(in_features=in_dim, hidden_dim=hidden_dim, bias=True)
    out_swiglu_mod = swiglu_layer(knp.array(x_np))
    assert out_swiglu_mod.shape == (B * S, in_dim)

    geglu_layer = GeGLU(in_features=in_dim, hidden_dim=hidden_dim, bias=True)
    out_geglu_mod = geglu_layer(knp.array(x_np))
    assert out_geglu_mod.shape == (B * S, in_dim)


def test_phase245_speculative_decoding_verification():
    """Phase 245: Vectorized speculative decoding rejection sampling engine."""
    K = 4  # 4 draft tokens
    V = 100

    # Case 1: High agreement scenario
    # Construct target logits such that the draft tokens are overwhelming favorites
    logits_np = np.zeros((K + 1, V), dtype=np.float32)
    draft_tokens = [12, 34, 56, 78]
    draft_probs = [0.9, 0.95, 0.88, 0.92]

    for i, tok in enumerate(draft_tokens):
        logits_np[i, tok] = 50.0  # target gives ~100% prob to tok

    # Target bonus step (index K)
    logits_np[K, 42] = 50.0

    target_logits = knp.array(logits_np)
    result = SpeculativeDecoder.verify(
        target_logits=target_logits,
        draft_tokens=draft_tokens,
        draft_probs=draft_probs,
        temperature=1.0,
        random_seed=42
    )

    assert result["num_accepted"] == K
    assert result["accepted_tokens"] == draft_tokens
    assert result["acceptance_rate"] == 1.0
    assert result["bonus_token"] == 42  # Step K token sampled

    # Case 2: Immediate rejection scenario
    # Draft token has probability 0 in target logits (target assigns high prob to token 0)
    rejection_logits_np = np.zeros((K + 1, V), dtype=np.float32)
    rejection_logits_np[:, 0] = 50.0  # target always prefers token 0

    rejection_result = SpeculativeDecoder.verify(
        target_logits=knp.array(rejection_logits_np),
        draft_tokens=[99, 98, 97, 96],  # Draft picked improbable tokens
        draft_probs=[0.9, 0.9, 0.9, 0.9],
        temperature=1.0,
        random_seed=123
    )

    assert rejection_result["num_accepted"] == 0
    assert len(rejection_result["accepted_tokens"]) == 0
    assert rejection_result["bonus_token"] == 0  # Resampled from target at step 0


def test_phase245_transformer_block():
    """Phase 245: Complete LLM Transformer block integration with FlashAttention & SwiGLU."""
    B, S, D, H, hidden = 2, 16, 64, 4, 128
    block = TransformerBlock(embed_dim=D, num_heads=H, hidden_dim=hidden)

    x = knp.array(np.random.randn(B, S, D).astype(np.float32))
    out = block(x)

    assert out.shape == (B, S, D)
    out_np = out.to_numpy()
    assert np.all(np.isfinite(out_np))
    assert np.max(np.abs(out_np)) > 1e-4

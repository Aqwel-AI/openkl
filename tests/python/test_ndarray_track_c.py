import pytest
import math
import os
import tempfile
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.ndarray import NDArray
import openkl.autograd as autograd
import openkl.nn as nn
import openkl.optim as optim
import openkl.losses as losses
from openkl.safetensors import save_safetensors, load_safetensors, savez, savez_compressed, load_npz

# --------------------------------------------------------------------------
# Test 1: Native Autograd Engine (Phase 201)
# --------------------------------------------------------------------------
def test_autograd_scalar_and_vector():
    # y = (x + 3.0) * 2.0
    x = knp.array([2.0, 4.0], requires_grad=True)
    y = (x + 3.0) * 2.0
    s = y.sum()
    s.backward()
    np.testing.assert_allclose(x.grad.to_numpy(), [2.0, 2.0], rtol=1e-5)

    # Multi-branch DAG: z = x * x + x
    x2 = knp.array([3.0, -1.0], requires_grad=True)
    z = (x2 * x2 + x2).sum()
    z.backward()
    # dz/dx = 2*x + 1 -> [7.0, -1.0]
    np.testing.assert_allclose(x2.grad.to_numpy(), [7.0, -1.0], rtol=1e-5)

def test_autograd_matrix_multiplication():
    # C = A @ B
    A_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    B_np = np.array([[0.5, -1.0], [1.5, 2.0]], dtype=np.float32)

    A = knp.array(A_np, requires_grad=True)
    B = knp.array(B_np, requires_grad=True)

    C = A @ B
    loss = C.sum()
    loss.backward()

    # dL/dA = grad @ B^T = ones @ B^T
    # dL/dB = A^T @ grad = A^T @ ones
    grad_C = np.ones((2, 2), dtype=np.float32)
    expected_grad_A = grad_C @ B_np.T
    expected_grad_B = A_np.T @ grad_C

    np.testing.assert_allclose(A.grad.to_numpy(), expected_grad_A, rtol=1e-4)
    np.testing.assert_allclose(B.grad.to_numpy(), expected_grad_B, rtol=1e-4)

def test_autograd_broadcasting_reduction():
    # A is (3, 4), b is (1, 4). C = A + b.
    A = knp.ones((3, 4), dtype="float32", requires_grad=True)
    b = knp.ones((1, 4), dtype="float32", requires_grad=True)

    c = (A + b).sum()
    c.backward()

    # dL/dA should be all 1s (3, 4)
    np.testing.assert_allclose(A.grad.to_numpy(), np.ones((3, 4)), rtol=1e-5)
    # dL/db should be summed along axis 0: shape (1, 4) with values 3.0
    np.testing.assert_allclose(b.grad.to_numpy(), np.full((1, 4), 3.0), rtol=1e-5)

def test_autograd_no_grad_context():
    x = knp.array([1.0, 2.0], requires_grad=True)
    with autograd.no_grad():
        y = x * 3.0
        assert not y.requires_grad
        assert y._grad_fn is None

    # Outside context, grad tracking resumes
    z = x * 3.0
    assert z.requires_grad
    assert z._grad_fn is not None

# --------------------------------------------------------------------------
# Test 2: PyTorch DLPack Interop & OpenKLFunction (Phase 201)
# --------------------------------------------------------------------------
def test_pytorch_dlpack_and_function():
    torch = pytest.importorskip("torch")
    from openkl.torch_interop import to_torch, from_torch, OpenKLFunction, OpenKLLinear

    # 1. Zero-copy bridge
    arr = knp.array([1.0, 2.0, 3.0], dtype="float32")
    t = to_torch(arr)
    assert isinstance(t, torch.Tensor)
    np.testing.assert_allclose(t.numpy(), [1.0, 2.0, 3.0])

    arr2 = from_torch(t)
    assert isinstance(arr2, NDArray)
    np.testing.assert_allclose(arr2.to_numpy(), [1.0, 2.0, 3.0])

    # 2. OpenKLFunction forward & backward
    x = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(16, 8, dtype=torch.float32, requires_grad=True)
    bias = torch.randn(16, dtype=torch.float32, requires_grad=True)

    out = OpenKLFunction.apply(x, weight, bias, "identity")
    assert out.shape == (4, 16)

    # PyTorch reference
    out_ref = torch.nn.functional.linear(x, weight, bias)
    np.testing.assert_allclose(out.detach().numpy(), out_ref.detach().numpy(), rtol=1e-4, atol=1e-4)

    # Backward pass
    out.sum().backward()
    assert x.grad is not None
    assert weight.grad is not None
    assert bias.grad is not None

    # 3. OpenKLLinear Module
    layer = OpenKLLinear(8, 16, bias=True)
    y = layer(x)
    assert y.shape == (4, 16)

# --------------------------------------------------------------------------
# Test 3: Loss Functions (Phase 203)
# --------------------------------------------------------------------------
def test_loss_functions():
    pred_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    target_np = np.array([1.5, 2.0, 2.5, 4.0], dtype=np.float32)

    pred = knp.array(pred_np, requires_grad=True)
    target = knp.array(target_np)

    # 1. MSE Loss
    mse = losses.mse_loss(pred, target)
    expected_mse = np.mean((pred_np - target_np) ** 2)
    np.testing.assert_allclose(mse.to_numpy(), expected_mse, rtol=1e-5)
    mse.backward()
    expected_grad = 2.0 * (pred_np - target_np) / len(pred_np)
    np.testing.assert_allclose(pred.grad.to_numpy(), expected_grad, rtol=1e-5)

    # 2. Huber Loss
    pred.zero_grad()
    huber = losses.huber_loss(pred, target, delta=1.0)
    assert huber.size == 1

    # 3. BCE Loss
    p_np = np.array([0.2, 0.7, 0.9], dtype=np.float32)
    t_np = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    p = knp.array(p_np, requires_grad=True)
    bce = losses.bce_loss(p, t_np)
    assert bce.to_numpy().item() > 0.0

    # 4. Cross Entropy Loss
    logits_np = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]], dtype=np.float32)
    labels = np.array([0, 1])
    logits = knp.array(logits_np, requires_grad=True)
    ce = losses.cross_entropy_loss(logits, labels)
    ce.backward()
    assert logits.grad is not None
    assert logits.grad.shape == (2, 3)

    # 5. Cosine Similarity
    v1 = knp.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    v2 = knp.array([[1.0, 0.0], [0.0, -1.0]], dtype="float32")
    cos_sim = losses.cosine_similarity(v1, v2)
    np.testing.assert_allclose(cos_sim.to_numpy().flatten(), [1.0, -1.0], rtol=1e-4)

# --------------------------------------------------------------------------
# Test 4: Hardware Optimizers (Phase 204)
# --------------------------------------------------------------------------
def test_optimizers():
    # 1. SGD with momentum
    w = knp.array([10.0, -5.0], requires_grad=True)
    optimizer = optim.SGD([w], lr=0.1, momentum=0.9, weight_decay=0.01)

    w.grad = knp.array([1.0, -1.0])
    optimizer.step()
    # Updated weights should change
    assert w.to_numpy()[0] < 10.0
    assert w.to_numpy()[1] > -5.0

    optimizer.zero_grad()
    assert w.grad is None

    # 2. AdamW
    w_adam = knp.array([5.0, 5.0], requires_grad=True)
    opt_adam = optim.AdamW([w_adam], lr=0.01, weight_decay=0.01)
    w_adam.grad = knp.array([0.5, 0.5])
    opt_adam.step()
    assert w_adam.to_numpy()[0] < 5.0

    # 3. Lion (EvoLved Sign Momentum)
    w_lion = knp.array([2.0, 2.0], requires_grad=True)
    opt_lion = optim.Lion([w_lion], lr=1e-3, weight_decay=0.01)
    w_lion.grad = knp.array([1.0, 1.0])
    opt_lion.step()
    assert w_lion.to_numpy()[0] < 2.0

# --------------------------------------------------------------------------
# Test 5: Neural Network Modules (Phases 205–206)
# --------------------------------------------------------------------------
def test_nn_linear_and_conv2d():
    # Linear Layer
    lin = nn.Linear(4, 2, bias=True)
    assert len(lin.parameters()) == 2
    x = knp.ones((3, 4), dtype="float32")
    out = lin(x)
    assert out.shape == (3, 2)

    # State dict serialization
    sd = lin.state_dict()
    assert "weight" in sd and "bias" in sd
    assert sd["weight"].shape == (2, 4)
    assert sd["bias"].shape == (2,)

    # Conv2d Layer
    conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, stride=1, padding=1)
    x_img = knp.ones((2, 3, 16, 16), dtype="float32")
    out_conv = conv(x_img)
    assert out_conv.shape == (2, 8, 16, 16)

    # Sequential Container
    seq = nn.Sequential(
        nn.Linear(10, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )
    x_seq = knp.ones((4, 10), dtype="float32")
    out_seq = seq(x_seq)
    assert out_seq.shape == (4, 2)

# --------------------------------------------------------------------------
# Test 6: Activation Functions (Phase 207)
# --------------------------------------------------------------------------
def test_nn_activations():
    x_np = np.array([-2.0, 0.0, 2.0], dtype=np.float32)
    x = knp.array(x_np, requires_grad=True)

    # ReLU
    relu = nn.ReLU()
    out_relu = relu(x)
    np.testing.assert_allclose(out_relu.to_numpy(), [0.0, 0.0, 2.0])

    # GELU
    gelu = nn.GELU()
    out_gelu = gelu(x)
    assert out_gelu.to_numpy()[2] > 1.9

    # SiLU
    silu = nn.SiLU()
    out_silu = silu(x)
    assert out_silu.shape == (3,)

    # Sigmoid
    sigmoid = nn.Sigmoid()
    out_sig = sigmoid(x)
    np.testing.assert_allclose(out_sig.to_numpy()[1], 0.5, atol=1e-5)

    # Tanh
    tanh = nn.Tanh()
    out_tanh = tanh(x)
    np.testing.assert_allclose(out_tanh.to_numpy()[1], 0.0, atol=1e-5)

# --------------------------------------------------------------------------
# Test 7: Normalizations & Embeddings (Phases 208–209)
# --------------------------------------------------------------------------
def test_normalizations_and_embedding():
    # LayerNorm
    ln = nn.LayerNorm(16)
    x = knp.array(np.random.randn(4, 10, 16).astype(np.float32))
    out_ln = ln(x)
    assert out_ln.shape == (4, 10, 16)
    out_np = out_ln.to_numpy()
    np.testing.assert_allclose(np.mean(out_np, axis=-1), np.zeros((4, 10)), atol=1e-4)
    np.testing.assert_allclose(np.var(out_np, axis=-1), np.ones((4, 10)), atol=1e-3)

    # RMSNorm
    rms = nn.RMSNorm(16)
    out_rms = rms(x)
    assert out_rms.shape == (4, 10, 16)

    # Embedding Table
    emb = nn.Embedding(num_embeddings=100, embedding_dim=32)
    tokens = [1, 5, 42, 99]
    vecs = emb(tokens)
    assert vecs.shape == (4, 32)

# --------------------------------------------------------------------------
# Test 8: Multi-Head Scaled Dot-Product Attention with Causal Mask (Phase 209)
# --------------------------------------------------------------------------
def test_multihead_attention():
    mha = nn.MultiheadAttention(embed_dim=32, num_heads=4)
    B, S, D = 2, 8, 32
    x = knp.array(np.random.randn(B, S, D).astype(np.float32))

    # Bidirectional Attention
    out_bi = mha(x, causal=False)
    assert out_bi.shape == (B, S, D)

    # Causal Triangular Masked Attention
    out_causal = mha(x, causal=True)
    assert out_causal.shape == (B, S, D)

# --------------------------------------------------------------------------
# Test 9: End-to-End Training Convergence (Phase 210)
# --------------------------------------------------------------------------
def test_end_to_end_model_convergence():
    # Train simple linear regression: y = 2*x + 1
    np.random.seed(42)
    X_data = np.random.randn(20, 1).astype(np.float32)
    Y_data = (2.0 * X_data + 1.0).astype(np.float32)

    X = knp.array(X_data)
    Y = knp.array(Y_data)

    model = nn.Linear(1, 1, bias=True)
    optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)

    initial_loss = float("inf")
    final_loss = float("inf")

    for step in range(30):
        optimizer.zero_grad()
        preds = model(X)
        loss = losses.mse_loss(preds, Y)
        curr_loss = float(loss.to_numpy().item())
        if step == 0:
            initial_loss = curr_loss
        final_loss = curr_loss

        loss.backward()
        optimizer.step()

    # Loss must decrease substantially
    assert final_loss < initial_loss
    assert final_loss < 0.05

# --------------------------------------------------------------------------
# Test 10: HuggingFace Safetensors Read/Write Parity (Phase 190)
# --------------------------------------------------------------------------
def test_safetensors_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        st_path = os.path.join(tmpdir, "model.safetensors")

        tensors = {
            "w_f32": knp.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)),
            "w_f16": knp.array(np.array([0.5, -1.5, 2.25], dtype=np.float16)),
            "w_i32": knp.array(np.array([10, 20, 30], dtype=np.int32)),
            "w_i8": knp.array(np.array([-1, 0, 1], dtype=np.int8)),
        }
        metadata = {"format": "openkl", "version": "1.0"}

        save_safetensors(tensors, st_path, metadata=metadata)
        loaded = load_safetensors(st_path)

        assert set(tensors.keys()) == set(loaded.keys())
        for k in tensors:
            np.testing.assert_array_equal(tensors[k].to_numpy(), loaded[k].to_numpy())
            assert tensors[k].dtype == loaded[k].dtype

# --------------------------------------------------------------------------
# Test 11: NPZ Compressed & Uncompressed Archives (Phase 181)
# --------------------------------------------------------------------------
def test_npz_archive_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        npz_uncompressed = os.path.join(tmpdir, "archive.npz")
        npz_compressed = os.path.join(tmpdir, "archive_comp.npz")

        a = knp.array([1, 2, 3, 4], dtype="int32")
        b = knp.array([[1.5, 2.5], [3.5, 4.5]], dtype="float64")

        # 1. Uncompressed savez
        savez(npz_uncompressed, x=a, y=b)
        loaded1 = load_npz(npz_uncompressed)
        np.testing.assert_array_equal(loaded1["x"].to_numpy(), a.to_numpy())
        np.testing.assert_array_equal(loaded1["y"].to_numpy(), b.to_numpy())

        # 2. Compressed savez_compressed
        savez_compressed(npz_compressed, x=a, y=b)
        loaded2 = knp.load(npz_compressed)
        np.testing.assert_array_equal(loaded2["x"].to_numpy(), a.to_numpy())
        np.testing.assert_array_equal(loaded2["y"].to_numpy(), b.to_numpy())

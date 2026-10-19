"""
OpenKL Neural Network Library: Hardware-accelerated layers, modules, normalizations,
and multi-head attention powered by OpenKL Custom NumPy bare-metal kernels.
"""

from typing import List, Tuple, Dict, Any, Optional, Iterator, Union
import math
import numpy as np
import openkl.numpy as knp
from .ndarray import NDArray

class Parameter(NDArray):
    """Phase 205: Learnable model parameter with requires_grad=True by default."""
    def __init__(self, data: Any):
        if isinstance(data, NDArray):
            super().__init__(data._handle, requires_grad=True)
        else:
            arr = knp.array(data, requires_grad=True)
            super().__init__(arr._handle, requires_grad=True)

class Module:
    """Phase 205: Base class for all OpenKL neural network modules."""
    def __init__(self):
        self._training = True
        self._modules: Dict[str, 'Module'] = {}
        self._parameters: Dict[str, Parameter] = {}

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, Parameter):
            self.__dict__.setdefault('_parameters', {})[name] = value
        elif isinstance(value, Module):
            self.__dict__.setdefault('_modules', {})[name] = value
        super().__setattr__(name, value)

    def parameters(self) -> List[Parameter]:
        """Returns an iterator over module parameters."""
        params: List[Parameter] = list(getattr(self, '_parameters', {}).values())
        for m in getattr(self, '_modules', {}).values():
            params.extend(m.parameters())
        return params

    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        for k, v in getattr(self, '_parameters', {}).items():
            yield f"{prefix}{k}", v
        for m_name, m in getattr(self, '_modules', {}).items():
            yield from m.named_parameters(prefix=f"{prefix}{m_name}.")

    def zero_grad(self) -> None:
        """Clear gradients for all parameters in the module."""
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> 'Module':
        self._training = mode
        for m in getattr(self, '_modules', {}).values():
            m.train(mode)
        return self

    def eval(self) -> 'Module':
        return self.train(False)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def state_dict(self) -> Dict[str, Any]:
        """Return a dictionary containing references to the whole state of the module."""
        return {k: v.to_numpy() for k, v in self.named_parameters()}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Copy parameters from state_dict into this module."""
        named_params = dict(self.named_parameters())
        for k, v in state_dict.items():
            if k in named_params:
                arr = knp.array(v, dtype=named_params[k].dtype)
                named_params[k]._handle = arr._handle

class Linear(Module):
    """Phase 205: Dense Linear Transformation Y = X @ W.T + b."""
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Kaiming uniform initialization
        k = 1.0 / math.sqrt(in_features)
        w_init = np.random.uniform(-k, k, size=(out_features, in_features)).astype(np.float32)
        self.weight = Parameter(knp.array(w_init))

        if bias:
            b_init = np.random.uniform(-k, k, size=(out_features,)).astype(np.float32)
            self.bias: Optional[Parameter] = Parameter(knp.array(b_init))
        else:
            self.bias = None

    def forward(self, x: NDArray) -> NDArray:
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out

class Conv2d(Module):
    """Phase 206: 2D Convolution layer accelerated via im2col and GEMM."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]] = 1, padding: Union[int, Tuple[int, int]] = 0, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = (stride, stride) if isinstance(stride, int) else stride
        self.padding = (padding, padding) if isinstance(padding, int) else padding

        kh, kw = self.kernel_size
        k = 1.0 / math.sqrt(in_channels * kh * kw)
        w_init = np.random.uniform(-k, k, size=(out_channels, in_channels * kh * kw)).astype(np.float32)
        self.weight = Parameter(knp.array(w_init))

        if bias:
            b_init = np.random.uniform(-k, k, size=(out_channels,)).astype(np.float32)
            self.bias: Optional[Parameter] = Parameter(knp.array(b_init))
        else:
            self.bias = None

    def forward(self, x: NDArray) -> NDArray:
        N, C, H, W = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        # Track B: High-performance im2col
        cols = knp.linalg.im2col(x, kernel_size=(kh, kw), stride=(sh, sw), padding=(ph, pw))
        out_cols = cols @ self.weight.T
        if self.bias is not None:
            out_cols = out_cols + self.bias

        out_h = (H + 2 * ph - kh) // sh + 1
        out_w = (W + 2 * pw - kw) // sw + 1
        # Reshape to (N, out_h, out_w, C_out) then permute to (N, C_out, out_h, out_w)
        out_4d = out_cols.reshape([N, out_h, out_w, self.out_channels])
        return out_4d.transpose([0, 3, 1, 2])

class ReLU(Module):
    """Phase 207: Rectified Linear Unit."""
    def forward(self, x: NDArray) -> NDArray:
        mask = x.greater_than_scalar(0.0).astype(x.dtype, False)
        res = x * mask
        if x.requires_grad:
            from .autograd import is_grad_enabled, ReluBackward
            if is_grad_enabled():
                res.requires_grad = True
                res._grad_fn = ReluBackward(x)
        return res

class GELU(Module):
    """Phase 207: Gaussian Error Linear Unit."""
    def forward(self, x: NDArray) -> NDArray:
        x_np = x.to_numpy()
        res_np = 0.5 * x_np * (1.0 + np.vectorize(math.erf)(x_np / math.sqrt(2.0)))
        res = knp.array(res_np, dtype=x.dtype, requires_grad=x.requires_grad)
        if x.requires_grad:
            from .autograd import is_grad_enabled, GeluBackward
            if is_grad_enabled():
                res._grad_fn = GeluBackward(x)
        return res

class SiLU(Module):
    """Phase 207: Sigmoid Linear Unit (Swish)."""
    def forward(self, x: NDArray) -> NDArray:
        x_np = x.to_numpy()
        sig = 1.0 / (1.0 + np.exp(-x_np))
        res_np = x_np * sig
        res = knp.array(res_np, dtype=x.dtype, requires_grad=x.requires_grad)
        if x.requires_grad:
            from .autograd import is_grad_enabled, SiluBackward
            if is_grad_enabled():
                res._grad_fn = SiluBackward(x)
        return res

class Sigmoid(Module):
    """Phase 207: Sigmoid Activation."""
    def forward(self, x: NDArray) -> NDArray:
        x_np = x.to_numpy()
        res_np = 1.0 / (1.0 + np.exp(-x_np))
        res = knp.array(res_np, dtype=x.dtype, requires_grad=x.requires_grad)
        if x.requires_grad:
            from .autograd import is_grad_enabled, SigmoidBackward
            if is_grad_enabled():
                res._grad_fn = SigmoidBackward(x, res)
        return res

class Tanh(Module):
    """Phase 207: Hyperbolic Tangent Activation."""
    def forward(self, x: NDArray) -> NDArray:
        x_np = x.to_numpy()
        res_np = np.tanh(x_np)
        res = knp.array(res_np, dtype=x.dtype, requires_grad=x.requires_grad)
        if x.requires_grad:
            from .autograd import is_grad_enabled, TanhBackward
            if is_grad_enabled():
                res._grad_fn = TanhBackward(x, res)
        return res

class LayerNorm(Module):
    """Phase 208: Layer Normalization over last dimension."""
    def __init__(self, normalized_shape: Union[int, Tuple[int, ...]], eps: float = 1e-5):
        super().__init__()
        self.shape = (normalized_shape,) if isinstance(normalized_shape, int) else normalized_shape
        self.eps = float(eps)
        self.gamma = Parameter(knp.ones(self.shape, dtype="float32"))
        self.beta = Parameter(knp.zeros(self.shape, dtype="float32"))

    def forward(self, x: NDArray) -> NDArray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) * (x - mean)).mean(axis=-1, keepdims=True)
        x_norm = (x - mean) / (var.add_scalar(self.eps).sqrt())
        return x_norm * self.gamma + self.beta

class RMSNorm(Module):
    """Phase 208: Root-Mean-Square Normalization (LLaMA / Mistral architecture)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.gamma = Parameter(knp.ones((dim,), dtype="float32"))

    def forward(self, x: NDArray) -> NDArray:
        sq_mean = (x * x).mean(axis=-1, keepdims=True)
        rms = sq_mean.add_scalar(self.eps).sqrt()
        return (x / rms) * self.gamma

class Embedding(Module):
    """Phase 209: Dense Token Embedding lookup table."""
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        w_init = np.random.randn(num_embeddings, embedding_dim).astype(np.float32) * 0.02
        self.weight = Parameter(knp.array(w_init))

    def forward(self, indices: Any) -> NDArray:
        # Fancy indexing lookup
        idx_np = np.asarray(indices).astype(int)
        w_np = self.weight.to_numpy()
        emb_np = w_np[idx_np]
        return knp.array(emb_np, dtype="float32", requires_grad=self.weight.requires_grad)

class MultiheadAttention(Module):
    """Phase 209: Multi-Head Scaled Dot-Product Attention with Causal Masking."""
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(embed_dim, embed_dim)
        self.v_proj = Linear(embed_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def forward(self, x: NDArray, causal: bool = False) -> NDArray:
        # x: (batch_size, seq_len, embed_dim)
        B, S, D = x.shape
        H = self.num_heads
        d = self.head_dim

        q = self.q_proj(x).reshape([B, S, H, d]).transpose([0, 2, 1, 3])  # (B, H, S, d)
        k = self.k_proj(x).reshape([B, S, H, d]).transpose([0, 2, 1, 3])  # (B, H, S, d)
        v = self.v_proj(x).reshape([B, S, H, d]).transpose([0, 2, 1, 3])  # (B, H, S, d)

        # Scaled dot product: Q @ K.T / sqrt(d)
        scores = q.matmul(k.transpose([0, 1, 3, 2])).multiply_scalar(1.0 / math.sqrt(d))

        if causal:
            # Apply upper triangular mask (-inf above diagonal)
            scores_np = scores.to_numpy()
            mask = np.triu(np.full((S, S), -1e9, dtype=np.float32), k=1)
            scores_np = scores_np + mask
            scores = knp.array(scores_np, dtype="float32")

        # Softmax over last dimension
        scores_np = scores.to_numpy()
        scores_np -= np.max(scores_np, axis=-1, keepdims=True)
        exp_s = np.exp(scores_np)
        attn_weights_np = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        attn_weights = knp.array(attn_weights_np, dtype="float32")

        # (B, H, S, S) @ (B, H, S, d) -> (B, H, S, d)
        context = attn_weights.matmul(v)
        # Transpose back: (B, S, H, d) -> (B, S, D)
        context = context.transpose([0, 2, 1, 3]).reshape([B, S, D])
        return self.out_proj(context)

class Sequential(Module):
    """Phase 205: Chains modules together sequentially."""
    def __init__(self, *modules: Module):
        super().__init__()
        for i, m in enumerate(modules):
            setattr(self, f"layer_{i}", m)
        self._layer_list = list(modules)

    def forward(self, x: Any) -> Any:
        for m in self._layer_list:
            x = m(x)
        return x


class GCNConv(Module):
    """
    Phase 240: Graph Convolutional Network (GCN) layer.
    Computes Out = A_hat @ (X @ W) + bias using native sparse SpMM.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True, add_self_loops: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.add_self_loops = add_self_loops

        # Xavier Glorot uniform weight initialization
        scale = math.sqrt(2.0 / (in_features + out_features))
        w_data = np.random.uniform(-scale, scale, (in_features, out_features)).astype(np.float32)
        self.weight = Parameter(knp.array(w_data, dtype="float32"))

        if bias:
            b_data = np.zeros((out_features,), dtype=np.float32)
            self.bias = Parameter(knp.array(b_data, dtype="float32"))
        else:
            self.bias = None

    def forward(self, x: NDArray, edge_index_or_adj: Any) -> NDArray:
        from openkl.sparse import csr_matrix, gcn_norm, spmm
        if isinstance(edge_index_or_adj, csr_matrix):
            adj = edge_index_or_adj
        else:
            adj = csr_matrix(edge_index_or_adj)

        a_norm = gcn_norm(adj, add_self_loops=self.add_self_loops)

        # 1. Feature linear transformation: X @ W
        hw = x.matmul(self.weight)

        # 2. Graph propagation via sparse SpMM: A_hat @ (X @ W)
        out = spmm(a_norm, hw)

        # 3. Add optional bias
        if self.bias is not None:
            out = out + self.bias
        return out


# ==============================================================================
# Track H: Transformer Acceleration, FlashAttention, RoPE, KV-Cache & LLM Serving
# ==============================================================================

class FlashAttention(Module):
    """
    Phase 241: Fused Memory-Efficient FlashAttention (FlashAttention-2/3 Algorithm).
    Computes scaled dot-product attention via online softmax tiling in O(N) memory,
    bypassing the O(N^2) memory bandwidth bottleneck.
    """
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        causal: bool = True,
        dropout: float = 0.0,
        softcap: float = 0.0,
        bias: bool = False
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.dropout = dropout
        self.softcap = softcap

        self.q_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = Linear(embed_dim, embed_dim, bias=bias)

    def forward(
        self,
        x: NDArray,
        causal: Optional[bool] = None,
        rotary_emb: Optional['RotaryEmbedding'] = None
    ) -> NDArray:
        from . import _openkl
        B, S, D = x.shape
        H = self.num_heads
        d = self.head_dim

        q = self.q_proj(x).reshape([B, S, H, d]).transpose([0, 2, 1, 3])  # [B, H, S, d]
        k = self.k_proj(x).reshape([B, S, H, d]).transpose([0, 2, 1, 3])  # [B, H, S, d]
        v = self.v_proj(x).reshape([B, S, H, d]).transpose([0, 2, 1, 3])  # [B, H, S, d]

        if rotary_emb is not None:
            q = rotary_emb(q)
            k = rotary_emb(k)

        config = _openkl.FlashAttentionConfig()
        config.scale = 1.0 / math.sqrt(d)
        config.is_causal = self.causal if causal is None else causal
        config.dropout_p = self.dropout
        config.softcap = self.softcap
        config.block_r = 32
        config.block_c = 32

        fwd_res = _openkl.flash_attention_forward(q._handle, k._handle, v._handle, config)
        out_arr = NDArray(fwd_res.output)  # [B, H, S, d]

        # Reshape to [B, S, D]
        context = out_arr.transpose([0, 2, 1, 3]).reshape([B, S, D])
        return self.out_proj(context)


class RotaryEmbedding(Module):
    """
    Phase 242: Rotary Position Embedding (RoPE).
    Precomputes complex exponential rotation tables and applies rotation to Q/K tensors.
    """
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0, scale: float = 1.0):
        super().__init__()
        from . import _openkl
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.scale = scale

        freqs = _openkl.compute_rope_freqs(max_seq_len, dim, base, scale)
        self.cos = NDArray(freqs.cos)
        self.sin = NDArray(freqs.sin)

    def forward(self, x: NDArray, mode: str = "split_half") -> NDArray:
        from . import _openkl
        rotated = _openkl.apply_rotary_pos_emb(x._handle, self.cos._handle, self.sin._handle, mode)
        return NDArray(rotated, requires_grad=x.requires_grad)


def apply_rotary_pos_emb(x: NDArray, cos: NDArray, sin: NDArray, mode: str = "split_half") -> NDArray:
    """Phase 242: Functional interface to apply RoPE rotation."""
    from . import _openkl
    return NDArray(_openkl.apply_rotary_pos_emb(x._handle, cos._handle, sin._handle, mode), requires_grad=x.requires_grad)


def alibi_bias(num_heads: int, seq_len_q: int, seq_len_k: int, causal: bool = True) -> NDArray:
    """Phase 242: Functional interface to compute ALiBi head slopes and biases."""
    from . import _openkl
    return NDArray(_openkl.compute_alibi_bias(num_heads, seq_len_q, seq_len_k, causal))


class PagedKVCache:
    """
    Phase 243: Paged Virtual Memory Key-Value Cache.
    Allocates non-contiguous physical blocks with a per-sequence BlockTable,
    enabling dynamic token appending, prefix caching (prompt sharing), and paged decode FlashAttention.
    """
    def __init__(
        self,
        num_blocks: int = 512,
        block_size: int = 16,
        num_heads: int = 32,
        head_dim: int = 64,
        dtype: str = "float32"
    ):
        from . import _openkl
        config = _openkl.PagedCacheConfig()
        config.num_blocks = num_blocks
        config.block_size = block_size
        config.num_heads = num_heads
        config.head_dim = head_dim
        self._handle = _openkl.PagedKVCache(config)
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim

    def create_sequence(self) -> int:
        return self._handle.create_sequence()

    def free_sequence(self, seq_id: int) -> None:
        self._handle.free_sequence(seq_id)

    def fork_sequence(self, parent_seq_id: int) -> int:
        """Zero-copy prompt / prefix sharing (Copy-On-Write block referencing)."""
        return self._handle.fork_sequence(parent_seq_id)

    def append_token(self, seq_id: int, key_token: NDArray, val_token: NDArray) -> None:
        self._handle.append_token(seq_id, key_token._handle, val_token._handle)

    def append_sequence(self, seq_id: int, keys: NDArray, values: NDArray) -> None:
        self._handle.append_sequence(seq_id, keys._handle, values._handle)

    def get_seq_length(self, seq_id: int) -> int:
        return self._handle.get_seq_length(seq_id)

    def get_block_table(self, seq_id: int) -> List[int]:
        return self._handle.get_block_table(seq_id)

    def num_free_blocks(self) -> int:
        return self._handle.num_free_blocks()

    def decode_attention(self, query: NDArray, seq_ids: List[int], scale: float = 0.0) -> NDArray:
        """Single-query decode attention across paged physical memory blocks."""
        out = self._handle.paged_attention_decode(query._handle, seq_ids, scale)
        return NDArray(out)


class QuantizedKVCache:
    """
    Phase 244: Quantized Paged KV Cache (INT8 / FP8) with Streaming Dequantization.
    Compresses key-value pools to 8-bit storage, achieving 50%-75% memory footprint reduction.
    """
    def __init__(
        self,
        num_blocks: int = 512,
        block_size: int = 16,
        num_heads: int = 32,
        head_dim: int = 64,
        quant_mode: str = "INT8"
    ):
        from . import _openkl
        config = _openkl.PagedCacheConfig()
        config.num_blocks = num_blocks
        config.block_size = block_size
        config.num_heads = num_heads
        config.head_dim = head_dim

        q_enum = _openkl.CacheQuantMode.INT8
        if quant_mode.upper() == "FP8_E4M3":
            q_enum = _openkl.CacheQuantMode.FP8_E4M3
        elif quant_mode.upper() == "FP8_E5M2":
            q_enum = _openkl.CacheQuantMode.FP8_E5M2

        self._handle = _openkl.QuantizedPagedKVCache(config, q_enum)

    def create_sequence(self) -> int:
        return self._handle.create_sequence()

    def free_sequence(self, seq_id: int) -> None:
        self._handle.free_sequence(seq_id)

    def fork_sequence(self, parent_seq_id: int) -> int:
        return self._handle.fork_sequence(parent_seq_id)

    def append_token(self, seq_id: int, key_token: NDArray, val_token: NDArray) -> None:
        self._handle.append_token_quantized(seq_id, key_token._handle, val_token._handle)

    def get_seq_length(self, seq_id: int) -> int:
        return self._handle.get_seq_length(seq_id)

    def compression_ratio(self) -> float:
        return self._handle.compression_ratio()

    def decode_attention(self, query: NDArray, seq_ids: List[int], scale: float = 0.0) -> NDArray:
        out = self._handle.paged_attention_decode_quantized(query._handle, seq_ids, scale)
        return NDArray(out)


class SwiGLU(Module):
    """
    Phase 245: Fused SwiGLU Feed-Forward Network.
    Computes Y = (Linear_gate(X) * silu(Linear_up(X))) @ W_down.T + b_down
    in a cache-blocked single memory pass.
    """
    def __init__(self, in_features: int, hidden_dim: int, out_features: Optional[int] = None, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features or in_features

        k = 1.0 / math.sqrt(in_features)
        w_gate = np.random.uniform(-k, k, (hidden_dim, in_features)).astype(np.float32)
        w_up = np.random.uniform(-k, k, (hidden_dim, in_features)).astype(np.float32)
        w_down = np.random.uniform(-k, k, (self.out_features, hidden_dim)).astype(np.float32)

        self.w_gate = Parameter(knp.array(w_gate))
        self.w_up = Parameter(knp.array(w_up))
        self.w_down = Parameter(knp.array(w_down))

        if bias:
            b_down = np.zeros((self.out_features,), dtype=np.float32)
            self.b_down: Optional[Parameter] = Parameter(knp.array(b_down))
        else:
            self.b_down = None

    def forward(self, x: NDArray) -> NDArray:
        from . import _openkl
        bd_handle = self.b_down._handle if self.b_down is not None else None
        res = _openkl.fused_swiglu(x._handle, self.w_gate._handle, self.w_up._handle, self.w_down._handle, bd_handle)
        return NDArray(res)


class GeGLU(Module):
    """
    Phase 245: Fused GeGLU Feed-Forward Network.
    Computes Y = (Linear_gate(X) * gelu(Linear_up(X))) @ W_down.T + b_down.
    """
    def __init__(self, in_features: int, hidden_dim: int, out_features: Optional[int] = None, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features or in_features

        k = 1.0 / math.sqrt(in_features)
        w_gate = np.random.uniform(-k, k, (hidden_dim, in_features)).astype(np.float32)
        w_up = np.random.uniform(-k, k, (hidden_dim, in_features)).astype(np.float32)
        w_down = np.random.uniform(-k, k, (self.out_features, hidden_dim)).astype(np.float32)

        self.w_gate = Parameter(knp.array(w_gate))
        self.w_up = Parameter(knp.array(w_up))
        self.w_down = Parameter(knp.array(w_down))

        if bias:
            b_down = np.zeros((self.out_features,), dtype=np.float32)
            self.b_down: Optional[Parameter] = Parameter(knp.array(b_down))
        else:
            self.b_down = None

    def forward(self, x: NDArray) -> NDArray:
        from . import _openkl
        bd_handle = self.b_down._handle if self.b_down is not None else None
        res = _openkl.fused_geglu(x._handle, self.w_gate._handle, self.w_up._handle, self.w_down._handle, bd_handle)
        return NDArray(res)


class SpeculativeDecoder:
    """
    Phase 245: Vectorized Speculative Decoding Verification Engine.
    Executes parallel rejection sampling for candidate tokens proposed by a small draft model.
    """
    @staticmethod
    def verify(
        target_logits: NDArray,
        draft_tokens: List[int],
        draft_probs: List[float],
        temperature: float = 1.0,
        random_seed: int = 0
    ) -> Dict[str, Any]:
        from . import _openkl
        res = _openkl.speculative_verify(target_logits._handle, draft_tokens, draft_probs, temperature, random_seed)
        return {
            "num_accepted": res.num_accepted,
            "accepted_tokens": res.accepted_tokens,
            "bonus_token": res.bonus_token,
            "acceptance_rate": res.acceptance_rate
        }


class TransformerBlock(Module):
    """
    Phase 245: Complete LLM Transformer Block.
    Composes RMSNorm, FlashAttention with RoPE, residual connection, RMSNorm, SwiGLU MLP, and residual connection.
    """
    def __init__(self, embed_dim: int, num_heads: int, hidden_dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim, eps=eps)
        self.attn = FlashAttention(embed_dim, num_heads, causal=True)
        self.rotary = RotaryEmbedding(embed_dim // num_heads)
        self.norm2 = RMSNorm(embed_dim, eps=eps)
        self.mlp = SwiGLU(embed_dim, hidden_dim)

    def forward(self, x: NDArray) -> NDArray:
        # Pre-LN Self-Attention
        h = x + self.attn(self.norm1(x), rotary_emb=self.rotary)
        # Pre-LN Fused SwiGLU MLP
        out = h + self.mlp(self.norm2(h))
        return out


class SpatialCrossAttention(Module):
    """
    Phase 268: Spatial Multi-Head Cross-Attention Layer.
    Projects spatial query tokens against conditioning context tokens.
    """
    def __init__(self, embed_dim: int, num_heads: int, context_dim: Optional[int] = None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.context_dim = context_dim or embed_dim
        self.q_proj = Linear(embed_dim, embed_dim)
        self.k_proj = Linear(self.context_dim, embed_dim)
        self.v_proj = Linear(self.context_dim, embed_dim)
        self.out_proj = Linear(embed_dim, embed_dim)

    def forward(self, x: NDArray, context: Optional[NDArray] = None, mask: Optional[NDArray] = None) -> NDArray:
        from .diffusion.attention import spatial_cross_attention, spatial_self_attention
        if context is None:
            q = self.q_proj(x)
            attn_out = spatial_self_attention(q, self.num_heads, mask=mask)
            return self.out_proj(attn_out)
        else:
            q = self.q_proj(x)
            k = self.k_proj(context)
            v = self.v_proj(context)
            attn_out = spatial_cross_attention(q, k, v, self.num_heads, mask=mask)
            return self.out_proj(attn_out)


class PatchEmbed(Module):
    """
    Phase 269: Image Patch Embedding Layer for Vision and Diffusion Transformers (ViT / DiT).
    """
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        patch_dim = in_channels * patch_size * patch_size
        self.proj = Linear(patch_dim, embed_dim)

    def forward(self, x: NDArray) -> NDArray:
        from .diffusion.patchify import patchify_2d
        patches = patchify_2d(x, self.patch_size, self.patch_size, channels_first=True)
        return self.proj(patches)


class DiTBlock(Module):
    """
    Phase 268/270: Diffusion Transformer (DiT) Block with Adaptive LayerNorm (adaLN-Zero) Modulation.
    """
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attn = SpatialCrossAttention(embed_dim, num_heads)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.fc1 = Linear(embed_dim, hidden_dim)
        self.act = GELU()
        self.fc2 = Linear(hidden_dim, embed_dim)
        self.adaLN_modulation = Linear(embed_dim, 6 * embed_dim)

    def forward(self, x: NDArray, c: NDArray) -> NDArray:
        from .diffusion.attention import adaln_modulate, gated_residual
        mod = self.adaLN_modulation(c)
        D = self.embed_dim
        gamma1 = mod[:, 0*D:1*D]
        beta1  = mod[:, 1*D:2*D]
        alpha1 = mod[:, 2*D:3*D]
        gamma2 = mod[:, 3*D:4*D]
        beta2  = mod[:, 4*D:5*D]
        alpha2 = mod[:, 5*D:6*D]

        # 1. Modulated Self-Attention branch
        norm_x = adaln_modulate(x, gamma1, beta1)
        attn_out = self.attn(norm_x)
        h = gated_residual(x, attn_out, alpha1)

        # 2. Modulated MLP branch
        norm_h = adaln_modulate(h, gamma2, beta2)
        mlp_out = self.fc2(self.act(self.fc1(norm_h)))
        out = gated_residual(h, mlp_out, alpha2)
        return out


class QuantizedLinear(Module):
    """
    Phase 275: Quantized Linear Layer with AWQ / GPTQ low-bit weight representation (INT4, INT3, INT2).
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        group_size: int = 128,
        method: str = "awq",
        bias: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.method = method
        self.weights = None
        self._has_bias = bias

    @classmethod
    def from_float(
        cls,
        linear_module: "Linear",
        method: str = "awq",
        calib_data: Optional[NDArray] = None,
        bits: int = 4,
        group_size: int = 128,
        **kwargs,
    ) -> "QuantizedLinear":
        """
        Quantize a float32 Linear layer into a QuantizedLinear layer using AWQ or GPTQ.
        """
        from .quant.awq import awq_quantize_layer
        from .quant.gptq import gptq_quantize_layer
        from .quant.loader import QuantizedLinearWeights

        W = linear_module.weight
        q_layer = cls(
            in_features=linear_module.in_features,
            out_features=linear_module.out_features,
            bits=bits,
            group_size=group_size,
            method=method,
            bias=(linear_module.bias is not None),
        )

        if calib_data is None:
            from .numpy.random import randn
            calib_data = randn(16, linear_module.in_features, dtype="float32")

        if method.lower() == "awq":
            res = awq_quantize_layer(W, calib_data, bits=bits, group_size=group_size, **kwargs)
        elif method.lower() == "gptq":
            res = gptq_quantize_layer(W, calib_data, bits=bits, group_size=group_size, **kwargs)
        else:
            raise ValueError(f"Unsupported quantization method: {method} (expected 'awq' or 'gptq')")

        qw = QuantizedLinearWeights(
            qweight=res.qweight,
            scales=res.scales,
            zeros=res.zeros,
            bias=linear_module.bias,
            in_features=linear_module.in_features,
            out_features=linear_module.out_features,
            bits=bits,
            group_size=group_size,
            method=method,
        )
        q_layer.weights = qw
        return q_layer

    def forward(self, x: NDArray) -> NDArray:
        if self.weights is None:
            raise RuntimeError("QuantizedLinear has no quantized weights initialized.")
        from .quant.loader import quantized_linear_forward
        return quantized_linear_forward(x, self.weights)


def __getattr__(name: str) -> Any:
    if name == "MambaBlock":
        from .mamba.block import MambaBlock
        return MambaBlock
    raise AttributeError(f"module 'openkl.nn' has no attribute '{name}'")




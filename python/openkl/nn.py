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


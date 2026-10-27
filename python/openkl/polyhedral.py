"""Symbolic Dynamic Shapes & Lossless Polyhedral Kernel Fusion.
Parameterizes affine loop bounds across dynamic shapes (Batch, Seq) with zero recompilations.
"""

from typing import List, Tuple, Union, Dict, Any, Optional
import numpy as np
from ._openkl import (
    FusedOpType,
    SymbolicGraph as _NativeSymbolicGraph,
    ParameterizedFusedKernel as _NativeParameterizedFusedKernel,
    SymbolicFusionEngine as _NativeSymbolicFusionEngine,
)


class SymbolicTensor:
    """Represents a symbolic tensor variable or intermediate operation output in a dynamic graph."""

    def __init__(self, name: str, shape: Tuple[Union[str, int], ...], graph: "SymbolicGraph"):
        self.name = name
        self.shape = shape
        self.graph = graph

    def relu(self) -> "SymbolicTensor":
        op_id = self.graph.native_graph.add_op(
            FusedOpType.ReLU, [self.name], list(self.shape)
        )
        return SymbolicTensor(op_id, self.shape, self.graph)

    def gelu(self) -> "SymbolicTensor":
        op_id = self.graph.native_graph.add_op(
            FusedOpType.GELU, [self.name], list(self.shape)
        )
        return SymbolicTensor(op_id, self.shape, self.graph)

    def silu(self) -> "SymbolicTensor":
        op_id = self.graph.native_graph.add_op(
            FusedOpType.SiLU, [self.name], list(self.shape)
        )
        return SymbolicTensor(op_id, self.shape, self.graph)

    def __add__(self, other: Union["SymbolicTensor", float, List[float]]) -> "SymbolicTensor":
        if isinstance(other, SymbolicTensor):
            op_id = self.graph.native_graph.add_op(
                FusedOpType.Add, [self.name, other.name], list(self.shape)
            )
            return SymbolicTensor(op_id, self.shape, self.graph)
        elif isinstance(other, (list, np.ndarray)):
            bias = list(other) if isinstance(other, list) else list(other.flatten())
            op_id = self.graph.native_graph.add_op(
                FusedOpType.BiasAdd, [self.name], list(self.shape), [], bias
            )
            return SymbolicTensor(op_id, self.shape, self.graph)
        else:
            raise TypeError(f"Unsupported operand type for +: {type(other)}")

    def linear(self, weights: np.ndarray, bias: Optional[np.ndarray] = None) -> "SymbolicTensor":
        w_list = list(weights.flatten().astype(np.float32))
        b_list = list(bias.flatten().astype(np.float32)) if bias is not None else []
        out_features = weights.shape[0] if weights.ndim == 2 else len(weights)
        new_shape = list(self.shape[:-1]) + [out_features]
        op_id = self.graph.native_graph.add_op(
            FusedOpType.Linear, [self.name], new_shape, w_list, b_list
        )
        return SymbolicTensor(op_id, tuple(new_shape), self.graph)


class SymbolicGraph:
    """Polyhedral Symbolic Computation Graph."""

    def __init__(self):
        self.native_graph = _NativeSymbolicGraph()
        self._placeholders: Dict[str, SymbolicTensor] = {}

    def placeholder(self, name: str, shape: Tuple[Union[str, int], ...]) -> SymbolicTensor:
        self.native_graph.add_placeholder(name, list(shape))
        t = SymbolicTensor(name, shape, self)
        self._placeholders[name] = t
        return t


class SymbolicFusionEngine:
    """Compiles symbolic graphs into parameterized polyhedral kernels with 0 recompilations."""

    def __init__(self):
        self._engine = _NativeSymbolicFusionEngine()

    def compile(self, target_tensor_or_graph: Union[SymbolicTensor, SymbolicGraph]):
        if isinstance(target_tensor_or_graph, SymbolicTensor):
            native_g = target_tensor_or_graph.graph.native_graph
        elif isinstance(target_tensor_or_graph, SymbolicGraph):
            native_g = target_tensor_or_graph.native_graph
        else:
            raise ValueError("Expected SymbolicTensor or SymbolicGraph")
        return self._engine.compile(native_g)

    @property
    def total_compilations(self) -> int:
        return self._engine.total_compilations

    @property
    def total_recompilations(self) -> int:
        return self._engine.total_recompilations


_DEFAULT_GRAPH = SymbolicGraph()


def placeholder(name: str = "x", shape: Tuple[Union[str, int], ...] = ("Batch", 4096)) -> SymbolicTensor:
    """Constructs a symbolic dynamic-shape placeholder tensor."""
    return _DEFAULT_GRAPH.placeholder(name, shape)

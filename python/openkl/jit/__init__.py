"""
OpenKL JIT Compilation, Kernel Fusion & Computational Graph Engine (Track J, Phases 251–255).
Provides symbolic tracing, loop fusion, static memory planning, and the @compile / knp.jit decorators.
"""

import functools
from typing import Callable, Any, Dict, Tuple, List, Union, Optional
import numpy as _np

try:
    from .. import _openkl
    from ..ndarray import NDArray
except (ImportError, ValueError):
    import _openkl
    from openkl.ndarray import NDArray

# Re-export C++ core JIT symbols
GraphIR = _openkl.GraphIR
FusionPass = _openkl.FusionPass
StaticMemoryPlanner = _openkl.StaticMemoryPlanner
CompiledKernel = _openkl.CompiledKernel
JITCompiler = _openkl.JITCompiler
JITOpCode = _openkl.JITOpCode
FusionPattern = _openkl.FusionPattern


class TracerNode:
    """
    Symbolic tracing variable representing a node in the JIT computational graph.
    Overloads all mathematical operators to construct the GraphIR during Python execution.
    """
    def __init__(self, graph: GraphIR, node_id: int, shape: List[int], dtype: Any = _openkl.DataType.Float32):
        self.graph = graph
        self.node_id = node_id
        self.shape = list(shape)
        self.dtype = dtype

    def __add__(self, other: Any) -> 'TracerNode':
        return _trace_binary(self, other, JITOpCode.Add)

    def __radd__(self, other: Any) -> 'TracerNode':
        return _trace_binary(other, self, JITOpCode.Add)

    def __sub__(self, other: Any) -> 'TracerNode':
        return _trace_binary(self, other, JITOpCode.Sub)

    def __rsub__(self, other: Any) -> 'TracerNode':
        return _trace_binary(other, self, JITOpCode.Sub)

    def __mul__(self, other: Any) -> 'TracerNode':
        return _trace_binary(self, other, JITOpCode.Mul)

    def __rmul__(self, other: Any) -> 'TracerNode':
        return _trace_binary(other, self, JITOpCode.Mul)

    def __truediv__(self, other: Any) -> 'TracerNode':
        return _trace_binary(self, other, JITOpCode.Div)

    def __rtruediv__(self, other: Any) -> 'TracerNode':
        return _trace_binary(other, self, JITOpCode.Div)

    def __mod__(self, other: Any) -> 'TracerNode':
        return _trace_binary(self, other, JITOpCode.Mod)

    def __pow__(self, other: Any) -> 'TracerNode':
        return _trace_binary(self, other, JITOpCode.Pow)

    def __neg__(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Neg)

    def __abs__(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Abs)

    def exp(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Exp)

    def log(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Log)

    def sqrt(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Sqrt)

    def sin(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Sin)

    def cos(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Cos)

    def tanh(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Tanh)

    def relu(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Relu)

    def gelu(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Gelu)

    def silu(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Silu)

    def sigmoid(self) -> 'TracerNode':
        return _trace_unary(self, JITOpCode.Sigmoid)

    def sum(self) -> 'TracerNode':
        return _trace_reduction(self, JITOpCode.Sum)

    def mean(self) -> 'TracerNode':
        return _trace_reduction(self, JITOpCode.Mean)

    def min(self) -> 'TracerNode':
        return _trace_reduction(self, JITOpCode.Min)

    def max(self) -> 'TracerNode':
        return _trace_reduction(self, JITOpCode.Max)


def _ensure_tracer(graph: GraphIR, val: Any, ref_shape: List[int]) -> TracerNode:
    if isinstance(val, TracerNode):
        return val
    # Numeric scalar constant
    c_id = graph.add_constant(float(val), ref_shape, _openkl.DataType.Float32)
    return TracerNode(graph, c_id, ref_shape, _openkl.DataType.Float32)


def _trace_binary(a: Any, b: Any, op: JITOpCode) -> TracerNode:
    ref_shape = a.shape if isinstance(a, TracerNode) else (b.shape if isinstance(b, TracerNode) else [1])
    graph = a.graph if isinstance(a, TracerNode) else b.graph
    node_a = _ensure_tracer(graph, a, ref_shape)
    node_b = _ensure_tracer(graph, b, ref_shape)
    out_id = graph.add_op(op, [node_a.node_id, node_b.node_id], ref_shape, _openkl.DataType.Float32)
    return TracerNode(graph, out_id, ref_shape, _openkl.DataType.Float32)


def _trace_unary(a: TracerNode, op: JITOpCode) -> TracerNode:
    out_id = a.graph.add_op(op, [a.node_id], a.shape, a.dtype)
    return TracerNode(a.graph, out_id, a.shape, a.dtype)


def _trace_reduction(a: TracerNode, op: JITOpCode) -> TracerNode:
    out_id = a.graph.add_op(op, [a.node_id], [1], a.dtype)
    return TracerNode(a.graph, out_id, [1], a.dtype)


# Free mathematical functions compatible with TracerNode, NDArray, and numpy arrays
def exp(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.exp()
    if isinstance(x, NDArray):
        return x.exp()
    return _np.exp(x)

def log(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.log()
    if isinstance(x, NDArray):
        return x.log()
    return _np.log(x)

def sqrt(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.sqrt()
    if isinstance(x, NDArray):
        return x.sqrt()
    return _np.sqrt(x)

def sin(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.sin()
    if isinstance(x, NDArray):
        return x.sin()
    return _np.sin(x)

def cos(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.cos()
    if isinstance(x, NDArray):
        return x.cos()
    return _np.cos(x)

def tanh(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.tanh()
    if isinstance(x, NDArray):
        return x.tanh()
    return _np.tanh(x)

def relu(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.relu()
    if isinstance(x, NDArray):
        from ..nn import ReLU
        return ReLU()(x)
    return _np.maximum(0.0, x)

def gelu(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.gelu()
    if isinstance(x, NDArray):
        from ..nn import GELU
        return GELU()(x)
    return 0.5 * x * (1.0 + _np.tanh(0.7978845608 * (x + 0.044715 * x**3)))

def silu(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.silu()
    if isinstance(x, NDArray):
        from ..nn import SiLU
        return SiLU()(x)
    return x / (1.0 + _np.exp(-x))

def sigmoid(x: Any) -> Any:
    if isinstance(x, TracerNode):
        return x.sigmoid()
    if isinstance(x, NDArray):
        from ..nn import Sigmoid
        return Sigmoid()(x)
    return 1.0 / (1.0 + _np.exp(-x))

def fma(a: Any, b: Any, c: Any) -> Any:
    if isinstance(a, TracerNode) or isinstance(b, TracerNode) or isinstance(c, TracerNode):
        ref = a if isinstance(a, TracerNode) else (b if isinstance(b, TracerNode) else c)
        graph = ref.graph
        na = _ensure_tracer(graph, a, ref.shape)
        nb = _ensure_tracer(graph, b, ref.shape)
        nc = _ensure_tracer(graph, c, ref.shape)
        out_id = graph.add_op(JITOpCode.FMA, [na.node_id, nb.node_id, nc.node_id], ref.shape, _openkl.DataType.Float32)
        return TracerNode(graph, out_id, ref.shape, _openkl.DataType.Float32)
    return a * b + c

def clamp(x: Any, min_val: float, max_val: float) -> Any:
    if isinstance(x, TracerNode):
        graph = x.graph
        n_min = _ensure_tracer(graph, min_val, x.shape)
        n_max = _ensure_tracer(graph, max_val, x.shape)
        out_id = graph.add_op(JITOpCode.Clamp, [x.node_id, n_min.node_id, n_max.node_id], x.shape, x.dtype)
        return TracerNode(graph, out_id, x.shape, x.dtype)
    if isinstance(x, NDArray):
        return x.clip(min_val, max_val)
    return _np.clip(x, min_val, max_val)

def where(cond: Any, x: Any, y: Any) -> Any:
    if isinstance(cond, TracerNode) or isinstance(x, TracerNode) or isinstance(y, TracerNode):
        ref = cond if isinstance(cond, TracerNode) else (x if isinstance(x, TracerNode) else y)
        graph = ref.graph
        nc = _ensure_tracer(graph, cond, ref.shape)
        nx = _ensure_tracer(graph, x, ref.shape)
        ny = _ensure_tracer(graph, y, ref.shape)
        out_id = graph.add_op(JITOpCode.Where, [nc.node_id, nx.node_id, ny.node_id], ref.shape, _openkl.DataType.Float32)
        return TracerNode(graph, out_id, ref.shape, _openkl.DataType.Float32)
    return _np.where(cond, x, y)


def _to_handle(val: Any) -> _openkl._NDArray:
    if isinstance(val, NDArray):
        return val._handle
    if hasattr(val, "_handle"):
        return val._handle
    if isinstance(val, _np.ndarray):
        from ..numpy import array as _knp_array
        return _knp_array(val, dtype="float32")._handle
    from ..numpy import array as _knp_array
    return _knp_array(val, dtype="float32")._handle


class CompiledFunction:
    """
    Callable wrapper caching specialized CompiledKernels per input shape/type signature.
    """
    def __init__(self, func: Callable, dynamic: bool = False, backend: str = "cpu"):
        self.func = func
        self.dynamic = dynamic
        self.backend = backend
        self._cache: Dict[Tuple, Tuple[CompiledKernel, bool]] = {}

    def __call__(self, *args, **kwargs) -> Any:
        sig = tuple(
            (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") else type(a)
            for a in args
        )

        if sig not in self._cache:
            # Trace and compile
            graph = GraphIR()
            tracer_args = []
            for i, arg in enumerate(args):
                if hasattr(arg, "shape"):
                    nid = graph.add_input(f"arg_{i}", list(arg.shape), _openkl.DataType.Float32)
                    tracer_args.append(TracerNode(graph, nid, list(arg.shape)))
                else:
                    tracer_args.append(arg)

            result = self.func(*tracer_args, **kwargs)
            is_tuple = isinstance(result, (tuple, list))
            if is_tuple:
                for res_elem in result:
                    if isinstance(res_elem, TracerNode):
                        graph.mark_output(res_elem.node_id)
            elif isinstance(result, TracerNode):
                graph.mark_output(result.node_id)
            else:
                raise ValueError(f"JIT traced function must return TracerNode or tuple of TracerNodes, got {type(result)}")

            kernel = JITCompiler.compile(graph)
            self._cache[sig] = (kernel, is_tuple)

        kernel, is_tuple = self._cache[sig]
        handles = [_to_handle(a) for a in args if hasattr(a, "shape")]

        if is_tuple:
            out_handles = kernel.execute(handles)
            return tuple(NDArray(h) for h in out_handles)
        else:
            out_handle = kernel.execute_single(handles)
            return NDArray(out_handle)

    def get_kernel(self, *args) -> Optional[CompiledKernel]:
        sig = tuple(
            (tuple(a.shape), str(a.dtype)) if hasattr(a, "shape") else type(a)
            for a in args
        )
        cached = self._cache.get(sig)
        return cached[0] if cached else None

    @property
    def num_specializations(self) -> int:
        return len(self._cache)


def compile(func: Optional[Callable] = None, *, dynamic: bool = False, backend: str = "cpu") -> Union[CompiledFunction, Callable[[Callable], CompiledFunction]]:
    """
    Compiles a Python mathematical expression into an optimized, fused OpenKL kernel.
    Can be used as a decorator `@okl.compile` or directly `f_jit = okl.compile(f)`.
    """
    def decorator(fn: Callable) -> CompiledFunction:
        compiled = CompiledFunction(fn, dynamic=dynamic, backend=backend)
        return functools.wraps(fn)(compiled)

    if func is not None:
        return decorator(func)
    return decorator


# Alias knp.jit
jit = compile

__all__ = [
    "GraphIR",
    "FusionPass",
    "StaticMemoryPlanner",
    "CompiledKernel",
    "JITCompiler",
    "JITOpCode",
    "FusionPattern",
    "TracerNode",
    "CompiledFunction",
    "compile",
    "jit",
    "exp",
    "log",
    "sqrt",
    "sin",
    "cos",
    "tanh",
    "relu",
    "gelu",
    "silu",
    "sigmoid",
    "fma",
    "clamp",
    "where"
]

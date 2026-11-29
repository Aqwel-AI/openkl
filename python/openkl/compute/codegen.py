"""
OpenKL Just-In-Time (JIT) Dynamic Shader & Kernel Code Generation Engine (openkl.codegen).

Provides dynamic JIT synthesis, compilation, and execution of fused filter-project-aggregate
pipelines for Apple Metal Shading Language (MSL), NVIDIA CUDA PTX/C++, and C++ SIMD CPU execution.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
from .. import _openkl

# Re-export core enums and classes
ShaderTarget = _openkl.ShaderTarget
AggOp = _openkl.AggOp
ASTNode = _openkl.ASTNode
AggSpec = _openkl.AggSpec
KernelSpec = _openkl.KernelSpec
KernelExecutionResult = _openkl.KernelExecutionResult
CodeGenEngine = _openkl.CodeGenEngine

# High-level target aliases
TARGET_AUTO = ShaderTarget.Auto
TARGET_METAL = ShaderTarget.MetalMSL
TARGET_CUDA = ShaderTarget.CUDAPTX
TARGET_CPU = ShaderTarget.CPPCStyle


def _resolve_target(target: Union[str, ShaderTarget]) -> ShaderTarget:
    if isinstance(target, ShaderTarget):
        return target
    t = str(target).lower().strip()
    if t in ("metal", "metal_msl", "msl", "apple", "gpu"):
        return ShaderTarget.MetalMSL
    elif t in ("cuda", "cuda_ptx", "ptx", "nv"):
        return ShaderTarget.CUDAPTX
    elif t in ("cpu", "cpp", "c++", "simd"):
        return ShaderTarget.CPPCStyle
    elif t in ("auto", "default"):
        return ShaderTarget.Auto
    else:
        raise ValueError(f"Unknown shader target: {target}")


def col(name: str) -> ASTNode:
    """Reference a table column in an AST expression."""
    return ASTNode.col(name)


def lit(val: Union[int, float, bool]) -> ASTNode:
    """Create a constant scalar literal node."""
    if isinstance(val, bool):
        return ASTNode.lit_bool(val)
    elif isinstance(val, int):
        return ASTNode.lit_int(val)
    else:
        return ASTNode.lit(float(val))


def select(cond: ASTNode, if_true: Union[ASTNode, float, int], if_false: Union[ASTNode, float, int]) -> ASTNode:
    """Branchless conditional expression: select(condition, val_if_true, val_if_false)."""
    t_node = if_true if isinstance(if_true, ASTNode) else lit(if_true)
    f_node = if_false if isinstance(if_false, ASTNode) else lit(if_false)
    return ASTNode.select(cond, t_node, f_node)


def sqrt(node: ASTNode) -> ASTNode:
    """Unary square root intrinsic."""
    return ASTNode.unary("sqrt", node)


def exp(node: ASTNode) -> ASTNode:
    """Unary exponential intrinsic."""
    return ASTNode.unary("exp", node)


def log(node: ASTNode) -> ASTNode:
    """Unary natural logarithm intrinsic."""
    return ASTNode.unary("log", node)


def abs_(node: ASTNode) -> ASTNode:
    """Unary absolute value intrinsic."""
    return ASTNode.unary("abs", node)


def sum_(expr: ASTNode, name: str = "sum") -> AggSpec:
    """Define a scalar sum reduction in the fused pipeline."""
    return AggSpec(name, AggOp.Sum, expr)


def min_(expr: ASTNode, name: str = "min") -> AggSpec:
    """Define a scalar minimum reduction in the fused pipeline."""
    return AggSpec(name, AggOp.Min, expr)


def max_(expr: ASTNode, name: str = "max") -> AggSpec:
    """Define a scalar maximum reduction in the fused pipeline."""
    return AggSpec(name, AggOp.Max, expr)


def count_(expr: Optional[ASTNode] = None, name: str = "count") -> AggSpec:
    """Define a scalar count reduction in the fused pipeline."""
    return AggSpec(name, AggOp.Count, expr)


def avg_(expr: ASTNode, name: str = "avg") -> AggSpec:
    """Define a scalar average reduction in the fused pipeline."""
    return AggSpec(name, AggOp.Avg, expr)


class CodeGenAccessor:
    """DataFrame accessor providing high-performance JIT fused kernel codegen (df.codegen)."""

    def __init__(self, df):
        self._df = df

    def compile(
        self,
        projections: Dict[str, ASTNode],
        filter_condition: Optional[ASTNode] = None,
        aggregates: Optional[List[AggSpec]] = None,
        target: Union[str, ShaderTarget] = "auto",
        fast_math: bool = True,
        unroll_factor: int = 1,
        kernel_name: str = "custom_fused_pipeline",
    ) -> KernelExecutionResult:
        """
        Compile and execute a fused pipeline directly on this DataFrame.

        Parameters
        ----------
        projections : Dict[str, ASTNode]
            Output column mappings: {output_name: AST expression}.
        filter_condition : Optional[ASTNode]
            Predicate expression for row filtering.
        aggregates : Optional[List[AggSpec]]
            List of scalar aggregations (sum_, min_, max_, count_, avg_).
        target : Union[str, ShaderTarget]
            'auto', 'metal', 'cuda', or 'cpu'.
        fast_math : bool
            Enable GPU fast-math flags.
        unroll_factor : int
            Loop unrolling degree.
        kernel_name : str
            Identifier for generated shader function.

        Returns
        -------
        KernelExecutionResult
            Contains projected DataFrame, scalar aggregates, generated shader source code,
            and profiling metrics (compile_time_ms, exec_time_ms, cache_hit).
        """
        spec = KernelSpec()
        spec.kernel_name = kernel_name
        spec.input_cols = list(self._df.columns)
        spec.filter_condition = filter_condition
        spec.projections = [(k, v) for k, v in projections.items()]
        spec.aggregates = aggregates or []
        spec.target = _resolve_target(target)
        spec.fast_math = fast_math
        spec.unroll_factor = unroll_factor

        res = CodeGenEngine.execute(spec, self._df._tbl)
        return res

    def fused(
        self,
        projections: Dict[str, ASTNode],
        filter_condition: Optional[ASTNode] = None,
        aggregates: Optional[List[AggSpec]] = None,
        target: Union[str, ShaderTarget] = "auto",
    ):
        """
        Execute fused filter-projection-aggregation returning a new DataFrame
        (and aggregate dictionary if aggregates are specified).
        """
        from ..core.dataframe import DataFrame

        res = self.compile(
            projections=projections,
            filter_condition=filter_condition,
            aggregates=aggregates,
            target=target,
        )
        out_df = DataFrame(res.projected_table)
        if aggregates:
            return out_df, res.aggregates
        return out_df

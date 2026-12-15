"""
OpenKL JIT Compilation & Custom Python UDF Execution Engine
===========================================================

Provides high-performance compilation for custom user-defined functions (UDFs)
over Series and DataFrames, eliminating Python GIL acquisition and row boxing overhead.

Backends
--------
1. **Apple Metal GPU Runtime JIT (`engine='metal'`)**:
   Transpiles Python lambda / function expressions into Metal Shading Language (MSL)
   compute kernels at runtime, compiling and dispatching directly to Apple Silicon GPU cores
   with zero memory copies over Unified Memory (UMA).
2. **Numba / LLVM CPU JIT (`engine='numba'`)**:
   Compiles scalar and multi-column row functions using Numba (`nogil=True`, `parallel=True`),
   executing across all CPU cores directly over contiguous 64-byte aligned buffers.
3. **Auto Dispatch (`engine='auto'`)**:
   Attempts Metal GPU JIT first for eligible mathematical expressions on Apple Silicon;
   falls back to Numba multi-core JIT; falls back to vectorized CPU execution.
"""

from __future__ import annotations

import ast
import inspect
import math
import re
import textwrap
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np

try:
    import numba
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

try:
    from .. import _openkl
except ImportError:
    import _openkl


# ==============================================================================
# AST Transpiler: Python Function -> Metal Shading Language (MSL) Expression
# ==============================================================================

class _MSLTranspiler(ast.NodeVisitor):
    """Translates a Python scalar AST expression into a C++/Metal MSL expression string."""

    BIN_OPS = {
        ast.Add: "+",
        ast.Sub: "-",
        ast.Mult: "*",
        ast.Div: "/",
        ast.Mod: "fmod",
    }

    UNARY_OPS = {
        ast.USub: "-",
        ast.UAdd: "+",
    }

    MATH_FUNCS = {
        "sin": "sin",
        "cos": "cos",
        "tan": "tan",
        "sqrt": "sqrt",
        "exp": "exp",
        "log": "log",
        "log10": "log10",
        "abs": "fabs",
        "fabs": "fabs",
        "floor": "floor",
        "ceil": "ceil",
        "pow": "pow",
    }

    def __init__(self, var_map: Dict[str, str]):
        self.var_map = var_map  # Map Python param name -> MSL variable name

    def visit_BinOp(self, node: ast.BinOp) -> str:
        left = self.visit(node.left)
        right = self.visit(node.right)
        op_type = type(node.op)

        if op_type is ast.Pow:
            return f"pow({left}, {right})"
        elif op_type is ast.Mod:
            return f"fmod({left}, {right})"
        elif op_type in self.BIN_OPS:
            op_sym = self.BIN_OPS[op_type]
            return f"({left} {op_sym} {right})"
        else:
            raise ValueError(f"Unsupported binary operator in Metal JIT: {op_type}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self.visit(node.operand)
        op_type = type(node.op)
        if op_type in self.UNARY_OPS:
            return f"{self.UNARY_OPS[op_type]}({operand})"
        raise ValueError(f"Unsupported unary operator in Metal JIT: {op_type}")

    def visit_Call(self, node: ast.Call) -> str:
        func_name = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr

        if func_name in self.MATH_FUNCS:
            msl_fn = self.MATH_FUNCS[func_name]
            args = [self.visit(arg) for arg in node.args]
            return f"{msl_fn}({', '.join(args)})"

        raise ValueError(f"Unsupported function call in Metal JIT: {func_name}")

    def visit_Compare(self, node: ast.Compare) -> str:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Only single comparisons are supported in Metal JIT")
        left = self.visit(node.left)
        right = self.visit(node.comparators[0])
        op = node.ops[0]

        op_map = {
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Eq: "==",
            ast.NotEq: "!=",
        }
        sym = op_map.get(type(op))
        if not sym:
            raise ValueError(f"Unsupported comparison operator: {type(op)}")
        return f"({left} {sym} {right} ? 1.0f : 0.0f)"

    def visit_IfExp(self, node: ast.IfExp) -> str:
        test = self.visit(node.test)
        body = self.visit(node.body)
        orelse = self.visit(node.orelse)
        return f"({test} ? {body} : {orelse})"

    def visit_Constant(self, node: ast.Constant) -> str:
        val = node.value
        if isinstance(val, (int, float)):
            f_str = f"{float(val)}f"
            return f_str
        elif isinstance(val, bool):
            return "1.0f" if val else "0.0f"
        raise ValueError(f"Unsupported constant type in Metal JIT: {type(val)}")

    def visit_Num(self, node: ast.Num) -> str:  # Python <=3.7 compat
        return f"{float(node.n)}f"

    def visit_Name(self, node: ast.Name) -> str:
        if node.id in self.var_map:
            return self.var_map[node.id]
        if node.id == "pi":
            return "3.141592653589793f"
        if node.id == "e":
            return "2.718281828459045f"
        raise ValueError(f"Unknown variable name in Metal JIT: {node.id}")

    def generic_visit(self, node: ast.AST) -> str:
        raise ValueError(f"Unsupported AST node in Metal JIT: {type(node).__name__}")


def transpile_to_msl(func: Callable, param_names: Optional[Sequence[str]] = None) -> Optional[str]:
    """Transpile a Python lambda or function into an MSL expression string.

    Returns None if the function cannot be transpiled.
    """
    try:
        source = inspect.getsource(func).strip()
        # Handle decorators or multi-line definitions
        source = textwrap.dedent(source)
        tree = ast.parse(source)

        expr_node = None
        func_args = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Lambda):
                expr_node = node.body
                func_args = [arg.arg for arg in node.args.args]
                break
            elif isinstance(node, ast.FunctionDef):
                func_args = [arg.arg for arg in node.args.args]
                for stmt in node.body:
                    if isinstance(stmt, ast.Return):
                        expr_node = stmt.value
                        break
                if expr_node:
                    break

        if expr_node is None:
            return None

        # Build variable map
        if param_names is not None:
            var_map = {orig: target for orig, target in zip(func_args, param_names)}
        else:
            if len(func_args) == 1:
                var_map = {func_args[0]: "x"}
            elif len(func_args) == 2:
                var_map = {func_args[0]: "a", func_args[1]: "b"}
            else:
                var_map = {arg: f"c{i}" for i, arg in enumerate(func_args)}

        transpiler = _MSLTranspiler(var_map)
        return transpiler.visit(expr_node)
    except Exception:
        return None


# ==============================================================================
# Numba / LLVM CPU JIT Engine
# ==============================================================================

_NUMBA_UNARY_CACHE: Dict[int, Any] = {}
_NUMBA_BINARY_CACHE: Dict[int, Any] = {}
_NUMBA_ROW_CACHE: Dict[int, Any] = {}


def _get_numba_unary(func: Callable, fastmath: bool = True, parallel: bool = True):
    key = id(func)
    if key in _NUMBA_UNARY_CACHE:
        return _NUMBA_UNARY_CACHE[key]

    jitted_scalar = numba.njit(nogil=True, fastmath=fastmath, inline="always")(func)

    @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
    def _unary_loop(in_arr, out_arr):
        n = len(in_arr)
        for i in numba.prange(n):
            out_arr[i] = jitted_scalar(in_arr[i])

    _NUMBA_UNARY_CACHE[key] = _unary_loop
    return _unary_loop


def _get_numba_binary(func: Callable, fastmath: bool = True, parallel: bool = True):
    key = id(func)
    if key in _NUMBA_BINARY_CACHE:
        return _NUMBA_BINARY_CACHE[key]

    jitted_scalar = numba.njit(nogil=True, fastmath=fastmath, inline="always")(func)

    @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
    def _binary_loop(a_arr, b_arr, out_arr):
        n = len(a_arr)
        for i in numba.prange(n):
            out_arr[i] = jitted_scalar(a_arr[i], b_arr[i])

    _NUMBA_BINARY_CACHE[key] = _binary_loop
    return _binary_loop


def _get_numba_multi(func: Callable, num_cols: int, fastmath: bool = True, parallel: bool = True):
    key = (id(func), num_cols)
    if key in _NUMBA_ROW_CACHE:
        return _NUMBA_ROW_CACHE[key]

    jitted_scalar = numba.njit(nogil=True, fastmath=fastmath, inline="always")(func)

    if num_cols == 1:
        @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
        def _loop1(c0, out_arr):
            for i in numba.prange(len(out_arr)):
                out_arr[i] = jitted_scalar(c0[i])
        fn = _loop1
    elif num_cols == 2:
        @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
        def _loop2(c0, c1, out_arr):
            for i in numba.prange(len(out_arr)):
                out_arr[i] = jitted_scalar(c0[i], c1[i])
        fn = _loop2
    elif num_cols == 3:
        @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
        def _loop3(c0, c1, c2, out_arr):
            for i in numba.prange(len(out_arr)):
                out_arr[i] = jitted_scalar(c0[i], c1[i], c2[i])
        fn = _loop3
    elif num_cols == 4:
        @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
        def _loop4(c0, c1, c2, c3, out_arr):
            for i in numba.prange(len(out_arr)):
                out_arr[i] = jitted_scalar(c0[i], c1[i], c2[i], c3[i])
        fn = _loop4
    else:
        # Generic 2D array unpacking
        @numba.njit(nogil=True, fastmath=fastmath, parallel=parallel)
        def _loop_generic(matrix_2d, out_arr):
            for i in numba.prange(len(out_arr)):
                out_arr[i] = jitted_scalar(*matrix_2d[i])
        fn = _loop_generic

    _NUMBA_ROW_CACHE[key] = fn
    return fn


# ==============================================================================
# High-Level Apply Executors
# ==============================================================================

def _cpu_expression(expression, variables, length, name, out_dtype):
    """Evaluate a restricted arithmetic AST over numeric buffers, never Python eval.

    Accept the arithmetic subset used by row-expression examples, including
    MSL numeric 'f' suffixes. This supplies a portable CPU path without Numba.
    """
    from..core.series import Series
    if len(expression) > 4096:
        raise ValueError("Expression is too long")
    expression = re.sub(r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)[fF]\b", r"\1", expression)
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("CPU fallback requires an arithmetic expression") from error
    if sum(1 for _ in ast.walk(tree)) > 1000:
        raise ValueError("Expression is too complex")
    dtype = np.float32 if out_dtype in ("float32", "float") else np.float64
    binary = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
              ast.Div: np.divide, ast.Mod: np.fmod, ast.Pow: np.power}
    functions = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "sqrt": np.sqrt,
                 "exp": np.exp, "log": np.log, "log10": np.log10, "abs": np.abs,
                 "fabs": np.abs, "floor": np.floor, "ceil": np.ceil, "pow": np.power}
    comparisons = {ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less,
                   ast.LtE: np.less_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}
    buffers, missing = {}, {}
    def visit(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                source = variables[node.id]
                key = id(source)
                if key not in buffers:
                    values = np.asarray(source.to_numpy())
                    if values.ndim != 1 or values.dtype.kind not in "biuf":
                        raise TypeError("Arithmetic expressions require scalar numeric columns")
                    buffers[key] = values.astype(dtype, copy=False)
                    missing[key] = np.asarray(source.is_null().to_numpy(), dtype=bool)
                return buffers[key]
            if node.id in {"pi", "e"}:
                return getattr(math, node.id)
            raise ValueError(f"Unknown expression variable: {node.id}")
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return (np.positive if isinstance(node.op, ast.UAdd) else np.negative)(visit(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in comparisons:
            return comparisons[type(node.ops[0])](visit(node.left), visit(node.comparators[0]))
        if isinstance(node, ast.IfExp):
            return np.where(visit(node.test), visit(node.body), visit(node.orelse))
        if isinstance(node, ast.Call):
            function = node.func.id if isinstance(node.func, ast.Name) else None
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in {"math", "np", "numpy"}:
                function = node.func.attr
            arity = 2 if function == "pow" else 1
            if function in functions and not node.keywords and len(node.args) == arity:
                return functions[function](*(visit(arg) for arg in node.args))
        raise ValueError(f"Unsupported CPU expression node: {type(node).__name__}")
    values = np.asarray(visit(tree.body), dtype=dtype)
    if values.ndim > 1 or values.ndim == 1 and len(values) != length:
        raise ValueError("Expression must produce one value per row")
    output = np.array(np.broadcast_to(values, (length,)), dtype=dtype, copy=True)
    for mask in missing.values():
        output[mask] = np.nan
    return Series(output, name=name, device="cpu")

def apply_series_udf(series: Any,
                     func_or_expr: Union[Callable, str],
                     engine: str = "auto",
                     out_dtype: str = "float64",
                     fastmath: bool = True,
                     parallel: bool = True) -> Any:
    """Apply a unary function or expression to an OpenKL Series using JIT acceleration."""
    from ..core.series import Series

    engine = engine.lower()
    is_metal_avail = _openkl.is_metal_available()

    # 1. Metal GPU JIT Execution
    if (engine in ("metal", "auto")) and is_metal_avail:
        msl_expr = None
        if isinstance(func_or_expr, str):
            msl_expr = func_or_expr
        elif callable(func_or_expr):
            msl_expr = transpile_to_msl(func_or_expr, ["x"])

        if msl_expr is not None:
            try:
                out_dt = _openkl.DataType.Float32 if out_dtype in ("float32", "float") else _openkl.DataType.Float64
                col_res = _openkl.compile_and_eval_metal_unary(series._col, msl_expr, out_dt)
                return Series(col_res)
            except Exception:
                if engine == "metal":
                    raise

    if isinstance(func_or_expr, str) and engine in ("auto", "cpu"):
        return _cpu_expression(func_or_expr, {"x": series}, len(series), series.name, out_dtype)

    # 2. Numba CPU LLVM JIT Execution
    if (engine in ("numba", "auto")) and HAS_NUMBA and callable(func_or_expr):
        try:
            numba_loop = _get_numba_unary(func_or_expr, fastmath=fastmath, parallel=parallel)
            np_in = series.to_numpy()
            target_dt = np.float32 if out_dtype in ("float32", "float") else np.float64
            np_out = np.empty(len(series), dtype=target_dt)
            numba_loop(np_in, np_out)
            return Series(np_out, name=series.name)
        except Exception:
            if engine == "numba":
                raise

    # 3. Vectorized / C++ Fallback Execution
    if callable(func_or_expr):
        out_dt = _openkl.DataType.Float32 if out_dtype in ("float32", "float") else _openkl.DataType.Float64
        col_res = _openkl.apply_udf(series._col, func_or_expr, out_dt)
        return Series(col_res)

    raise ValueError(f"Unable to execute function with engine={engine}")


class _UDFRow(list):
    """Provide column-name lookup alongside the native positional row API."""

    def __init__(self, values, positions):
        super().__init__(values)
        self._positions = positions

    def __getitem__(self, key):
        return super().__getitem__(self._positions[key] if isinstance(key, str) else key)


def apply_dataframe_rows(df: Any,
                         func_or_expr: Union[Callable, str],
                         columns: Optional[Sequence[str]] = None,
                         engine: str = "auto",
                         out_dtype: str = "float64",
                         fastmath: bool = True,
                         parallel: bool = True) -> Any:
    """Apply a multi-column row-wise function or expression across a DataFrame without GIL overhead."""
    from ..core.series import Series

    if columns is None:
        columns = df.columns
    cols = list(columns)
    engine = engine.lower()
    is_metal_avail = _openkl.is_metal_available()

    # 1. Metal GPU JIT Execution
    if (engine in ("metal", "auto")) and is_metal_avail:
        msl_expr = None
        if isinstance(func_or_expr, str):
            msl_expr = func_or_expr
            # If expression uses column names like "x + y", map them to "c0 + c1"
            for i, col_name in enumerate(cols):
                msl_expr = msl_expr.replace(col_name, f"c{i}")
        elif callable(func_or_expr):
            msl_expr = transpile_to_msl(func_or_expr, [f"c{i}" for i in range(len(cols))])

        if msl_expr is not None:
            try:
                out_dt = _openkl.DataType.Float32 if out_dtype in ("float32", "float") else _openkl.DataType.Float64
                col_res = _openkl.compile_and_eval_metal_multi(df._tbl, cols, msl_expr, out_dt)
                return Series(col_res)
            except Exception:
                if engine == "metal":
                    raise

    if isinstance(func_or_expr, str) and engine in ("auto", "cpu"):
        variables = {f"c{i}": df[column] for i, column in enumerate(cols)}
        for column in cols:
            if column.isidentifier and column not in variables:
                variables[column] = df[column]
        return _cpu_expression(func_or_expr, variables, len(df), "applied", out_dtype)

    # 2. Numba CPU Multi-core LLVM Execution
    if (engine in ("numba", "auto")) and HAS_NUMBA and callable(func_or_expr):
        try:
            num_cols = len(cols)
            target_dt = np.float32 if out_dtype in ("float32", "float") else np.float64
            np_out = np.empty(len(df), dtype=target_dt)

            # Check if function takes named row dictionary / object vs separate column arguments
            sig = inspect.signature(func_or_expr)
            takes_single_arg = (len(sig.parameters) == 1)

            if takes_single_arg:
                # Row dict/named tuple transform
                # Fast row-wise unpack without pd.Series overhead
                arrs = [df[c].to_numpy() for c in cols]
                # Pre-compile a function that unpacks dict or values
                def row_adapter(row_tuple):
                    # provide dict-like lookup if needed
                    d = {cols[k]: row_tuple[k] for k in range(len(cols))}
                    return func_or_expr(d)

                for r in range(len(df)):
                    row_vals = tuple(arrs[c][r] for c in range(num_cols))
                    np_out[r] = row_adapter(row_vals)
                return Series(np_out, name="applied")
            else:
                arrs = [df[c].to_numpy() for c in cols]
                numba_loop = _get_numba_multi(func_or_expr, num_cols, fastmath=fastmath, parallel=parallel)
                if num_cols <= 4:
                    numba_loop(*arrs, np_out)
                else:
                    matrix_2d = np.column_stack(arrs)
                    numba_loop(matrix_2d, np_out)
                return Series(np_out, name="applied")
        except Exception:
            if engine == "numba":
                raise

    # 3. Vectorized / C++ Fallback Execution
    if callable(func_or_expr):
        out_dt = _openkl.DataType.Float32 if out_dtype in ("float32", "float") else _openkl.DataType.Float64
        positions = {name: index for index, name in enumerate(cols)}
        col_res = _openkl.apply_row_udf(
            df._tbl, cols, lambda values: func_or_expr(_UDFRow(values, positions)), out_dt
        )
        return Series(col_res)

    raise ValueError(f"Unable to execute row transform with engine={engine}")


# ==============================================================================
# @okl.jit Decorator
# ==============================================================================

def jit(func: Optional[Callable] = None,
        *,
        target: str = "auto",
        fastmath: bool = True,
        parallel: bool = True) -> Callable:
    """Decorator to JIT-compile custom Python functions for hardware-accelerated OpenKL execution.

    Usage
    -----
    >>> import openkl as okl
    >>>
    >>> @okl.jit
    ... def risk_score(price, volatility):
    ...     return (price * 1.5) + (volatility ** 2)
    ...
    >>> s1 = okl.Series([100.0, 105.0, 110.0])
    >>> s2 = okl.Series([0.2, 0.25, 0.3])
    >>> result = risk_score(s1, s2)
    """
    def decorator(fn: Callable) -> Callable:
        msl_expr_unary = None
        msl_expr_binary = None

        if _openkl.is_metal_available() and target in ("auto", "metal"):
            sig = inspect.signature(fn)
            num_params = len(sig.parameters)
            if num_params == 1:
                msl_expr_unary = transpile_to_msl(fn, ["x"])
            elif num_params == 2:
                msl_expr_binary = transpile_to_msl(fn, ["a", "b"])

        @wraps(fn)
        def wrapper(*args, **kwargs):
            from ..core.series import Series

            # Check if arguments are OpenKL Series
            series_args = [a for a in args if isinstance(a, Series)]
            if not series_args:
                # Fallback to standard Python execution
                return fn(*args, **kwargs)

            # Unary series execution
            if len(args) == 1 and isinstance(args[0], Series):
                return apply_series_udf(args[0], fn, engine=target, fastmath=fastmath, parallel=parallel)

            # Binary series execution
            if len(args) == 2 and isinstance(args[0], Series) and isinstance(args[1], Series):
                s_a, s_b = args[0], args[1]
                if msl_expr_binary and (target in ("auto", "metal")):
                    try:
                        col_res = _openkl.compile_and_eval_metal_binary(s_a._col, s_b._col, msl_expr_binary, _openkl.DataType.Float32)
                        return Series(col_res)
                    except Exception:
                        pass
                if HAS_NUMBA and (target in ("auto", "numba")):
                    numba_loop = _get_numba_binary(fn, fastmath=fastmath, parallel=parallel)
                    np_a = s_a.to_numpy()
                    np_b = s_b.to_numpy()
                    np_out = np.empty(len(s_a), dtype=np.float64)
                    numba_loop(np_a, np_b, np_out)
                    return Series(np_out)
                # Fallback C++ binary apply
                col_res = _openkl.apply_udf_binary(s_a._col, s_b._col, fn, _openkl.DataType.Float64)
                return Series(col_res)

            # Fallback for mixed scalar/series
            return fn(*args, **kwargs)

        wrapper.__is_okl_jit__ = True
        return wrapper

    if func is not None:
        return decorator(func)
    return decorator

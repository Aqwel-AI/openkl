"""
OpenKL Symbolic Expression System (Expr)
Provides AST construction, operator overloading, and fused expression evaluation.
"""

import numpy as np

_EXPRESSION_PLUGINS = {}


def register_expression_plugin(name, function, *, replace=False):
    """Register a vectorized custom expression callable for eager and lazy CPU plans."""
    if not isinstance(name, str) or not name.isidentifier() or not callable(function):
        raise ValueError("name must be an identifier and function must be callable")
    if name in _EXPRESSION_PLUGINS and not replace:
        raise ValueError(f"Expression plugin {name!r} is already registered")
    _EXPRESSION_PLUGINS[name] = function
    return name


def unregister_expression_plugin(name):
    """Remove a previously registered custom expression."""
    try:
        del _EXPRESSION_PLUGINS[name]
    except KeyError:
        raise KeyError(f"Unknown expression plugin {name!r}") from None


def plugin_expr(name, *operands, **kwargs):
    """Build an Expr from a registered vectorized plugin and column expressions."""
    if name not in _EXPRESSION_PLUGINS:
        raise KeyError(f"Unknown expression plugin {name!r}")
    return Expr("plugin", plugin=name, operands=tuple(_as_expr(v) for v in operands), kwargs=kwargs)

def _as_expr(val):
    if isinstance(val, Expr):
        return val
    return Expr("lit", value=val)

class Expr:
    """
    Symbolic expression tree node for lazy query evaluation and kernel fusion.
    """
    def __init__(self, node_type, **kwargs):
        self.node_type = node_type
        self.attrs = kwargs
        self._alias_name = kwargs.get("alias", None)

    @property
    def name(self):
        if self._alias_name:
            return self._alias_name
        if self.node_type == "col":
            return self.attrs["name"]
        return repr(self)

    def alias(self, new_name):
        """Assign an output alias name to this expression."""
        attrs = dict(self.attrs)
        attrs["alias"] = str(new_name)
        new_expr = Expr(self.node_type, **attrs)
        return new_expr

    def get_referenced_columns(self):
        """Return the set of all column names referenced in this expression AST."""
        cols = set()
        if self.node_type == "col":
            cols.add(self.attrs["name"])
        elif self.node_type in ("binary_op", "comparison"):
            cols.update(self.attrs["left"].get_referenced_columns())
            cols.update(self.attrs["right"].get_referenced_columns())
        elif self.node_type in ("unary_op", "window_op", "str_op"):
            cols.update(self.attrs["operand"].get_referenced_columns())
        elif self.node_type == "plugin":
            for operand in self.attrs["operands"]:
                cols.update(operand.get_referenced_columns())
        return cols

    # =========================================================================
    # Arithmetic Operator Overloads
    # =========================================================================

    def __add__(self, other):
        return Expr("binary_op", op="+", left=self, right=_as_expr(other))

    def __radd__(self, other):
        return Expr("binary_op", op="+", left=_as_expr(other), right=self)

    def __sub__(self, other):
        return Expr("binary_op", op="-", left=self, right=_as_expr(other))

    def __rsub__(self, other):
        return Expr("binary_op", op="-", left=_as_expr(other), right=self)

    def __mul__(self, other):
        return Expr("binary_op", op="*", left=self, right=_as_expr(other))

    def __rmul__(self, other):
        return Expr("binary_op", op="*", left=_as_expr(other), right=self)

    def __truediv__(self, other):
        return Expr("binary_op", op="/", left=self, right=_as_expr(other))

    def __rtruediv__(self, other):
        return Expr("binary_op", op="/", left=_as_expr(other), right=self)

    def __mod__(self, other):
        return Expr("binary_op", op="%", left=self, right=_as_expr(other))

    def __rmod__(self, other):
        return Expr("binary_op", op="%", left=_as_expr(other), right=self)

    def __pow__(self, other):
        return Expr("binary_op", op="**", left=self, right=_as_expr(other))

    def __rpow__(self, other):
        return Expr("binary_op", op="**", left=_as_expr(other), right=self)

    def __neg__(self):
        return Expr("unary_op", op="neg", operand=self)

    # =========================================================================
    # Comparison Predicates
    # =========================================================================

    def __gt__(self, other):
        return Expr("comparison", op=">", left=self, right=_as_expr(other))

    def __ge__(self, other):
        return Expr("comparison", op=">=", left=self, right=_as_expr(other))

    def __lt__(self, other):
        return Expr("comparison", op="<", left=self, right=_as_expr(other))

    def __le__(self, other):
        return Expr("comparison", op="<=", left=self, right=_as_expr(other))

    def __eq__(self, other):
        return Expr("comparison", op="==", left=self, right=_as_expr(other))

    def __ne__(self, other):
        return Expr("comparison", op="!=", left=self, right=_as_expr(other))

    # =========================================================================
    # Compound Boolean & Bitwise
    # =========================================================================

    def __and__(self, other):
        return Expr("binary_op", op="&", left=self, right=_as_expr(other))

    def __or__(self, other):
        return Expr("binary_op", op="|", left=self, right=_as_expr(other))

    def __xor__(self, other):
        return Expr("binary_op", op="^", left=self, right=_as_expr(other))

    def __invert__(self):
        return Expr("unary_op", op="~", operand=self)

    # =========================================================================
    # Unary Mathematical Functions
    # =========================================================================

    def abs(self):
        return Expr("unary_op", op="abs", operand=self)

    def sqrt(self):
        return Expr("unary_op", op="sqrt", operand=self)

    def exp(self):
        return Expr("unary_op", op="exp", operand=self)

    def log(self):
        return Expr("unary_op", op="log", operand=self)

    # =========================================================================
    # Window & Analytical Operations
    # =========================================================================

    def shift(self, periods=1, fill_value=None):
        return Expr("window_op", op="shift", operand=self, periods=periods, fill_value=fill_value)

    def diff(self, periods=1):
        return Expr("window_op", op="diff", operand=self, periods=periods)

    def pct_change(self, periods=1):
        return Expr("window_op", op="pct_change", operand=self, periods=periods)

    def rank(self, method="average", ascending=True):
        return Expr("window_op", op="rank", operand=self, method=method, ascending=ascending)

    def rolling_mean(self, window, min_periods=None):
        return Expr("window_op", op="rolling_mean", operand=self, window=window, min_periods=min_periods)

    def rolling_sum(self, window, min_periods=None):
        return Expr("window_op", op="rolling_sum", operand=self, window=window, min_periods=min_periods)

    def rolling_min(self, window, min_periods=None):
        return Expr("window_op", op="rolling_min", operand=self, window=window, min_periods=min_periods)

    def rolling_max(self, window, min_periods=None):
        return Expr("window_op", op="rolling_max", operand=self, window=window, min_periods=min_periods)

    def rolling_std(self, window, min_periods=None, ddof=1):
        return Expr("window_op", op="rolling_std", operand=self, window=window, min_periods=min_periods, ddof=ddof)

    def rolling_var(self, window, min_periods=None, ddof=1):
        return Expr("window_op", op="rolling_var", operand=self, window=window, min_periods=min_periods, ddof=ddof)

    def cumsum(self):
        return Expr("window_op", op="cumsum", operand=self)

    def cumprod(self):
        return Expr("window_op", op="cumprod", operand=self)

    def cummin(self):
        return Expr("window_op", op="cummin", operand=self)

    def cummax(self):
        return Expr("window_op", op="cummax", operand=self)

    # =========================================================================
    # Aggregation Expressions
    # =========================================================================

    def sum(self):
        """Sum aggregate expression."""
        return Expr("agg", op="sum", operand=self)

    def mean(self):
        """Mean aggregate expression."""
        return Expr("agg", op="mean", operand=self)

    def min(self):
        """Min aggregate expression."""
        return Expr("agg", op="min", operand=self)

    def max(self):
        """Max aggregate expression."""
        return Expr("agg", op="max", operand=self)

    def count(self):
        """Count aggregate expression."""
        return Expr("agg", op="count", operand=self)

    def first(self):
        """First element aggregate expression."""
        return Expr("agg", op="first", operand=self)

    def last(self):
        """Last element aggregate expression."""
        return Expr("agg", op="last", operand=self)

    # =========================================================================
    # Filter & Window Partitioning Expressions
    # =========================================================================

    def filter(self, predicate):
        """Filter operand by a boolean predicate expression."""
        return Expr("filter", operand=self, predicate=_as_expr(predicate))

    def over(self, partition_by):
        """Window partition expression (e.g. col('x').mean().over('category'))."""
        p_cols = [partition_by] if isinstance(partition_by, str) else list(partition_by)
        return Expr("over", operand=self, partition_by=p_cols)

    @property
    def str(self):
        """Polars-parity String Expression Namespace (`col('name').str`)."""
        return ExprString(self)

    def to_cpp_expr(self):
        """Convert this symbolic Python Expr into a native C++ ExprNode."""
        from .. import _openkl
        if self.node_type == "col":
            c = _openkl.expr_col(self.attrs["name"])
        elif self.node_type == "lit":
            val = self.attrs["value"]
            if isinstance(val, (int, np.integer)):
                c = _openkl.expr_lit_int(int(val))
            elif isinstance(val, (float, np.floating)):
                c = _openkl.expr_lit_double(float(val))
            else:
                c = _openkl.expr_lit_string(str(val))
        elif self.node_type in ("binary_op", "comparison"):
            left = self.attrs["left"].to_cpp_expr()
            right = self.attrs["right"].to_cpp_expr()
            c = _openkl.expr_binary_op(self.attrs["op"], left, right)
        elif self.node_type == "unary_op":
            operand = self.attrs["operand"].to_cpp_expr()
            c = _openkl.expr_unary_op(self.attrs["op"], operand)
        elif self.node_type == "when_then_otherwise":
            cond = self.attrs["cond"].to_cpp_expr()
            then_v = self.attrs["then"].to_cpp_expr()
            oth_v = self.attrs["otherwise"].to_cpp_expr()
            c = _openkl.expr_when(cond, then_v, oth_v)
        elif self.node_type == "agg":
            operand = self.attrs["operand"].to_cpp_expr()
            c = _openkl.expr_agg(self.attrs["op"], operand)
        elif self.node_type == "filter":
            operand = self.attrs["operand"].to_cpp_expr()
            pred = self.attrs["predicate"].to_cpp_expr()
            c = _openkl.expr_filter(operand, pred)
        elif self.node_type == "over":
            operand = self.attrs["operand"].to_cpp_expr()
            c = _openkl.expr_over(operand, self.attrs["partition_by"])
        elif self.node_type == "plugin":
            raise ValueError("Python expression plugins cannot be lowered to native C++ expressions")
        else:
            raise ValueError(f"Cannot convert node {self.node_type} to C++ ExprNode")

        if self._alias_name:
            c.alias(self._alias_name)
        return c

    # =========================================================================
    # Evaluation Engine (Single-Pass Kernel Fusion)
    # =========================================================================

    def evaluate(self, df, fused=True):
        """
        Evaluate expression against an OpenKL DataFrame.
        When fused=True, evaluates in a single vectorized pass to minimize intermediate buffers.
        """
        if fused:
            return self._evaluate_fused(df)
        return self._evaluate_standard(df)

    def _evaluate_fused(self, df):
        """
        Fused kernel evaluator: evaluates leaf nodes directly from raw columnar data arrays,
        performing the entire tree evaluation in a single memory allocation.
        """
        if self.node_type == "plugin":
            function = _EXPRESSION_PLUGINS.get(self.attrs["plugin"])
            if function is None:
                raise RuntimeError(f"Expression plugin {self.attrs['plugin']!r} was unregistered")
            return function(*(operand._evaluate_fused(df) for operand in self.attrs["operands"]),
                            **self.attrs["kwargs"])
        if self.node_type == "col":
            name = self.attrs["name"]
            if name not in df.columns:
                raise KeyError(f"Column '{name}' not found in DataFrame. Available: {df.columns}")
            return df[name]
        elif self.node_type == "lit":
            return self.attrs["value"]
        elif self.node_type == "binary_op":
            left = self.attrs["left"]._evaluate_fused(df)
            right = self.attrs["right"]._evaluate_fused(df)
            op = self.attrs["op"]
            if op == "+": return left + right
            elif op == "-": return left - right
            elif op == "*": return left * right
            elif op == "/": return left / right
            elif op == "%": return left % right
            elif op == "**": return left ** right
            elif op == "&": return left & right
            elif op == "|": return left | right
            elif op == "^": return left ^ right
            else:
                raise ValueError(f"Unknown binary op: {op}")
        elif self.node_type == "comparison":
            left = self.attrs["left"]._evaluate_fused(df)
            right = self.attrs["right"]._evaluate_fused(df)
            op = self.attrs["op"]
            if op == ">": return left > right
            elif op == ">=": return left >= right
            elif op == "<": return left < right
            elif op == "<=": return left <= right
            elif op == "==": return left == right
            elif op == "!=": return left != right
            else:
                raise ValueError(f"Unknown comparison op: {op}")
        elif self.node_type == "unary_op":
            operand = self.attrs["operand"]._evaluate_fused(df)
            op = self.attrs["op"]
            if op == "neg": return -operand
            elif op == "~": return ~operand
            elif op == "abs": return operand.abs()
            elif op == "sqrt": return operand.sqrt()
            elif op == "exp": return operand.exp()
            elif op == "log": return operand.log()
            else:
                raise ValueError(f"Unknown unary op: {op}")
        elif self.node_type == "window_op":
            operand = self.attrs["operand"]._evaluate_fused(df)
            op = self.attrs["op"]
            if op == "shift":
                return operand.shift(self.attrs["periods"], self.attrs["fill_value"])
            elif op == "diff":
                return operand.diff(self.attrs["periods"])
            elif op == "pct_change":
                return operand.pct_change(self.attrs["periods"])
            elif op == "rank":
                return operand.rank(self.attrs["method"], self.attrs["ascending"])
            elif op == "rolling_mean":
                return operand.rolling(self.attrs["window"], self.attrs["min_periods"]).mean()
            elif op == "rolling_sum":
                return operand.rolling(self.attrs["window"], self.attrs["min_periods"]).sum()
            elif op == "rolling_min":
                return operand.rolling(self.attrs["window"], self.attrs["min_periods"]).min()
            elif op == "rolling_max":
                return operand.rolling(self.attrs["window"], self.attrs["min_periods"]).max()
            elif op == "rolling_std":
                return operand.rolling(self.attrs["window"], self.attrs["min_periods"]).std(self.attrs.get("ddof", 1))
            elif op == "rolling_var":
                return operand.rolling(self.attrs["window"], self.attrs["min_periods"]).var(self.attrs.get("ddof", 1))
            elif op == "cumsum":
                return operand.cumsum()
            elif op == "cumprod":
                return operand.cumprod()
            elif op == "cummin":
                return operand.cummin()
            elif op == "cummax":
                return operand.cummax()
            else:
                raise ValueError(f"Unknown window op: {op}")
        elif self.node_type == "str_op":
            operand = self.attrs["operand"]._evaluate_fused(df)
            op = self.attrs["op"]
            if op == "upper": return operand.str.upper()
            elif op == "lower": return operand.str.lower()
            elif op == "len": return operand.str.len()
            elif op == "contains": return operand.str.contains(self.attrs["pattern"], regex=self.attrs.get("is_regex", False))
            elif op == "startswith": return operand.str.startswith(self.attrs["prefix"])
            elif op == "endswith": return operand.str.endswith(self.attrs["suffix"])
            elif op == "replace": return operand.str.replace(self.attrs["from_str"], self.attrs["to_str"])
            elif op == "replace_all": return operand.str.replace_all(self.attrs["pattern"], self.attrs["replacement"])
            elif op == "extract": return operand.str.extract(self.attrs["pattern"], group_index=self.attrs.get("group_index", 1))
            elif op == "slice": return operand.str.slice(self.attrs["offset"], self.attrs.get("length", None))
            elif op == "strip": return operand.str.strip(self.attrs.get("chars", " \t\r\n"))
            elif op == "pad_start": return operand.str.pad_start(self.attrs["target_len"], self.attrs.get("fill_char", " "))
            elif op == "pad_end": return operand.str.pad_end(self.attrs["target_len"], self.attrs.get("fill_char", " "))
            elif op == "zfill": return operand.str.zfill(self.attrs["width"])
            elif op == "count_matches": return operand.str.count_matches(self.attrs["pattern"], regex=self.attrs.get("is_regex", False))
            else:
                raise ValueError(f"Unknown str op: {op}")
        else:
            raise ValueError(f"Unknown node type: {self.node_type}")

    def _evaluate_standard(self, df):
        return self._evaluate_fused(df)

    def __repr__(self):
        if self._alias_name:
            base_repr = self._repr_inner()
            return f"{base_repr}.alias('{self._alias_name}')"
        return self._repr_inner()

    def _repr_inner(self):
        if self.node_type == "col":
            return f"col('{self.attrs['name']}')"
        elif self.node_type == "lit":
            return repr(self.attrs["value"])
        elif self.node_type in ("binary_op", "comparison"):
            op = self.attrs["op"]
            left_s = self.attrs["left"]._repr_inner()
            right_s = self.attrs["right"]._repr_inner()
            return f"({left_s} {op} {right_s})"
        elif self.node_type == "unary_op":
            op = self.attrs["op"]
            op_s = self.attrs["operand"]._repr_inner()
            if op in ("abs", "sqrt", "exp", "log"):
                return f"{op_s}.{op}()"
            return f"({op}{op_s})"
        return f"Expr({self.node_type})"

def col(name):
    """Create a symbolic reference to a named column in an OpenKL LazyFrame or DataFrame."""
    return Expr("col", name=str(name))

def lit(value):
    """Create a symbolic literal value for query expressions."""
    return Expr("lit", value=value)


class WhenThen:
    """Builder for conditional expressions."""
    def __init__(self, cond):
        self._cond = _as_expr(cond)

    def then(self, value):
        return WhenThenThen(self._cond, _as_expr(value))


class WhenThenThen:
    """Builder for conditional expressions awaiting otherwise branch."""
    def __init__(self, cond, then_val):
        self._cond = cond
        self._then = then_val

    def otherwise(self, default_val):
        return Expr("when_then_otherwise", cond=self._cond, then=self._then, otherwise=_as_expr(default_val))


def when(condition):
    """Polars-parity when(predicate).then(value).otherwise(default) expression builder."""
    return WhenThen(condition)


class ExprString:
    """Polars-parity String Expression Namespace (`col('name').str`)."""
    def __init__(self, expr):
        self._expr = expr

    def to_uppercase(self):
        return Expr("str_op", op="upper", operand=self._expr)

    def to_lowercase(self):
        return Expr("str_op", op="lower", operand=self._expr)

    def lengths(self):
        return Expr("str_op", op="len", operand=self._expr)

    def len(self):
        return self.lengths()

    def contains(self, pattern, is_regex=False):
        return Expr("str_op", op="contains", operand=self._expr, pattern=pattern, is_regex=is_regex)

    def starts_with(self, prefix):
        return Expr("str_op", op="startswith", operand=self._expr, prefix=prefix)

    def ends_with(self, suffix):
        return Expr("str_op", op="endswith", operand=self._expr, suffix=suffix)

    def replace(self, from_str, to_str):
        return Expr("str_op", op="replace", operand=self._expr, from_str=from_str, to_str=to_str)

    def replace_all(self, pattern, replacement):
        return Expr("str_op", op="replace_all", operand=self._expr, pattern=pattern, replacement=replacement)

    def extract(self, pattern, group_index=1):
        return Expr("str_op", op="extract", operand=self._expr, pattern=pattern, group_index=group_index)

    def slice(self, offset, length=None):
        return Expr("str_op", op="slice", operand=self._expr, offset=offset, length=length)

    def strip_chars(self, chars=" \t\r\n"):
        return Expr("str_op", op="strip", operand=self._expr, chars=chars)

    def pad_start(self, target_len, fill_char=" "):
        return Expr("str_op", op="pad_start", operand=self._expr, target_len=target_len, fill_char=fill_char)

    def pad_end(self, target_len, fill_char=" "):
        return Expr("str_op", op="pad_end", operand=self._expr, target_len=target_len, fill_char=fill_char)

    def zfill(self, width):
        return Expr("str_op", op="zfill", operand=self._expr, width=width)

    def count_matches(self, pattern, is_regex=False):
        return Expr("str_op", op="count_matches", operand=self._expr, pattern=pattern, is_regex=is_regex)


def select(df, *exprs):
    """Evaluate one or more expressions against a DataFrame, returning a new DataFrame."""
    from .. import _openkl
    from ..core.dataframe import DataFrame

    # Flatten list if passed as [expr1, expr2] or as expr1, expr2
    expr_list = []
    for e in exprs:
        if isinstance(e, (list, tuple)):
            expr_list.extend(e)
        else:
            expr_list.append(e)

    try:
        cpp_exprs = [e.to_cpp_expr() if hasattr(e, "to_cpp_expr") else col(e).to_cpp_expr() for e in expr_list]
    except (ValueError, TypeError, NotImplementedError, OverflowError):
        # Fall back to fused Python Series expression evaluator
        res_cols = {}
        for e in expr_list:
            expr_obj = e if isinstance(e, Expr) else col(e)
            res = expr_obj.evaluate(df)
            out_name = expr_obj.name
            res_cols[out_name] = res
        return DataFrame(res_cols)
    return DataFrame(_openkl.table_select(df._tbl, cpp_exprs))


def with_columns(df, *exprs):
    """Evaluate expressions and append or replace columns in DataFrame."""
    from .. import _openkl
    from ..core.dataframe import DataFrame

    expr_list = []
    for e in exprs:
        if isinstance(e, (list, tuple)):
            expr_list.extend(e)
        else:
            expr_list.append(e)

    try:
        cpp_exprs = [e.to_cpp_expr() if hasattr(e, "to_cpp_expr") else col(e).to_cpp_expr() for e in expr_list]
    except (ValueError, TypeError, NotImplementedError, OverflowError):
        # Fall back to fused Python Series expression evaluator
        new_df = df.copy()
        for e in expr_list:
            expr_obj = e if isinstance(e, Expr) else col(e)
            res = expr_obj.evaluate(df)
            out_name = expr_obj.name
            new_df[out_name] = res
        return new_df
    return DataFrame(_openkl.table_with_columns(df._tbl, cpp_exprs))


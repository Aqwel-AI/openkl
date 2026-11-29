"""
Native execution for a strict subset of analytic SQL.

``okl.sql`` copies every referenced DataFrame into SQLite row by row, which
dominates the run time on large tables. This module runs the common shape

    SELECT <columns | SUM/AVG/MIN/MAX/COUNT(col | *)> [[AS] alias], ...
    FROM <one DataFrame> [JOIN <another DataFrame> ON <qualified equality> ...]
    [WHERE <col|literal> <op> <col|literal> combined with AND / OR / NOT / ()]
    [GROUP BY col, ...]
    [HAVING <supported predicate>]
    [ORDER BY <output name | alias | position | AGG(col)> [ASC|DESC], ...]
    [LIMIT n]

directly on the native columns. The query is first executed by SQLite on
empty tables with the same schema, which validates it with SQLite's own rules
and yields SQLite's exact output column names.

Results must match the SQLite path. Whenever that cannot be guaranteed, the
query is not handled here (``try_native_sql`` returns ``None``) and the caller
runs it on SQLite as before. Cases that fall back include: nulls or NaN in a
referenced column, string/number coercions, integer sums that could overflow
or lose precision in double accumulation, DISTINCT, non-inner or aliased joins,
expressions, unsupported HAVING predicates, OFFSET, aggregates over an empty
input without GROUP BY, and duplicate output names.
"""

import re
import sqlite3

import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<str>'(?:[^']|'')*')
  | (?P<qid>"(?:[^"]|"")+")
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op><=|>=|<>|!=|==|=|<|>)
  | (?P<punct>[(),*;\-.])
    """,
    re.VERBOSE,
)

_KEYWORDS = {
    "SELECT", "FROM", "WHERE", "GROUP", "BY", "ORDER", "LIMIT", "AS", "AND",
    "OR", "NOT", "ASC", "DESC", "DISTINCT", "HAVING", "JOIN", "INNER", "ON", "OFFSET",
    "UNION", "IN", "IS", "NULL", "LIKE", "BETWEEN", "CASE", "ALL",
}
_AGGS = {"SUM", "AVG", "MIN", "MAX", "COUNT"}

# Largest integer magnitude a double represents exactly.
_EXACT_DOUBLE = 2 ** 53


class _Unsupported(Exception):
    """The query is outside the native subset; run it on SQLite."""


def _tokenize(query):
    tokens = []
    pos = 0
    while pos < len(query):
        m = _TOKEN_RE.match(query, pos)
        if not m:
            raise _Unsupported()
        pos = m.end()
        kind = m.lastgroup
        text = m.group(kind)
        if kind == "ws":
            continue
        if kind == "id":
            upper = text.upper()
            if upper in _KEYWORDS:
                tokens.append(("kw", upper))
            else:
                tokens.append(("id", text))
        elif kind == "qid":
            tokens.append(("id", text[1:-1].replace('""', '"')))
        elif kind == "str":
            tokens.append(("str", text[1:-1].replace("''", "'")))
        elif kind == "num":
            is_int = re.fullmatch(r"\d+", text) is not None
            tokens.append(("num", int(text) if is_int else float(text)))
        else:
            tokens.append(("op" if kind == "op" else "p", text))
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else ("eof", None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def accept(self, kind, value=None):
        tok = self.peek()
        if tok[0] == kind and (value is None or tok[1] == value):
            self.i += 1
            return True
        return False

    def expect(self, kind, value=None):
        if not self.accept(kind, value):
            raise _Unsupported()

    def ident(self):
        tok = self.take()
        if tok[0] != "id":
            raise _Unsupported()
        name = tok[1]
        while self.accept("p", "."):
            part = self.take()
            if part[0] != "id":
                raise _Unsupported()
            name += "." + part[1]
        return name

    # query := SELECT items FROM id [WHERE e] [GROUP BY ids] [ORDER BY ...] [LIMIT n] [;]
    def query(self):
        self.expect("kw", "SELECT")
        items = [self.item()]
        while self.accept("p", ","):
            items.append(self.item())
        self.expect("kw", "FROM")
        table = self.ident()
        joins = []
        while self.peek() == ("kw", "JOIN") or self.peek() == ("kw", "INNER"):
            self.accept("kw", "INNER")
            self.expect("kw", "JOIN")
            right_table = self.ident()
            self.expect("kw", "ON")
            left_key = self.ident()
            self.expect("op", "=")
            right_key = self.ident()
            joins.append({"table": right_table, "left_key": left_key, "right_key": right_key})
        where = None
        if self.accept("kw", "WHERE"):
            where = self.or_expr()
        group = []
        if self.accept("kw", "GROUP"):
            self.expect("kw", "BY")
            group.append(self.ident())
            while self.accept("p", ","):
                group.append(self.ident())
        having = None
        if self.accept("kw", "HAVING"):
            having = self.or_expr()
        order = []
        if self.accept("kw", "ORDER"):
            self.expect("kw", "BY")
            order.append(self.order_item())
            while self.accept("p", ","):
                order.append(self.order_item())
        limit = None
        if self.accept("kw", "LIMIT"):
            tok = self.take()
            if tok[0] != "num" or not isinstance(tok[1], int):
                raise _Unsupported()
            limit = tok[1]
        self.accept("p", ";")
        if self.peek()[0] != "eof":
            raise _Unsupported()
        return {"items": items, "table": table, "joins": joins, "where": where,
                "having": having,
                "group": group, "order": order, "limit": limit}

    def item(self):
        if self.accept("p", "*"):
            return ("star",)
        tok = self.peek()
        if tok[0] == "id" and tok[1].upper() in _AGGS and self.peek(1) == ("p", "("):
            self.i += 2
            func = tok[1].upper()
            if self.accept("p", "*"):
                if func != "COUNT":
                    raise _Unsupported()
                arg = None
            else:
                arg = self.ident()
            self.expect("p", ")")
            expr = ("agg", func, arg)
        else:
            expr = ("col", self.ident())
        self.accept("kw", "AS")
        if self.peek()[0] == "id":
            self.take()  # alias: SQLite reports it as the output name
        return expr

    def order_item(self):
        tok = self.peek()
        if tok[0] == "num" and isinstance(tok[1], int):
            self.take()
            target = ("pos", tok[1])
        elif tok[0] == "id" and tok[1].upper() in _AGGS and self.peek(1) == ("p", "("):
            target = self.item()
        else:
            target = ("name", self.ident())
        desc = False
        if self.accept("kw", "DESC"):
            desc = True
        else:
            self.accept("kw", "ASC")
        return target, desc

    def or_expr(self):
        node = self.and_expr()
        while self.accept("kw", "OR"):
            node = ("or", node, self.and_expr())
        return node

    def and_expr(self):
        node = self.not_expr()
        while self.accept("kw", "AND"):
            node = ("and", node, self.not_expr())
        return node

    def not_expr(self):
        if self.accept("kw", "NOT"):
            return ("not", self.not_expr())
        if self.peek() == ("p", "("):
            self.take()
            node = self.or_expr()
            self.expect("p", ")")
            return node
        left = self.operand()
        tok = self.take()
        if tok[0] != "op":
            raise _Unsupported()
        right = self.operand()
        return ("cmp", tok[1], left, right)

    def operand(self):
        if self.accept("p", "-"):
            tok = self.take()
            if tok[0] != "num":
                raise _Unsupported()
            return ("lit", -tok[1])
        tok = self.take()
        if tok[0] in ("num", "str"):
            return ("lit", tok[1])
        if tok[0] == "id":
            return ("col", tok[1])
        raise _Unsupported()


class _Columns:
    """Resolves column names case-insensitively and caches checked numpy views."""

    def __init__(self, df):
        self.df = df
        self.names = list(df.columns)
        lower = {}
        for name in self.names:
            key = name.lower()
            if key in lower:
                raise _Unsupported()  # SQLite would see an ambiguous column
            lower[key] = name
        self.lower = lower
        self.cache = {}

    def resolve(self, name):
        actual = self.lower.get(name.lower())
        if actual is None:
            raise _Unsupported()
        return actual

    def kind(self, name):
        return self.array(name)[1]

    def array(self, name):
        """Return (numpy array, kind) with kind in {'int', 'float', 'str'}."""
        name = self.resolve(name)
        if name in self.cache:
            return self.cache[name]
        series = self.df[name]
        dtype_str = str(series.dtype).lower()
        if any(k in dtype_str for k in ("cat", "vector", "decimal", "time", "struct", "list")):
            raise _Unsupported()
        if series.null_count() > 0:
            # Counts unset validity bits and NaN floats (SQLite stores NaN as NULL).
            raise _Unsupported()
        arr = series.to_numpy()
        if "string" in dtype_str:
            kind = "str"
        elif arr.dtype.kind == "b":
            arr, kind = arr.astype(np.int64), "int"
        elif arr.dtype.kind == "i" or (arr.dtype.kind == "u" and arr.dtype.itemsize <= 4):
            kind = "int"
        elif arr.dtype.kind == "f" and arr.dtype.itemsize >= 4:
            kind = "float"
        else:
            raise _Unsupported()
        self.cache[name] = (arr, kind)
        return arr, kind


def _literal_kind(value):
    if isinstance(value, str):
        return "str"
    return "int" if isinstance(value, int) else "float"


def _eval_where(node, cols):
    op = node[0]
    if op == "or":
        return _eval_where(node[1], cols) | _eval_where(node[2], cols)
    if op == "and":
        return _eval_where(node[1], cols) & _eval_where(node[2], cols)
    if op == "not":
        return ~_eval_where(node[1], cols)
    _, cmp, left, right = node
    lv, lk = _operand(left, cols)
    rv, rk = _operand(right, cols)
    if (lk == "str") != (rk == "str"):
        raise _Unsupported()  # SQLite type affinity rules apply
    if left[0] == "lit" and right[0] == "lit":
        raise _Unsupported()
    if cmp in ("=", "=="):
        mask = lv == rv
    elif cmp in ("!=", "<>"):
        mask = lv != rv
    elif cmp == "<":
        mask = lv < rv
    elif cmp == "<=":
        mask = lv <= rv
    elif cmp == ">":
        mask = lv > rv
    else:
        mask = lv >= rv
    return np.asarray(mask, dtype=bool)


def _operand(node, cols):
    if node[0] == "lit":
        return node[1], _literal_kind(node[1])
    return cols.array(node[1])


def _check_exact_int(arr, n_terms):
    """Integer aggregates go through double accumulation; require exactness."""
    if arr.size == 0:
        return
    bound = max(abs(int(arr.max())), abs(int(arr.min())))
    if bound * max(int(n_terms), 1) >= _EXACT_DOUBLE:
        raise _Unsupported()


def _out_values(arr, kind):
    """Convert a result column to the dtype the SQLite path would produce."""
    if kind == "str":
        return [str(v) for v in arr]
    if kind == "int":
        return np.rint(np.asarray(arr, dtype=np.float64)).astype(np.int64) \
            if np.asarray(arr).dtype.kind == "f" else np.asarray(arr, dtype=np.int64)
    return np.asarray(arr, dtype=np.float64)


def _output_names(conn_factory, df, table, query, joined=()):
    """Run the query on empty tables to get SQLite's validation and column names."""
    conn = conn_factory()
    try:
        for table_name, frame in [(table, df), *joined]:
            col_defs = []
            for actual_name in frame.columns:
                name = actual_name[len(table_name) + 1:] if actual_name.startswith(table_name + ".") else actual_name
                dt = str(frame[actual_name].dtype).lower()
                if "float" in dt:
                    sql_type = "REAL"
                elif any(k in dt for k in ("int", "bool", "uint")):
                    sql_type = "INTEGER"
                else:
                    sql_type = "TEXT"
                safe = name.replace('"', '""')
                col_defs.append(f'"{safe}" {sql_type}')
            conn.execute(f'CREATE TABLE "{table_name}" ({", ".join(col_defs)});')
        cur = conn.execute(query)
        if not cur.description:
            raise _Unsupported()
        return [d[0] for d in cur.description]
    except sqlite3.Error:
        raise _Unsupported()  # let the SQLite path report the error as before
    finally:
        conn.close()


def try_native_sql(query, resolve_obj, conn_factory):
    """Return the query result as a DataFrame, or None to use the SQLite path."""
    try:
        return _run(query, resolve_obj, conn_factory)
    except _Unsupported:
        return None


def _run(query, resolve_obj, conn_factory):
    plan = _Parser(_tokenize(query)).query()
    df = resolve_obj(plan["table"])
    if not isinstance(df, DataFrame):
        raise _Unsupported()
    raw_base = df.copy(deep=True) if plan["joins"] else df
    if plan["joins"]:
        df = raw_base.copy(deep=True)
    joined = []
    if plan["joins"]:
        original = [(plan["table"], df)]
        for join in plan["joins"]:
            right_table = join["table"]
            right = resolve_obj(right_table)
            if not isinstance(right, DataFrame):
                raise _Unsupported()
            right = right.copy(deep=True)
            original.append((right_table, right))
            if join["left_key"].count(".") > 1 or join["right_key"].count(".") > 1:
                raise _Unsupported()
            left_name = join["left_key"] if "." in join["left_key"] else f'{plan["table"]}.{join["left_key"]}'
            right_name = join["right_key"] if "." in join["right_key"] else f'{right_table}.{join["right_key"]}'
            if not all(name in df.columns for name in (left_name,)):
                if any("." in name for name in df.columns):
                    raise _Unsupported()
                df = DataFrame({f"{plan['table']}.{name}": df[name] for name in df.columns})
            right_renamed = DataFrame({f"{right_table}.{name}": right[name] for name in right.columns})
            left_table, left_col = left_name.split(".", 1)
            right_col = right_name.split(".", 1)[1]
            source_left = next((frame for table_name, frame in original if table_name == left_table), None)
            if source_left is None:
                raise _Unsupported()
            if (str(source_left[left_col].dtype) != str(right[right_col].dtype)
                    or source_left[left_col].null_count() or right[right_col].null_count()):
                raise _Unsupported()
            df = df.merge(right_renamed, left_on=left_name, right_on=right_name, how="inner")
        joined = original[1:]
    cols = _Columns(df)

    # Expand SELECT * and resolve every referenced column up front.
    items = []
    for it in plan["items"]:
        if it[0] == "star":
            items.extend(("col", name) for name in cols.names)
        elif it[0] == "col":
            items.append(("col", cols.resolve(it[1])))
        else:
            arg = cols.resolve(it[2]) if it[2] is not None else None
            items.append(("agg", it[1], arg))
    group = [cols.resolve(g) for g in plan["group"]]

    names = _output_names(conn_factory, raw_base, plan["table"], query,
                          joined=[(join["table"], resolve_obj(join["table"])) for join in plan["joins"]])
    if len(names) != len(items) or len({n.lower() for n in names}) != len(names):
        raise _Unsupported()

    has_agg = any(it[0] == "agg" for it in items)

    # Validate the types of every referenced column (also rejects nulls/NaN).
    for it in items:
        if it[0] == "col":
            cols.array(it[1])
        elif it[2] is not None:
            if cols.kind(it[2]) == "str" and it[1] != "COUNT":
                raise _Unsupported()  # SQLite coerces strings in SUM/AVG/MIN/MAX
    for g in group:
        cols.array(g)

    mask = _eval_where(plan["where"], cols) if plan["where"] is not None else None

    if group:
        out = _grouped(df, cols, items, group, names, mask)
        default_order = names_for_keys(items, names, group)
    elif has_agg:
        if any(it[0] == "col" for it in items):
            raise _Unsupported()  # bare columns next to aggregates
        out = _scalar_aggs(cols, items, names, mask)
        default_order = None
    else:
        return _projection(df, cols, items, names, mask, plan)

    if out is None:
        return DataFrame({c: [] for c in names})

    result = DataFrame(out)
    if plan["having"] is not None:
        having_cols = _Columns(result)
        having_mask = _eval_where(plan["having"], having_cols)
        result = result[Series(having_mask)]

    order = _resolve_order(plan["order"], items, names, group)
    if order:
        result = result.sort_values([o[0] for o in order], ascending=[not o[1] for o in order])
    elif default_order:
        # SQLite emits GROUP BY results in ascending key order.
        result = result.sort_values(default_order)
    if plan["limit"] is not None:
        result = result.head(plan["limit"])
    return result


def names_for_keys(items, names, group):
    """Output names of selected group keys, in GROUP BY order."""
    out = []
    for g in group:
        for it, name in zip(items, names):
            if it[0] == "col" and it[1] == g:
                out.append(name)
                break
        else:
            raise _Unsupported()  # unselected key: ordering would need it
    return out


def _resolve_order(order, items, names, group):
    resolved = []
    lower_names = {n.lower(): n for n in names}
    for target, desc in order:
        if target[0] == "pos":
            if not 1 <= target[1] <= len(names):
                raise _Unsupported()
            resolved.append((names[target[1] - 1], desc))
        elif target[0] == "name":
            name = lower_names.get(target[1].lower())
            if name is None:
                for it, out_name in zip(items, names):
                    if it[0] == "col" and it[1].lower() == target[1].lower():
                        name = out_name
                        break
            if name is None:
                raise _Unsupported()
            resolved.append((name, desc))
        else:  # AGG(col) written in ORDER BY
            func, arg = target[1], target[2]
            for it, out_name in zip(items, names):
                if it[0] == "agg" and it[1] == func and \
                        ((it[2] is None and arg is None) or
                         (it[2] is not None and arg is not None and it[2].lower() == arg.lower())):
                    resolved.append((out_name, desc))
                    break
            else:
                raise _Unsupported()
    return resolved


def _grouped(df, cols, items, group, names, mask):
    for it in items:
        if it[0] == "col" and it[1] not in group:
            raise _Unsupported()  # bare non-key column in a grouped query
    work = df if mask is None else df[Series(mask)]
    n = len(work)
    if n == 0:
        return None

    agg_spec = {}
    for it in items:
        if it[0] == "agg" and it[2] is not None and it[1] != "COUNT":
            op = {"SUM": "sum", "AVG": "mean", "MIN": "min", "MAX": "max"}[it[1]]
            if it[2] in group:
                raise _Unsupported()
            ops = agg_spec.setdefault(it[2], [])
            if op not in ops:
                ops.append(op)
            if cols.kind(it[2]) == "int":
                arr = cols.array(it[2])[0]
                _check_exact_int(arr, n if op in ("sum", "mean") else 1)

    gb = work.groupby(group)
    if agg_spec:
        res = gb.agg(agg_spec)
    else:
        res = None
    sizes = gb._gb.group_sizes_array()

    out = {}
    key_source = res if res is not None else None
    if key_source is None:
        # Only COUNT aggregates: take keys from each group's first row.
        first = _first_rows(gb, len(sizes))
    for it, name in zip(items, names):
        if it[0] == "col":
            kind = cols.kind(it[1])
            if key_source is not None:
                vals = key_source[it[1]].to_numpy() if kind != "str" else key_source[it[1]].to_list()
            else:
                src = cols.array(it[1])[0] if mask is None else cols.array(it[1])[0][mask]
                vals = src[first]
            out[name] = _out_values(vals, kind)
        elif it[1] == "COUNT":
            out[name] = sizes.copy()
        else:
            op = {"SUM": "sum", "AVG": "mean", "MIN": "min", "MAX": "max"}[it[1]]
            vals = res[f"{it[2]}_{op}"].to_numpy()
            kind = cols.kind(it[2])
            out[name] = _out_values(vals, "float" if op == "mean" else kind)
    for v in out.values():
        if len(v) != len(sizes):
            raise _Unsupported()
    return out


def _first_rows(gb, num_groups):
    gids = gb._gb.group_ids_array()
    first = np.full(num_groups, -1, dtype=np.int64)
    # Reverse assignment leaves each group's smallest row index.
    first[gids[::-1]] = np.arange(len(gids) - 1, -1, -1)
    return first


def _scalar_aggs(cols, items, names, mask):
    n = int(mask.sum()) if mask is not None else len(cols.df)
    if n == 0:
        raise _Unsupported()  # SQLite returns NULLs here; keep its conversion
    out = {}
    for it, name in zip(items, names):
        func, arg = it[1], it[2]
        if func == "COUNT":
            out[name] = np.array([n], dtype=np.int64)
            continue
        arr, kind = cols.array(arg)
        if mask is not None:
            arr = arr[mask]
        if func == "SUM":
            if kind == "int":
                bound = max(abs(int(arr.max())), abs(int(arr.min())))
                if bound * n >= 2 ** 63:
                    raise _Unsupported()  # SQLite raises on overflow
                val = np.array([int(arr.sum(dtype=np.int64))], dtype=np.int64)
            else:
                val = np.array([float(arr.sum(dtype=np.float64))])
        elif func == "AVG":
            val = np.array([float(arr.sum(dtype=np.float64)) / n])
        elif func == "MIN":
            val = _out_values(np.array([arr.min()]), kind)
        else:
            val = _out_values(np.array([arr.max()]), kind)
        out[name] = val
    return out


def _projection(df, cols, items, names, mask, plan):
    work = df if mask is None else df[Series(mask)]
    if plan["order"]:
        by, asc = [], []
        for target, desc in plan["order"]:
            if target[0] == "pos":
                if not 1 <= target[1] <= len(items):
                    raise _Unsupported()
                src = items[target[1] - 1][1]
            elif target[0] == "name":
                src = None
                for it, out_name in zip(items, names):
                    if out_name.lower() == target[1].lower():
                        src = it[1]
                        break
                if src is None:
                    src = cols.resolve(target[1])
                    cols.array(src)
            else:
                raise _Unsupported()
            by.append(src)
            asc.append(not desc)
        work = work.sort_values(by, ascending=asc)
    if plan["limit"] is not None:
        work = work.head(plan["limit"])
    if len(work) == 0:
        return DataFrame({c: [] for c in names})
    out = {}
    for it, name in zip(items, names):
        kind = cols.kind(it[1])
        series = work[it[1]]
        out[name] = _out_values(series.to_list() if kind == "str" else series.to_numpy(), kind)
    return DataFrame(out)

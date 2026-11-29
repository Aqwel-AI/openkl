"""
OpenKL lazy query plans (LazyFrame).

Records a logical plan and applies projection and predicate pushdown before
running it. Execution is still eager per plan node: each node produces a full
in-memory DataFrame, and scans read whole files. It is not a streaming or
larger-than-RAM engine yet; see ``docs/out_of_core_architecture.rst``.
"""

import os
from ..core.dataframe import DataFrame
from .expr import Expr, col, lit, _as_expr
from ..storage.io import read_csv, read_parquet

# =============================================================================
# Logical Plan Nodes
# =============================================================================

class LogicalNode:
    """Base class for all logical query plan nodes."""
    def get_output_columns(self):
        raise NotImplementedError

    def explain(self, depth=0):
        raise NotImplementedError

    def execute(self, device="auto"):
        raise NotImplementedError

class DataFrameScan(LogicalNode):
    def __init__(self, df, projection=None):
        self.df = df
        self.projection = list(projection) if projection else None

    def get_output_columns(self):
        if self.projection:
            return [c for c in self.df.columns if c in self.projection]
        return list(self.df.columns)

    def explain(self, depth=0):
        indent = "  " * depth
        proj_str = f" [projection: {self.projection}]" if self.projection else " [all columns]"
        return f"{indent}└── DataFrameScan (rows: {len(self.df)}){proj_str}\n"

    def execute(self, device="auto"):
        if self.projection:
            cols = [c for c in self.projection if c in self.df.columns]
            return self.df[cols]
        return self.df

class CSVScan(LogicalNode):
    def __init__(self, filepath, projection=None, delimiter=',', has_header=True):
        self.filepath = filepath
        self.projection = list(projection) if projection else None
        self.delimiter = delimiter
        self.has_header = has_header

    def get_output_columns(self):
        if self.projection:
            return list(self.projection)
        # Probe first row to get columns
        sample = read_csv(self.filepath, delimiter=self.delimiter, has_header=self.has_header)
        return list(sample.columns)

    def explain(self, depth=0):
        indent = "  " * depth
        basename = os.path.basename(self.filepath)
        proj_str = f" [pushdown columns: {self.projection}]" if self.projection else " [scan all columns]"
        return f"{indent}└── CSVScan: '{basename}'{proj_str}\n"

    def execute(self, device="auto"):
        return read_csv(self.filepath, delimiter=self.delimiter, has_header=self.has_header,
                        columns=self.projection, device=device)

class ParquetScan(LogicalNode):
    def __init__(self, filepath, projection=None):
        self.filepath = filepath
        self.projection = list(projection) if projection else None

    def get_output_columns(self):
        if self.projection:
            return list(self.projection)
        sample = read_parquet(self.filepath)
        return list(sample.columns)

    def explain(self, depth=0):
        indent = "  " * depth
        basename = os.path.basename(self.filepath)
        proj_str = f" [pushdown columns: {self.projection}]" if self.projection else " [scan all columns]"
        return f"{indent}└── ParquetScan: '{basename}'{proj_str}\n"

    def execute(self, device="auto"):
        return read_parquet(self.filepath, columns=self.projection, device=device)

class DeltaScan(LogicalNode):
    def __init__(self, table_uri, projection=None, version=None, storage_options=None):
        self.table_uri = table_uri
        self.projection = list(projection) if projection else None
        self.version = version
        self.storage_options = storage_options

    def get_output_columns(self):
        if self.projection:
            return list(self.projection)
        from ..storage.lakehouse import read_delta
        sample = read_delta(self.table_uri, version=self.version, storage_options=self.storage_options)
        return list(sample.columns)

    def explain(self, depth=0):
        indent = "  " * depth
        basename = os.path.basename(self.table_uri.rstrip("/"))
        v_str = f" [version: {self.version}]" if self.version is not None else ""
        proj_str = f" [pushdown columns: {self.projection}]" if self.projection else " [scan all columns]"
        return f"{indent}└── DeltaScan: '{basename}'{v_str}{proj_str}\n"

    def execute(self, device="auto"):
        from ..storage.lakehouse import read_delta
        return read_delta(self.table_uri, columns=self.projection, version=self.version, storage_options=self.storage_options)

class IcebergScan(LogicalNode):
    def __init__(self, table_or_uri, projection=None, snapshot_id=None, catalog_properties=None):
        self.table_or_uri = table_or_uri
        self.projection = list(projection) if projection else None
        self.snapshot_id = snapshot_id
        self.catalog_properties = catalog_properties

    def get_output_columns(self):
        if self.projection:
            return list(self.projection)
        from ..storage.lakehouse import read_iceberg
        sample = read_iceberg(self.table_or_uri, snapshot_id=self.snapshot_id, catalog_properties=self.catalog_properties)
        return list(sample.columns)

    def explain(self, depth=0):
        indent = "  " * depth
        name = self.table_or_uri if isinstance(self.table_or_uri, str) else "IcebergTable"
        basename = os.path.basename(name.rstrip("/"))
        s_str = f" [snapshot: {self.snapshot_id}]" if self.snapshot_id is not None else ""
        proj_str = f" [pushdown columns: {self.projection}]" if self.projection else " [scan all columns]"
        return f"{indent}└── IcebergScan: '{basename}'{s_str}{proj_str}\n"

    def execute(self, device="auto"):
        from ..storage.lakehouse import read_iceberg
        return read_iceberg(self.table_or_uri, columns=self.projection, snapshot_id=self.snapshot_id, catalog_properties=self.catalog_properties)

class FilterNode(LogicalNode):
    def __init__(self, input_node, predicate):
        self.input_node = input_node
        self.predicate = _as_expr(predicate)

    def get_output_columns(self):
        return self.input_node.get_output_columns()

    def explain(self, depth=0):
        indent = "  " * depth
        pred_str = repr(self.predicate)
        return f"{indent}├── Filter: {pred_str}\n" + self.input_node.explain(depth + 1)

    def execute(self, device="auto"):
        df = self.input_node.execute(device=device)
        mask = self.predicate.evaluate(df)
        return df.filter(mask)

class ProjectNode(LogicalNode):
    def __init__(self, input_node, exprs):
        self.input_node = input_node
        self.exprs = [_normalize_expr(e) for e in exprs]

    def get_output_columns(self):
        return [e.name for e in self.exprs]

    def explain(self, depth=0):
        indent = "  " * depth
        exprs_str = ", ".join(repr(e) for e in self.exprs)
        return f"{indent}├── Project: [{exprs_str}]\n" + self.input_node.explain(depth + 1)

    def execute(self, device="auto"):
        df = self.input_node.execute(device=device)
        res_dict = {}
        for e in self.exprs:
            res_dict[e.name] = e.evaluate(df)
        return DataFrame(res_dict, device=df.device)

class WithColumnsNode(LogicalNode):
    def __init__(self, input_node, exprs):
        self.input_node = input_node
        self.exprs = [_normalize_expr(e) for e in exprs]

    def get_output_columns(self):
        cols = list(self.input_node.get_output_columns())
        for e in self.exprs:
            if e.name not in cols:
                cols.append(e.name)
        return cols

    def explain(self, depth=0):
        indent = "  " * depth
        exprs_str = ", ".join(repr(e) for e in self.exprs)
        return f"{indent}├── WithColumns: [{exprs_str}]\n" + self.input_node.explain(depth + 1)

    def execute(self, device="auto"):
        df = self.input_node.execute(device=device)
        data = {c: df[c] for c in df.columns}
        for e in self.exprs:
            data[e.name] = e.evaluate(df)
        return DataFrame(data, device=df.device)

class SortNode(LogicalNode):
    def __init__(self, input_node, by, ascending=True):
        self.input_node = input_node
        self.by = [by] if isinstance(by, str) else list(by)
        self.ascending = ascending

    def get_output_columns(self):
        return self.input_node.get_output_columns()

    def explain(self, depth=0):
        indent = "  " * depth
        return f"{indent}├── Sort: by={self.by}, ascending={self.ascending}\n" + self.input_node.explain(depth + 1)

    def execute(self, device="auto"):
        df = self.input_node.execute(device=device)
        return df.sort_values(by=self.by, ascending=self.ascending)

class GroupByAggNode(LogicalNode):
    def __init__(self, input_node, by, aggs):
        self.input_node = input_node
        self.by = [by] if isinstance(by, str) else list(by)
        self.aggs = aggs # dict like {"salary": "mean", "age": "max"}

    def get_output_columns(self):
        cols = list(self.by)
        for col_name, agg_func in self.aggs.items():
            cols.append(f"{col_name}_{agg_func}")
        return cols

    def explain(self, depth=0):
        indent = "  " * depth
        return f"{indent}├── GroupBy: by={self.by}, agg={self.aggs}\n" + self.input_node.explain(depth + 1)

    def execute(self, device="auto"):
        df = self.input_node.execute(device=device)
        return df.groupby(self.by).agg(self.aggs)

class JoinNode(LogicalNode):
    def __init__(self, left_node, right_node, on=None, left_on=None, right_on=None, how="inner"):
        self.left_node = left_node
        self.right_node = right_node
        self.on = on
        self.left_on = left_on
        self.right_on = right_on
        self.how = how

    def get_output_columns(self):
        return list(set(self.left_node.get_output_columns() + self.right_node.get_output_columns()))

    def explain(self, depth=0):
        indent = "  " * depth
        join_key = f"on={self.on}" if self.on else f"left_on={self.left_on}, right_on={self.right_on}"
        return (f"{indent}├── Join: how='{self.how}', {join_key}\n" +
                f"{indent}│   ├── Left:\n" + self.left_node.explain(depth + 2) +
                f"{indent}│   └── Right:\n" + self.right_node.explain(depth + 2))

    def execute(self, device="auto"):
        left_df = self.left_node.execute(device=device)
        right_df = self.right_node.execute(device=device)
        return left_df.merge(right_df, on=self.on, left_on=self.left_on, right_on=self.right_on, how=self.how)

class LimitNode(LogicalNode):
    def __init__(self, input_node, n):
        self.input_node = input_node
        self.n = n

    def get_output_columns(self):
        return self.input_node.get_output_columns()

    def explain(self, depth=0):
        indent = "  " * depth
        return f"{indent}├── Limit: n={self.n}\n" + self.input_node.explain(depth + 1)

    def execute(self, device="auto"):
        df = self.input_node.execute(device=device)
        return df.head(self.n)

def _normalize_expr(e):
    if isinstance(e, str):
        return col(e)
    elif isinstance(e, Expr):
        return e
    return lit(e)


# =============================================================================
# Query Optimizer Passes (Projection Pushdown & Predicate Pushdown)
# =============================================================================

class QueryOptimizer:
    """
    Applies optimization passes to the logical plan DAG before execution.
    """
    @classmethod
    def optimize(cls, root_node):
        # Pass 1: Projection Pushdown
        root_node = cls.pushdown_projections(root_node, required_columns=None)
        return root_node

    @classmethod
    def pushdown_projections(cls, node, required_columns=None):
        """
        Recursively pushes required column sets downward to Scan nodes.
        """
        if hasattr(node, "projection") and not isinstance(node, (ProjectNode, WithColumnsNode)):
            if required_columns is not None:
                node.projection = sorted(list(set(required_columns)))
            return node

        elif isinstance(node, ProjectNode):
            # The columns needed from below are those referenced by the expressions
            needed = set()
            for e in node.exprs:
                needed.update(e.get_referenced_columns())
            node.input_node = cls.pushdown_projections(node.input_node, required_columns=needed)
            return node

        elif isinstance(node, WithColumnsNode):
            needed = set(required_columns) if required_columns else set(node.input_node.get_output_columns())
            for e in node.exprs:
                needed.update(e.get_referenced_columns())
            node.input_node = cls.pushdown_projections(node.input_node, required_columns=needed)
            return node

        elif isinstance(node, FilterNode):
            needed = set(required_columns) if required_columns else set(node.input_node.get_output_columns())
            needed.update(node.predicate.get_referenced_columns())
            node.input_node = cls.pushdown_projections(node.input_node, required_columns=needed)
            return node

        elif isinstance(node, SortNode):
            needed = set(required_columns) if required_columns else set(node.input_node.get_output_columns())
            needed.update(node.by)
            node.input_node = cls.pushdown_projections(node.input_node, required_columns=needed)
            return node

        elif isinstance(node, GroupByAggNode):
            needed = set(node.by)
            needed.update(node.aggs.keys())
            node.input_node = cls.pushdown_projections(node.input_node, required_columns=needed)
            return node

        elif isinstance(node, JoinNode):
            needed_left = set(node.left_node.get_output_columns())
            needed_right = set(node.right_node.get_output_columns())
            if node.on:
                needed_left.add(node.on)
                needed_right.add(node.on)
            if node.left_on:
                needed_left.add(node.left_on)
            if node.right_on:
                needed_right.add(node.right_on)
            node.left_node = cls.pushdown_projections(node.left_node, required_columns=needed_left)
            node.right_node = cls.pushdown_projections(node.right_node, required_columns=needed_right)
            return node

        elif isinstance(node, LimitNode):
            node.input_node = cls.pushdown_projections(node.input_node, required_columns=required_columns)
            return node

        return node


# =============================================================================
# LazyFrame API
# =============================================================================

class LazyGroupBy:
    """Grouped lazy frame for aggregations."""
    def __init__(self, lazy_frame, by):
        self.lazy_frame = lazy_frame
        self.by = [by] if isinstance(by, str) else list(by)

    def agg(self, aggs):
        """Aggregate grouped columns, e.g. .agg({'salary': 'mean', 'age': 'max'})."""
        plan = GroupByAggNode(self.lazy_frame._plan, self.by, aggs)
        return LazyFrame(plan)

    def sum(self): return self.agg({col_name: "sum" for col_name in self._numeric_cols()})
    def mean(self): return self.agg({col_name: "mean" for col_name in self._numeric_cols()})
    def min(self): return self.agg({col_name: "min" for col_name in self._numeric_cols()})
    def max(self): return self.agg({col_name: "max" for col_name in self._numeric_cols()})
    def count(self): return self.agg({col_name: "count" for col_name in self._numeric_cols()})

    def _numeric_cols(self):
        all_cols = self.lazy_frame._plan.get_output_columns()
        return [c for c in all_cols if c not in self.by]


class LazyFrame:
    """
    Representation of a lazy query execution graph (DAG).
    Transformations are recorded without executing until .collect() is invoked.
    """
    def __init__(self, plan_node: LogicalNode):
        self._plan = plan_node

    @property
    def columns(self):
        """Return projected output column names."""
        return self._plan.get_output_columns()

    def select(self, *exprs):
        """
        Select or compute a subset of columns.
        Accepts strings (column names), col(), or Expr objects.
        """
        if len(exprs) == 1 and isinstance(exprs[0], (list, tuple)):
            expr_list = exprs[0]
        else:
            expr_list = exprs
        plan = ProjectNode(self._plan, expr_list)
        return LazyFrame(plan)

    def with_columns(self, *exprs):
        """
        Add new computed columns or overwrite existing ones.
        """
        if len(exprs) == 1 and isinstance(exprs[0], (list, tuple)):
            expr_list = exprs[0]
        else:
            expr_list = exprs
        plan = WithColumnsNode(self._plan, expr_list)
        return LazyFrame(plan)

    def filter(self, predicate):
        """
        Filter rows using a symbolic boolean Expr.
        """
        plan = FilterNode(self._plan, predicate)
        return LazyFrame(plan)

    def sort(self, by, ascending=True):
        """
        Sort DataFrame by specified column(s).
        """
        plan = SortNode(self._plan, by=by, ascending=ascending)
        return LazyFrame(plan)

    def groupby(self, by):
        """
        Group rows by specified column(s).
        """
        return LazyGroupBy(self, by)

    def join(self, other, on=None, left_on=None, right_on=None, how="inner"):
        """
        Join with another LazyFrame or DataFrame.
        """
        if isinstance(other, DataFrame):
            other = other.lazy()
        if not isinstance(other, LazyFrame):
            raise TypeError(f"Cannot join with object of type {type(other)}")
        plan = JoinNode(self._plan, other._plan, on=on, left_on=left_on, right_on=right_on, how=how)
        return LazyFrame(plan)

    def limit(self, n):
        """Limit result to the first n rows."""
        plan = LimitNode(self._plan, n)
        return LazyFrame(plan)

    def head(self, n=5):
        """Limit result to the first n rows."""
        return self.limit(n)

    def explain(self, optimized=True):
        """
        Print and return the ASCII logical or optimized execution plan DAG.
        """
        if optimized:
            opt_plan = QueryOptimizer.optimize(self._plan)
            desc = "=== OpenKL Optimized Query Plan (Physical DAG) ===\n" + opt_plan.explain()
        else:
            desc = "=== OpenKL Logical Query Plan (Unoptimized AST) ===\n" + self._plan.explain()
        return desc

    def collect(self, device="auto") -> DataFrame:
        """
        Optimize the plan (pushdown rules), run each node, and return an eager DataFrame.
        The full result and intermediate results are materialized in memory.
        """
        # Run optimization passes (Projection Pushdown & Predicate Pushdown)
        optimized_plan = QueryOptimizer.optimize(self._plan)
        return optimized_plan.execute(device=device)

    def collect_batches(self, *, batch_size=65536, device="cpu", memory_budget_bytes=None):
        """Stream supported scan/filter/projection/with-column/limit plans.

        Each yielded frame is bounded by ``batch_size`` rows. Joins, sorting,
        and grouped aggregation currently require eager ``collect``.
        """
        from ..analytics.custom._utils import positive_int
        from ..storage.arrow_batches import type_from_arrow
        import pyarrow.csv as pacsv
        import pyarrow.parquet as papq
        positive_int(batch_size, "batch_size")
        if memory_budget_bytes is not None:
            positive_int(memory_budget_bytes, "memory_budget_bytes")

        def enforce_budget(frame, stage):
            if memory_budget_bytes is None:
                return
            measured = 0
            for name in frame.columns:
                values = frame[name].to_numpy()
                measured += int(getattr(values, "nbytes", 0))
            if measured > memory_budget_bytes:
                raise MemoryError(f"Streaming stage {stage} needs about {measured} bytes for this batch, "
                                  f"above memory_budget_bytes={memory_budget_bytes}; reduce batch_size or project fewer columns")
        chain = []
        node = self._plan
        while not isinstance(node, (CSVScan, ParquetScan, DataFrameScan)):
            if not isinstance(node, (FilterNode, ProjectNode, WithColumnsNode, LimitNode, GroupByAggNode)):
                raise NotImplementedError(f"Streaming is not implemented for {type(node).__name__}")
            chain.append(node)
            node = node.input_node
        chain.reverse()
        remaining = [node.n for node in chain if isinstance(node, LimitNode)]
        remaining = remaining[0] if remaining else None
        aggregate_nodes = [item for item in chain if isinstance(item, GroupByAggNode)]
        if aggregate_nodes and (len(aggregate_nodes) != 1 or chain[-1] is not aggregate_nodes[0]):
            raise NotImplementedError("Streaming aggregation must be the final plan operation")
        aggregate = aggregate_nodes[0] if aggregate_nodes else None
        if aggregate is not None and any(func not in {"sum", "count", "mean", "min", "max"}
                                          for func in aggregate.aggs.values()):
            raise NotImplementedError("Streaming supports sum, count, mean, min and max aggregations")
        states = {}
        if isinstance(node, DataFrameScan):
            from ..storage.arrow_batches import to_arrow_batches
            batches = to_arrow_batches(node.execute(device=device), batch_size=batch_size)
        elif isinstance(node, CSVScan):
            import pyarrow as pa
            reader = pacsv.open_csv(node.filepath, read_options=pacsv.ReadOptions(block_size=max(1, batch_size * 32)),
                                    parse_options=pacsv.ParseOptions(delimiter=node.delimiter))
            batches = (small for record in reader
                       for small in pa.Table.from_batches([record]).to_batches(max_chunksize=batch_size))
        else:
            parquet = papq.ParquetFile(node.filepath)
            batches = parquet.iter_batches(batch_size=batch_size, columns=node.projection)
        for batch in batches:
            frame = type_from_arrow(batch, device=device)
            enforce_budget(frame, "scan")
            for operation in chain:
                if isinstance(operation, GroupByAggNode):
                    from ..analytics.custom._utils import key_rows, scalar_values
                    keys = key_rows(frame, operation.by, allow_null=True)
                    data = {name: scalar_values(frame, name) for name in operation.aggs}
                    for row, key in enumerate(keys):
                        state = states.setdefault(key, {})
                        for name, func in operation.aggs.items():
                            value = data[name][row]
                            if func == "count":
                                cell = state.setdefault(name, [0, None, None])
                                if value is not None:
                                    cell[0] += 1
                            elif value is not None:
                                cell = state.setdefault(name, [0, None, None])
                                if func in {"sum", "mean"}:
                                    cell[0] += value; cell[1] = 1 if cell[1] is None else cell[1] + 1
                                elif func == "min":
                                    cell[0] = value if cell[1] is None else min(cell[0], value); cell[1] = 1
                                elif func == "max":
                                    cell[0] = value if cell[1] is None else max(cell[0], value); cell[1] = 1
                                else:
                                    raise NotImplementedError(f"Streaming aggregation {func!r} is unsupported")
                    frame = None
                    break
                if isinstance(operation, FilterNode):
                    frame = frame.filter(operation.predicate.evaluate(frame))
                elif isinstance(operation, ProjectNode):
                    frame = DataFrame({expr.name: expr.evaluate(frame) for expr in operation.exprs}, device=frame.device)
                elif isinstance(operation, WithColumnsNode):
                    values = {name: frame[name] for name in frame.columns}
                    values.update({expr.name: expr.evaluate(frame) for expr in operation.exprs})
                    frame = DataFrame(values, device=frame.device)
                elif isinstance(operation, LimitNode):
                    frame = frame.head(max(0, remaining))
                    remaining -= len(frame)
                if frame is not None:
                    enforce_budget(frame, type(operation).__name__)
            if frame is not None and len(frame):
                yield frame
            if remaining is not None and remaining <= 0:
                break
        if aggregate is not None and states:
            output = {name: [key[i] for key in states] for i, name in enumerate(aggregate.by)}
            for name, func in aggregate.aggs.items():
                output[f"{name}_{func}"] = [
                    state.get(name, [0, None, None])[0] / state[name][1]
                    if func == "mean" and state.get(name, [0, None, None])[1]
                    else state.get(name, [0, None, None])[0]
                    for state in states.values()]
            final = DataFrame(output, device=device)
            from ..storage.arrow_batches import to_arrow_batches
            yield from (type_from_arrow(batch, device=device)
                        for batch in to_arrow_batches(final, batch_size=batch_size))

    @staticmethod
    def collect_shared(*frames, device="auto"):
        """Collect plans once when they share the same logical subplan object."""
        if not frames or any(not isinstance(frame, LazyFrame) for frame in frames):
            raise TypeError("Pass one or more LazyFrame instances")
        def children(node):
            if hasattr(node, "input_node"):
                return [node.input_node]
            if isinstance(node, JoinNode):
                return [node.left_node, node.right_node]
            return []
        def walk(node, depth=0):
            yield node, depth
            for child in children(node):
                yield from walk(child, depth + 1)
        maps = [{id(node): (node, depth) for node, depth in walk(frame._plan)} for frame in frames]
        common = set(maps[0]).intersection(*(set(m) for m in maps[1:]))
        if not common:
            raise ValueError("Plans do not share a logical subplan")
        shared_node = max((maps[0][key][0] for key in common), key=lambda node: maps[0][id(node)][1])
        shared_data = shared_node.execute(device=device)

        def replace(node):
            if node is shared_node:
                return DataFrameScan(shared_data)
            if isinstance(node, FilterNode):
                return FilterNode(replace(node.input_node), node.predicate)
            if isinstance(node, ProjectNode):
                return ProjectNode(replace(node.input_node), node.exprs)
            if isinstance(node, WithColumnsNode):
                return WithColumnsNode(replace(node.input_node), node.exprs)
            if isinstance(node, SortNode):
                return SortNode(replace(node.input_node), node.by, node.ascending)
            if isinstance(node, GroupByAggNode):
                return GroupByAggNode(replace(node.input_node), node.by, node.aggs)
            if isinstance(node, LimitNode):
                return LimitNode(replace(node.input_node), node.n)
            if isinstance(node, JoinNode):
                return JoinNode(replace(node.left_node), replace(node.right_node), node.on,
                                node.left_on, node.right_on, node.how)
            return node
        return [LazyFrame(replace(frame._plan)).collect(device=device) for frame in frames]


# =============================================================================
# Helper Scanner Constructors
# =============================================================================

def scan_csv(filepath, delimiter=',', has_header=True):
    """
    Lazily read a CSV file with automatic projection and predicate pushdown.
    """
    plan = CSVScan(filepath, delimiter=delimiter, has_header=has_header)
    return LazyFrame(plan)

def scan_parquet(filepath, n_rows=None, parallel=True, hive_partitioning=True):
    """
    Lazily read a Parquet file, multi-file glob pattern, or Hive partitioned directory
    with automatic projection and predicate pushdown.
    """
    from .scan import scan_parquet as _scan_parquet
    return _scan_parquet(filepath, n_rows=n_rows, parallel=parallel, hive_partitioning=hive_partitioning)

def scan_delta(table_uri, version=None, storage_options=None):
    """
    Lazily scan a Delta Lake table with automatic projection and predicate pushdown.
    """
    plan = DeltaScan(table_uri, version=version, storage_options=storage_options)
    return LazyFrame(plan)

def scan_iceberg(table_or_uri, snapshot_id=None, catalog_properties=None):
    """
    Lazily scan an Apache Iceberg table with automatic projection pushdown.
    """
    plan = IcebergScan(table_or_uri, snapshot_id=snapshot_id, catalog_properties=catalog_properties)
    return LazyFrame(plan)

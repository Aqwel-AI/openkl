"""Batch execution with optional SQLite disk-backed blocking operators.

SQLite is used as an explicit CPU spill backend, never as a claimed native GPU
kernel. The budget caps Arrow batch payloads and configures SQLite's page cache;
it is not a process RSS limit (decoders and Python also allocate memory).
"""

from contextlib import closing
import math
import sqlite3
import tempfile
from pathlib import Path


def collect_batches(frame, *, batch_size, device, memory_budget_bytes, spill, temp_dir, engine="python"):
    import pyarrow as pa
    from .lazy import (CSVScan, ParquetScan, DataFrameScan, FilterNode, ProjectNode,
                       WithColumnsNode, LimitNode, GroupByAggNode, JoinNode, SortNode,
                       QueryOptimizer, _copy_plan)
    from .scan import MultiFileParquetScanNode, _planned_groups
    from ..core.dataframe import DataFrame
    from ..storage.arrow_batches import type_from_arrow
    from .custom._utils import positive_int
    from ..device_context import require_cpu
    require_cpu("LazyFrame.collect_batches")
    positive_int(batch_size, "batch_size")
    if memory_budget_bytes is not None:
        positive_int(memory_budget_bytes, "memory_budget_bytes")
    if not isinstance(spill, bool):
        raise TypeError("spill must be a bool")
    if str(device).lower() not in {"cpu", "auto"}:
        raise ValueError("Batch execution uses the CPU; device must be 'cpu' or 'auto'")

    def checked(table, stage):
        if memory_budget_bytes is not None and table.nbytes > memory_budget_bytes:
            raise MemoryError(f"Streaming stage {stage}: Arrow batch payload {table.nbytes} exceeds "
                              f"memory_budget_bytes={memory_budget_bytes}; reduce batch_size")
        return table

    def to_frame(table, stage):
        return type_from_arrow(checked(table, stage), device="cpu")

    def scan(node):
        import pyarrow.csv as csv
        import pyarrow.parquet as pq
        if isinstance(node, DataFrameScan):
            # Slice the existing frame before Arrow conversion, avoiding a full copy.
            df = node.execute(device="cpu")
            for start in range(0, max(1, len(df)), batch_size):
                yield df.iloc[start:start + batch_size]
        elif isinstance(node, CSVScan):
            names = None
            if not node.has_header:
                import csv as csv_std
                with open(node.filepath, newline="", encoding="utf-8-sig") as source:
                    first = next(csv_std.reader(source, delimiter=node.delimiter), [])
                names = [f"col_{i}" for i in range(len(first))]
            options = csv.ReadOptions(column_names=names, block_size=max(1024, batch_size * 32))
            with csv.open_csv(node.filepath, read_options=options,
                              parse_options=csv.ParseOptions(delimiter=node.delimiter),
                              convert_options=csv.ConvertOptions(include_columns=node.projection)) as reader:
                seen = False
                for record in reader:
                    for small in pa.Table.from_batches([record]).to_batches(max_chunksize=batch_size):
                        seen = True
                        yield to_frame(small, "CSVScan")
                if not seen:
                    yield to_frame(reader.schema.empty_table(), "CSVScan")
        elif isinstance(node, ParquetScan):
            with pq.ParquetFile(node.filepath) as reader:
                seen = False
                for record in reader.iter_batches(batch_size=batch_size, columns=node.projection):
                    seen = True
                    yield to_frame(record, "ParquetScan")
                if not seen:
                    table = reader.schema_arrow.empty_table()
                    yield to_frame(table.select(node.projection) if node.projection else table, "ParquetScan")
        elif isinstance(node, MultiFileParquetScanNode):
            from .scan import ParquetScanner
            scanner = ParquetScanner(node.source, columns=node.projection, filters=node.filters, parallel=False)
            seen = False
            for path in scanner.prune_files():
                with pq.ParquetFile(path) as reader:
                    names = [name for name in (node.projection or scanner.schema_columns)
                             if name in reader.schema_arrow.names]
                    groups = _planned_groups(reader.metadata, node.filters)
                    for record in reader.iter_batches(batch_size=batch_size, row_groups=groups, columns=names):
                        table = pa.Table.from_batches([record])
                        for key, value in scanner.file_partitions[path].items():
                            if node.projection is None or key in node.projection:
                                if key in table.column_names:
                                    table = table.drop([key])
                                table = table.append_column(key, pa.array([value] * len(table)))
                        if node.projection:
                            table = table.select(node.projection)
                        for predicate in node.filters:
                            if isinstance(predicate, tuple):
                                import pyarrow.compute as pc
                                name, op, value = predicate
                                funcs = {"=": pc.equal, "==": pc.equal, "!=": pc.not_equal,
                                         ">": pc.greater, ">=": pc.greater_equal,
                                         "<": pc.less, "<=": pc.less_equal}
                                if op not in funcs:
                                    raise NotImplementedError(f"Unsupported scan filter {op}")
                                table = table.filter(funcs[op](table[name], value))
                        result = to_frame(table, "MultiFileParquetScan")
                        for predicate in node.filters:
                            if callable(predicate):
                                result = result.filter(predicate(result))
                        seen = True
                        yield result
            if not seen:
                with pq.ParquetFile(scanner.all_files[0]) as reader:
                    table = reader.schema_arrow.empty_table()
                    for key, value in scanner.file_partitions[scanner.all_files[0]].items():
                        if key not in table.column_names:
                            table = table.append_column(key, pa.array([], type=pa.scalar(value).type))
                    yield to_frame(table.select(node.projection or scanner.schema_columns), "MultiFileParquetScan")
        else:
            raise NotImplementedError(f"Batch scanning is not implemented for {type(node).__name__}")

    def affinity(dtype):
        if pa.types.is_boolean(dtype) or pa.types.is_signed_integer(dtype):
            return "INTEGER"
        if pa.types.is_floating(dtype):
            return "REAL"
        if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or pa.types.is_null(dtype):
            return "TEXT"
        raise TypeError(f"Spill supports signed integers, floats, booleans and strings; got {dtype}")

    def load(db, name, iterator):
        schema = None
        try:
            for df in iterator:
                table = checked(df.to_arrow(), "spill input")
                if schema is None:
                    schema = table.schema
                    definitions = ", ".join(f'c{i} {affinity(field.type)}' for i, field in enumerate(schema))
                    db.execute(f'CREATE TABLE {name} (_seq INTEGER PRIMARY KEY, {definitions})')
                elif schema != table.schema:
                    raise TypeError("Spill input schema changed between batches")
                columns = [column.to_pylist() for column in table.columns]
                slots = ",".join("?" for _ in columns)
                names = ",".join(f"c{i}" for i in range(len(columns)))
                def normalized_rows():
                    for row in zip(*columns):
                        yield tuple(None if isinstance(value, float) and math.isnan(value) else value for value in row)
                db.executemany(f"INSERT INTO {name} ({names}) VALUES ({slots})", normalized_rows())
                db.commit()
        finally:
            iterator.close()
        if schema is None:
            raise ValueError("Spill input did not provide an output schema")
        return schema

    def rows(db, query, schema):
        cursor = db.execute(query)
        seen = False
        try:
            while True:
                values = cursor.fetchmany(batch_size)
                if not values:
                    break
                seen = True
                arrays = []
                for i, field in enumerate(schema):
                    data = [row[i] for row in values]
                    if pa.types.is_boolean(field.type):
                        data = [None if v is None else bool(v) for v in data]
                    arrays.append(pa.array(data, type=field.type))
                yield to_frame(pa.Table.from_arrays(arrays, schema=schema), "spill output")
            if not seen:
                yield to_frame(schema.empty_table(), "spill output")
        finally:
            cursor.close()

    def blocking(node):
        if not spill:
            if isinstance(node, GroupByAggNode):
                yield from grouped_in_memory(node)
                return
            raise NotImplementedError(f"{type(node).__name__} requires spill=True in batch execution")
        with tempfile.TemporaryDirectory(prefix="openkl-spill-", dir=temp_dir) as directory:
            with closing(sqlite3.connect(str(Path(directory) / "query.sqlite"))) as db:
                db.execute("PRAGMA temp_store=FILE")
                db.execute("PRAGMA mmap_size=0")
                cache_kib = max(1, (memory_budget_bytes or 8 * 1024 * 1024) // 1024)
                db.execute(f"PRAGMA cache_size=-{cache_kib}")
                db.execute("PRAGMA journal_mode=OFF")
                if isinstance(node, JoinNode):
                    left = load(db, "a", stream(node.left_node))
                    right = load(db, "b", stream(node.right_node))
                    def key_list(key):
                        return [key] if isinstance(key, str) else list(key or [])
                    lk = key_list(node.on if node.on is not None else node.left_on)
                    rk = key_list(node.on if node.on is not None else node.right_on)
                    if node.how not in {"inner", "left", "right", "outer", "cross"}:
                        raise NotImplementedError(f"Spill join {node.how!r} is unsupported")
                    if node.how != "cross" and (not lk or len(lk) != len(rk)):
                        raise ValueError("Join requires matching nonempty key lists")
                    for a, b in zip(lk, rk):
                        if left.field(a).type != right.field(b).type:
                            raise TypeError("Spill join keys must have the same Arrow dtype")
                    condition = " AND ".join(f"a.c{left.get_field_index(a)} IS b.c{right.get_field_index(b)}"
                                             for a, b in zip(lk, rk)) or "1"
                    shared = {a for a, b in zip(lk, rk) if a == b} if node.how != "cross" else set()
                    overlap = set(left.names) & set(right.names) - shared
                    fields, selections = [], []
                    for i, field in enumerate(left):
                        name = field.name + "_x" if field.name in overlap else field.name
                        expression = f"a.c{i}"
                        if field.name in shared and node.how in {"right", "outer"}:
                            expression = f"COALESCE(a.c{i}, b.c{right.get_field_index(field.name)})"
                        fields.append(pa.field(name, field.type)); selections.append(expression)
                    for i, field in enumerate(right):
                        if field.name in shared:
                            continue
                        fields.append(pa.field(field.name + "_y" if field.name in overlap else field.name, field.type))
                        selections.append(f"b.c{i}")
                    schema = pa.schema(fields)
                    if len(set(schema.names)) != len(schema.names):
                        raise ValueError("Join suffixes produce duplicate output column names")
                    selected = ",".join(selections)
                    if node.how == "cross":
                        query = f"SELECT {selected} FROM a CROSS JOIN b ORDER BY a._seq,b._seq"
                    elif node.how == "right":
                        query = f"SELECT {selected} FROM b LEFT JOIN a ON {condition} ORDER BY b._seq,a._seq"
                    elif node.how == "outer":
                        # SQLite compound ORDER BY expressions must be projected first.
                        query = f"SELECT {','.join('c'+str(i) for i in range(len(schema)))} FROM (" + (
                            f"SELECT {','.join(expr+' AS c'+str(i) for i,expr in enumerate(selections))}, "
                            f"a._seq AS la,b._seq AS rb FROM a LEFT JOIN b ON {condition} UNION ALL "
                            f"SELECT {selected},a._seq,b._seq FROM b LEFT JOIN a ON {condition} WHERE a._seq IS NULL"
                        ) + ") ORDER BY la IS NULL,la,rb"
                    else:
                        mode = "LEFT JOIN" if node.how == "left" else "JOIN"
                        query = f"SELECT {selected} FROM a {mode} b ON {condition} ORDER BY a._seq,b._seq"
                    # Disk-backed indexes avoid a Python hash map, including hot-key joins.
                    if lk:
                        db.execute(f"CREATE INDEX ai ON a ({','.join('c'+str(left.get_field_index(k)) for k in lk)})")
                        db.execute(f"CREATE INDEX bi ON b ({','.join('c'+str(right.get_field_index(k)) for k in rk)})")
                    yield from rows(db, query, schema)
                else:
                    source = load(db, "a", stream(node.input_node))
                    if isinstance(node, GroupByAggNode):
                        keys = [f"c{source.get_field_index(name)}" for name in node.by]
                        if not keys or any(source.get_field_index(name) < 0 for name in node.by):
                            raise ValueError("Groupby requires existing key columns")
                        fields = [source.field(name) for name in node.by]
                        selections = list(keys)
                        for name, func in node.aggs.items():
                            if func not in {"sum", "count", "mean", "min", "max"}:
                                raise NotImplementedError(f"Spill aggregation {func!r} is unsupported")
                            field = source.field(name)
                            if func in {"sum", "mean"} and not (pa.types.is_integer(field.type) or pa.types.is_floating(field.type)):
                                raise TypeError(f"{func} requires a numeric column")
                            column = f"c{source.get_field_index(name)}"
                            expression = f"{'AVG' if func == 'mean' else func.upper()}({column})"
                            if func == "sum":
                                expression = f"COALESCE({expression},0)"
                            selections.append(expression)
                            dtype = pa.int64() if func == "count" or (func == "sum" and pa.types.is_integer(field.type)) else pa.float64() if func == "mean" else field.type
                            fields.append(pa.field(f"{name}_{func}", dtype))
                        query = (f"SELECT {','.join(selections)} FROM a WHERE " +
                                 " AND ".join(f"{key} IS NOT NULL" for key in keys) +
                                 f" GROUP BY {','.join(keys)} ORDER BY MIN(_seq)")
                        yield from rows(db, query, pa.schema(fields))
                    else:
                        ascending = [node.ascending] * len(node.by) if isinstance(node.ascending, bool) else node.ascending
                        if len(ascending) != len(node.by):
                            raise ValueError("ascending must match the sort keys")
                        ordering = []
                        for name, asc in zip(node.by, ascending):
                            column = f"c{source.get_field_index(name)}"
                            source.field(name)
                            ordering += [f"{column} IS NULL", f"{column} {'ASC' if asc else 'DESC'}"]
                        ordering.append("_seq")
                        yield from rows(db, f"SELECT {','.join('c'+str(i) for i in range(len(source)))} FROM a ORDER BY {','.join(ordering)}", source)

    def grouped_in_memory(node):
        """Keep legacy batch grouping available; spill=True avoids this key map."""
        schema = None
        states = {}
        for df in stream(node.input_node):
            table = checked(df.to_arrow(), "groupby input")
            if schema is None:
                fields = [table.schema.field(name) for name in node.by]
                if not fields:
                    raise ValueError("Groupby requires at least one key")
                for name, func in node.aggs.items():
                    if func not in {"sum", "count", "mean", "min", "max"}:
                        raise NotImplementedError(f"Streaming aggregation {func!r} is unsupported")
                    dtype = table.schema.field(name).type
                    if func in {"sum", "mean"} and not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype)):
                        raise TypeError(f"{func} requires a numeric column")
                    dtype = pa.int64() if func == "count" or (func == "sum" and pa.types.is_integer(dtype)) else pa.float64() if func == "mean" else dtype
                    fields.append(pa.field(f"{name}_{func}", dtype))
                schema = pa.schema(fields)
            key_columns = [table[name].to_pylist() for name in node.by]
            value_columns = {name: table[name].to_pylist() for name in node.aggs}
            for row, key in enumerate(zip(*key_columns)):
                missing = lambda value: value is None or isinstance(value, float) and math.isnan(value)
                if any(missing(value) for value in key):
                    continue
                cells = states.setdefault(key, {name: [0, None] for name in node.aggs})
                for name, func in node.aggs.items():
                    value = value_columns[name][row]
                    if missing(value):
                        continue
                    cell = cells[name]
                    cell[0] += 1
                    if func in {"sum", "mean"}:
                        cell[1] = value if cell[1] is None else cell[1] + value
                    elif func in {"min", "max"}:
                        cell[1] = value if cell[1] is None else (min if func == "min" else max)(cell[1], value)
            # This is a conservative estimate of Python group state, independent
            # of the per-batch Arrow payload check. Disk mode avoids the map.
            if memory_budget_bytes is not None:
                import sys
                state_bytes = sys.getsizeof(states)
                for key, cells in states.items():
                    state_bytes += sys.getsizeof(key) + sum(sys.getsizeof(v) for v in key) + sys.getsizeof(cells)
                    state_bytes += sum(sys.getsizeof(cell) + sum(sys.getsizeof(v) for v in cell) for cell in cells.values())
                if state_bytes > memory_budget_bytes:
                    raise MemoryError("Streaming group state exceeds memory_budget_bytes; use spill=True")
        if schema is None:
            raise ValueError("Grouping input did not provide an output schema")
        output = []
        for key, cells in states.items():
            values = list(key)
            for name, func in node.aggs.items():
                count, total = cells[name]
                values.append(count if func == "count" else total / count if func == "mean" and count else
                              0 if func == "sum" and total is None else total)
            output.append(values)
            if len(output) == batch_size:
                yield to_frame(pa.Table.from_arrays([pa.array([row[i] for row in output], type=field.type)
                                                     for i, field in enumerate(schema)], schema=schema), "groupby output")
                output = []
        if output or not states:
            yield to_frame(pa.Table.from_arrays([pa.array([row[i] for row in output], type=field.type)
                                                 for i, field in enumerate(schema)], schema=schema), "groupby output")

    def stream(node):
        if isinstance(node, (GroupByAggNode, JoinNode, SortNode)):
            yield from blocking(node)
        elif isinstance(node, (FilterNode, ProjectNode, WithColumnsNode, LimitNode)):
            remaining = node.n if isinstance(node, LimitNode) else None
            if remaining is not None and (not isinstance(remaining, int) or remaining < 0):
                raise ValueError("limit must be a nonnegative integer")
            upstream = stream(node.input_node)
            try:
                for df in upstream:
                    if isinstance(node, FilterNode):
                        df = df.filter(node.predicate.evaluate(df))
                    elif isinstance(node, ProjectNode):
                        df = DataFrame({expr.name: expr.evaluate(df) for expr in node.exprs}, device="cpu")
                    elif isinstance(node, WithColumnsNode):
                        data = {name: df[name] for name in df.columns}
                        data.update({expr.name: expr.evaluate(df) for expr in node.exprs})
                        df = DataFrame(data, device="cpu")
                    else:
                        df = df.head(min(len(df), remaining))
                        remaining -= len(df)
                    checked(df.to_arrow(), type(node).__name__)
                    yield df
                    if remaining == 0:
                        break
            finally:
                upstream.close()
        else:
            for df in scan(node):
                checked(df.to_arrow(), type(node).__name__)
                yield df

    if engine not in ("python", "native"):
        raise ValueError("engine must be 'python' or 'native'")
    plan = QueryOptimizer.optimize(_copy_plan(frame._plan))
    if engine == "native":
        if spill:
            raise NotImplementedError("Use engine='python' for spill")
        from .native_batches import execute
        batches = execute(plan, int(batch_size), scan)
        if memory_budget_bytes is None:
            yield from batches
            return
        from ..memory import AllocationBudget
        budget = AllocationBudget(memory_budget_bytes)
        # Suspend enforcement while the caller processes each yielded frame.
        with closing(batches):
            while True:
                with budget:
                    result = next(batches, None)
                if result is None:
                    break
                yield result
                del result
        return
    iterator = stream(plan)
    try:
        for df in iterator:
            if len(df):
                yield df
    finally:
        iterator.close()

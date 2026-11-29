"""Deterministic reconciliation of schemas across local Parquet files."""

from pathlib import Path

from ..analytics.custom.reports import WorkflowReport
from ._arrow_scalar import frame_from_scalar_table, scalar_storage_type


def _widen(left, right, pa):
    """Find a common scalar type that represents both declared domains."""
    if left == right or pa.types.is_null(right):
        return left
    if pa.types.is_null(left):
        return right
    if pa.types.is_integer(left) and pa.types.is_integer(right):
        if pa.types.is_signed_integer(left) == pa.types.is_signed_integer(right):
            return max((left, right), key=lambda dtype: dtype.bit_width)
        signed, unsigned = (left, right) if pa.types.is_signed_integer(left) else (right, left)
        width = max(signed.bit_width, unsigned.bit_width + 1)
        for dtype in (pa.int8(), pa.int16(), pa.int32(), pa.int64()):
            if dtype.bit_width >= width:
                return dtype
    if pa.types.is_floating(left) and pa.types.is_floating(right):
        return max((left, right), key=lambda dtype: dtype.bit_width)
    if all(pa.types.is_string(dtype) or pa.types.is_large_string(dtype) for dtype in (left, right)):
        return pa.large_string()
    if pa.types.is_timestamp(left) and pa.types.is_timestamp(right) and left.tz == right.tz:
        units = ("s", "ms", "us", "ns")
        return max((left, right), key=lambda dtype: units.index(dtype.unit))
    raise TypeError(f"Cannot safely reconcile {left} with {right}")


def read_parquet_reconciled(paths, *, columns_policy="union", type_policy="safe"):
    """Combine an ordered sequence of Parquet files and report schema differences.

    Union mode appends newly observed column names and fills missing fields
    with typed nulls. Exact column mode requires the same set of names. Safe
    type mode widens within integer, float, text and timestamp families.
    All physical casts use Arrow's checked conversion.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if isinstance(paths, (str, bytes, Path)):
        raise TypeError("Pass an ordered sequence of Parquet file paths")
    files = [Path(path) for path in paths]
    if not files:
        raise ValueError("Pass at least one file")
    if columns_policy not in {"union", "exact"} or type_policy not in {"safe", "exact"}:
        raise ValueError("Unknown column or type reconciliation policy")

    layouts = []
    common = {}
    for path in files:
        with pq.ParquetFile(path) as reader:
            schema = reader.schema_arrow
        if len(set(schema.names)) != len(schema.names):
            raise ValueError(f"{path}: duplicate column names")
        if layouts and columns_policy == "exact" and common.keys() != set(schema.names):
            raise ValueError(f"{path}: columns differ from the first file")
        layouts.append(schema)
        for field in schema:
            name, kind = field.name, field.type
            if name not in common:
                common[name] = kind
            elif common[name] != kind:
                if type_policy == "exact":
                    raise TypeError(f"{path}: {name!r} differs in type from the first occurrence")
                try:
                    common[name] = _widen(common[name], kind, pa)
                except TypeError as exc:
                    raise TypeError(f"{path}: {name!r}: {exc}") from exc

    for name, dtype in common.items():
        try:
            common[name] = scalar_storage_type(dtype, pa)
        except TypeError as exc:
            raise TypeError(f"Column {name!r}: {exc}") from exc
    final = pa.schema([pa.field(name, dtype) for name, dtype in common.items()])
    sources, tables = [], []
    for path, schema in zip(files, layouts):
        with pq.ParquetFile(path) as reader:
            table = reader.read()
        if not table.schema.equals(schema):
            raise ValueError(f"{path}: schema changed during reconciliation")
        arrays, missing, casts = [], [], []
        for name, dtype in common.items():
            if name not in schema.names:
                arrays.append(pa.nulls(table.num_rows, type=dtype))
                missing.append(name)
            else:
                column = table[name]
                if column.type != dtype:
                    casts.append({"column": name, "from": str(column.type), "to": str(dtype)})
                    column = column.cast(dtype, safe=True)
                arrays.append(column)
        tables.append(pa.Table.from_arrays(arrays, schema=final))
        sources.append({"source": str(path), "rows": table.num_rows,
                        "filled_columns": missing, "casts": casts})
    combined = pa.concat_tables(tables)
    return WorkflowReport({"data": frame_from_scalar_table(combined), "rows": combined.num_rows,
                           "schema": {name: str(dtype) for name, dtype in common.items()},
                           "sources": sources}, name="reconciled_parquet")


def read_parquet_fields(path, fields):
    """Read selected scalar leaves of Parquet structs as flat dotted columns.

    Field names use dot-separated struct paths such as customer.address.city.
    Only the selected leaves are decoded. A null in any ancestor produces a
    null leaf in the returned frame.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    fields = [fields] if isinstance(fields, str) else list(fields)
    if not fields or any(not isinstance(name, str) or not all(name.split(".")) for name in fields):
        raise ValueError("Select at least one scalar field using a dot-separated path")
    if len(set(fields)) != len(fields):
        raise ValueError("Parquet fields must be distinct")
    with pq.ParquetFile(path) as reader:
        for name in fields:
            root, *parts = name.split(".")
            dtype = reader.schema_arrow.field(root).type
            for part in parts:
                if not pa.types.is_struct(dtype):
                    raise TypeError(f"{name!r} crosses a non-struct column")
                dtype = dtype.field(part).type
            scalar_storage_type(dtype, pa)
        selected = reader.read(columns=fields)
    output = []
    for name in fields:
        root, *parts = name.split(".")
        column = selected[root]
        for part in parts:
            column = pc.struct_field(column, part)
        output.append(column)
    return frame_from_scalar_table(pa.Table.from_arrays(output, names=fields))

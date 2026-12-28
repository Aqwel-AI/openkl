"""Compile row-local lazy operations once per native CPU batch iterator."""

from contextlib import closing

from .. import _openkl
from ..core.dataframe import DataFrame
from .lazy import (CSVScan, DataFrameScan, FilterNode, LimitNode, ParquetScan,
                   ProjectNode, WithColumnsNode)
from .scan import MultiFileParquetScanNode


def _kind(expr, schema):
    """Reject unsupported trees before calling the generic C++ expression API."""
    attrs = expr.attrs
    if expr.node_type == "col":
        return schema[attrs["name"]]
    if expr.node_type == "lit":
        value = attrs["value"]
        if isinstance(value, str):
            return "text"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return "number"
    if expr.node_type in ("binary_op", "comparison"):
        left = _kind(attrs["left"], schema)
        right = _kind(attrs["right"], schema)
        op = attrs["op"]
        if op in ("==", "!=", ">", ">=", "<", "<=") and left == right:
            return "mask"
        if left == right == "number" and op in ("+", "-", "*", "/", "%"):
            return "number"
        if left == right == "mask" and op in ("&", "|", "^"):
            return "mask"
    raise NotImplementedError(f"Unsupported native batch expression: {expr.node_type}")


def _schema(frame):
    types = _openkl.DataType
    schema = {}
    if frame._list_cols or frame._struct_cols:
        raise NotImplementedError("Native batches require flat columns")
    for name, dtype in frame.dtypes.items():
        if frame._tbl.get_column(name).device() not in (_openkl.DeviceType.CPU, _openkl.DeviceType.Auto):
            raise ValueError("Native batch inputs must reside on CPU")
        if dtype in (types.Int32, types.Int64, types.Float32, types.Float64, types.UInt8):
            schema[name] = "number"
        elif dtype == types.String:
            schema[name] = "text"
        elif dtype == types.Bool:
            schema[name] = "mask"
        else:
            raise NotImplementedError(f"Unsupported native batch dtype: {dtype}")
    return schema


def _compile(stages, size, frame):
    pipeline = _openkl._BatchPipeline(size)
    schema = _schema(frame)
    for node in reversed(stages):
        if isinstance(node, LimitNode):
            pipeline.limit(node.n)
        elif isinstance(node, FilterNode):
            if _kind(node.predicate, schema) != "mask":
                raise ValueError("Native filter requires a boolean predicate")
            pipeline.filter(node.predicate.to_cpp_expr())
        else:
            extend = isinstance(node, WithColumnsNode)
            outputs = {e.name: _kind(e, schema) for e in node.exprs}
            if not outputs or len(outputs) != len(node.exprs):
                raise ValueError("Native projections require nonempty, unique output names")
            pipeline.project([e.to_cpp_expr().alias(e.name) for e in node.exprs], extend)
            schema = {**schema, **outputs} if extend else outputs
    return pipeline


def execute(node, size, scan):
    stages = []
    while isinstance(node, (ProjectNode, WithColumnsNode, FilterNode, LimitNode)):
        if isinstance(node, LimitNode) and (type(node.n) is not int or node.n < 0):
            raise ValueError("limit must be a nonnegative integer")
        stages.append(node)
        node = node.input_node
    if not isinstance(node, (DataFrameScan, CSVScan, ParquetScan, MultiFileParquetScanNode)):
        raise NotImplementedError(f"Unsupported native batch source: {type(node).__name__}")
    if isinstance(node, MultiFileParquetScanNode) and any(callable(p) for p in node.filters):
        raise NotImplementedError("Native batches do not support Python scan predicates")
    if any(isinstance(stage, LimitNode) and stage.n == 0 for stage in stages):
        return
    if isinstance(node, DataFrameScan):
        source = node.execute(device="cpu")
        pipeline = _compile(stages, size, source)
        while not pipeline.done:
            result = pipeline.next(source._tbl)
            if result is None:
                break
            yield DataFrame(result, device="cpu")
            del result
        return

    # File decoding stays in PyArrow. Each decoded batch crosses the binding once.
    pipeline = None
    with closing(scan(node)) as batches:
        for batch in batches:
            if pipeline is None:
                pipeline = _compile(stages, size, batch)
                schema = batch.dtypes
            elif batch.dtypes != schema:
                raise TypeError("Native input schema changed between batches")
            result = pipeline.run(batch._tbl)
            if result.num_rows:
                yield DataFrame(result, device="cpu")
            del result
            if pipeline.done:
                break

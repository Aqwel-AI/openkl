"""Small, explicit Arrow RecordBatch exchange helpers."""

from ..analytics.custom._utils import positive_int


def to_arrow_batches(frame, *, batch_size=65536):
    """Yield Arrow RecordBatches from an OpenKL frame with a row bound."""
    from ..core.dataframe import DataFrame
    if not isinstance(frame, DataFrame):
        raise TypeError("frame must be an OpenKL DataFrame")
    positive_int(batch_size, "batch_size")
    table = frame.to_arrow()
    yield from table.to_batches(max_chunksize=batch_size)


def from_arrow_batches(batches, *, device="cpu"):
    """Yield OpenKL frames from a RecordBatch iterable or Arrow batch reader."""
    for batch in batches:
        if not hasattr(batch, "schema") or not hasattr(batch, "num_rows"):
            raise TypeError("batches must yield Arrow RecordBatch objects")
        yield type_from_arrow(batch, device=device)


def type_from_arrow(batch, *, device="cpu"):
    import pyarrow as pa
    from ..core.dataframe import DataFrame
    if isinstance(batch, pa.RecordBatch):
        # Normalize potentially sliced Arrow buffers. Some C Data import paths
        # do not account for nonzero array offsets yet.
        arrays = [pa.array(column.to_pylist(), type=field.type)
                  for field, column in zip(batch.schema, batch.columns)]
        batch = pa.RecordBatch.from_arrays(arrays, schema=batch.schema)
        table = pa.Table.from_batches([batch])
    else:
        table = batch
    return DataFrame.from_arrow(table, device=device)

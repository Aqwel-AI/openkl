"""Read JSON Lines batches and publish partitioned Parquet datasets."""

import os
from ..analytics.custom.reports import WorkflowReport
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..analytics.custom._utils import positive_int
from ..analytics.custom.reports import WorkflowReport


def scan_jsonl_batches(path, *, schema, block_size=1024 * 1024):
    """Yield Arrow batches from JSON Lines, enforcing the supplied Arrow schema.

    Read nested structs and lists with their original Arrow types. Each line
    must be one JSON object. Extra fields and malformed rows raise an error.
    """
    import pyarrow as pa
    import pyarrow.json as arrow_json

    if not isinstance(schema, pa.Schema):
        raise TypeError("schema must be a PyArrow Schema")
    if not hasattr(arrow_json, "open_json"):
        raise ImportError("JSON Lines scanning requires pyarrow.json.open_json")
    positive_int(block_size, "block_size")
    if len(set(schema.names)) != len(schema.names):
        raise ValueError("Schema column names must be unique")
    with arrow_json.open_json(Path(path), read_options=arrow_json.ReadOptions(block_size=block_size),
                              parse_options=arrow_json.ParseOptions(explicit_schema=schema,
                                                                   unexpected_field_behavior="error")) as reader:
        for batch in reader:
            batches = pa.Table.from_batches([batch]).cast(schema).to_batches()
            for typed in batches:
                typed.validate(full=True)
                yield typed


def write_partitioned_parquet(data, output_dir, *, by, rows_per_file=250_000,
                              compression="snappy"):
    """Publish a Hive-partitioned Parquet dataset in a new directory.

    Accepts an OpenKL frame, an Arrow table, or an Arrow RecordBatchReader.
    rows_per_file controls the upper bound on rows in any output file.
    The result lists the published dataset path and file count.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds

    from ..core.dataframe import DataFrame

    rows_per_file = positive_int(rows_per_file, "rows_per_file")
    if isinstance(data, DataFrame):
        data = data.to_arrow()
    if not isinstance(data, (pa.Table, pa.RecordBatchReader)):
        raise TypeError("Pass an OpenKL DataFrame, Arrow Table, or Arrow RecordBatchReader")
    by = [by] if isinstance(by, str) else list(by)
    if not by or len(by) != len(set(by)) or set(by) - set(data.schema.names):
        raise ValueError("Select distinct partition columns from the input")
    if len(by) == len(data.schema):
        raise ValueError("At least one output column must not be a partition key")
    partitioning = ds.partitioning(pa.schema([data.schema.field(name) for name in by]), flavor="hive")
    format = ds.ParquetFileFormat()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / f"dataset-{uuid4().hex}"
    with TemporaryDirectory(prefix=".openkl-", dir=output_dir) as staging:
        ds.write_dataset(data, staging, format=format, partitioning=partitioning,
                         file_options=format.make_write_options(compression=compression),
                         max_rows_per_file=rows_per_file,
                         max_rows_per_group=min(rows_per_file, 65536),
                         existing_data_behavior="error")
        files = sum(1 for _ in Path(staging).rglob("*.parquet"))
        if not files:
            # Preserve the input schema for an empty scan.
            import pyarrow.parquet as pq
            pq.write_table(data.schema.empty_table(), Path(staging) / "empty.parquet",
                           compression=compression)
            files = 1
        os.rename(staging, final)
    return WorkflowReport({"path": str(final), "files": files, "partition_columns": by},
                          name="partitioned_parquet")


def write_lazy_parquet(lazy_frame, path, *, batch_size=65536, compression="snappy",
                       spill=False, memory_budget_bytes=None, temp_dir=None):
    """Write a supported LazyFrame plan batch by batch and atomically publish it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pathlib import Path
    from tempfile import NamedTemporaryFile
    from ..analytics.lazy import LazyFrame
    if not isinstance(lazy_frame, LazyFrame):
        raise TypeError("lazy_frame must be an OpenKL LazyFrame")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = None
    rows = 0
    writer = None
    batches = lazy_frame.collect_batches(batch_size=batch_size, spill=spill,
                                        memory_budget_bytes=memory_budget_bytes, temp_dir=temp_dir)
    try:
        with NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        schema = None
        for frame in batches:
            table = frame.to_arrow()
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(temporary, schema, compression=compression)
            elif table.schema != schema:
                raise TypeError("Streaming batches produced inconsistent Arrow schemas")
            writer.write_table(table)
            rows += table.num_rows
        if writer is None:
            raise ValueError("Cannot publish an empty lazy result without a known output schema")
        writer.close()
        writer = None
        os.replace(temporary, path)
    except Exception:
        if writer is not None:
            writer.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    finally:
        batches.close()
    return WorkflowReport({"path": str(path), "rows": rows}, name="lazy_parquet_sink")

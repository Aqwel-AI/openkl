"""Validate Parquet batches and publish accepted and rejected files together."""

from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from ..analytics.custom._utils import positive_int
from ..analytics.custom.reports import WorkflowReport
from .io import from_arrow


def _schema_failures(reader, contract, allow_extra):
    import pyarrow as pa

    # Compare physical dtypes on a null-free, zero-row table so a run of nulls
    # in one batch does not change how the reader represents nullable integers.
    empty = from_arrow(pa.Table.from_batches([], schema=reader.schema_arrow), device="cpu")
    return empty.custom.validate_contract(contract, allow_extra=allow_extra)["failures"]


def _partitions(reader, contract, schema_failures, batch_size):
    import pyarrow as pa

    for batch in reader.iter_batches(batch_size=batch_size):
        if schema_failures:
            rejected = np.ones(batch.num_rows, dtype=bool)
            counts = Counter()
        else:
            counts = Counter()
            rejected = np.zeros(batch.num_rows, dtype=bool)
            for name, rules in contract.items():
                index = batch.schema.get_field_index(name)
                if index < 0:
                    continue  # only optional columns can be absent here
                column = batch.column(index)
                if column.null_count / batch.num_rows > rules.get("max_missing_rate", 1):
                    rejected[:] = True
                    counts["max_missing_rate"] += 1
                if not {"min", "max", "allowed"}.intersection(rules):
                    continue
                for row, value in enumerate(column.to_pylist()):
                    if value is None:
                        continue
                    if "min" in rules and not value >= rules["min"]:
                        rejected[row] = True
                        counts["min"] += 1
                    if "max" in rules and not value <= rules["max"]:
                        rejected[row] = True
                        counts["max"] += 1
                    if "allowed" in rules and value not in rules["allowed"]:
                        rejected[row] = True
                        counts["allowed"] += 1
        yield batch.filter(pa.array(~rejected)), batch.filter(pa.array(rejected)), counts


def write_validated_parquet(path, output_dir, contract, *, batch_size=65536, allow_extra=True):
    """Validate a local Parquet file in batches and write two typed Parquet files.

    New runs publish in unique directories under output_dir. Readers can see
    each run once both files have closed. Missing-rate limits apply to each
    batch, while missing required columns and incompatible types reject every
    row. The result contains file paths and counts of violations by rule.
    """
    import pyarrow.parquet as pq

    positive_int(batch_size, "batch_size")
    path, output_dir = Path(path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / f"validated-{uuid4().hex}"
    counts = Counter()
    accepted = rejected = 0

    with TemporaryDirectory(dir=output_dir, prefix=".openkl-") as staging:
        temp = Path(staging)
        with pq.ParquetFile(path) as reader, (
            pq.ParquetWriter(temp / "accepted.parquet", reader.schema_arrow)
        ) as good_writer, (
            pq.ParquetWriter(temp / "rejected.parquet", reader.schema_arrow)
        ) as bad_writer:
            schema_failures = _schema_failures(reader, contract, allow_extra)
            counts.update(item["rule"] for item in schema_failures)
            for good, bad, failures in _partitions(reader, contract, schema_failures, batch_size):
                if good.num_rows:
                    good_writer.write_batch(good)
                    accepted += good.num_rows
                if bad.num_rows:
                    bad_writer.write_batch(bad)
                    rejected += bad.num_rows
                counts.update(failures)
        os.rename(temp, final)
    return WorkflowReport({"accepted_path": str(final / "accepted.parquet"),
                           "rejected_path": str(final / "rejected.parquet"),
                           "accepted_rows": accepted, "rejected_rows": rejected,
                           "schema_failures": schema_failures,
                           "violations_by_rule": dict(counts)}, name="validated_parquet")

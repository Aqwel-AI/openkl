"""Bounded-memory distinct, frequency and percentile estimates for local files."""

from collections import Counter
from math import isfinite
from pathlib import Path
from random import Random

import numpy as np

from ..analytics.custom._utils import positive_int, real
from ..analytics.custom.reports import WorkflowReport


def _parquet_batches(path, columns, batch_size):
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as reader:
        if reader.metadata.num_rows == 0:
            fields = reader.schema_arrow
            if columns is not None:
                fields = pa.schema([fields.field(name) for name in columns])
            yield pa.RecordBatch.from_arrays([pa.array([], type=field.type) for field in fields],
                                            schema=fields)
        yield from reader.iter_batches(batch_size=batch_size, columns=columns)


def _csv_batches(path, columns):
    import pyarrow as pa
    import pyarrow.csv as csv

    reader = csv.open_csv(path, convert_options=csv.ConvertOptions(include_columns=columns))
    with reader:
        batch = next(iter(reader), None)
        if batch is None:
            yield pa.RecordBatch.from_arrays([pa.array([], type=field.type) for field in reader.schema],
                                            schema=reader.schema)
        else:
            yield batch
            yield from reader


class _ColumnProfile:
    def __init__(self, sample_size, seed, precision):
        from ..optimizer.sketches import HyperLogLog64

        self.sketch = HyperLogLog64(precision)
        self.sample_budget = sample_size
        self.random = Random(seed)
        self.sample = []
        self.count = self.nulls = self.nonfinite = 0

    def add(self, values):
        for value in values:
            if value is None:
                self.nulls += 1
                continue
            if isinstance(value, float) and not isfinite(value):
                self.nonfinite += 1
                continue
            if isinstance(value, float) and value == 0:
                value = 0.0
            self.count += 1
            self.sketch.add_string(str(value))
            if len(self.sample) < self.sample_budget:
                self.sample.append(value)
            else:
                chosen = self.random.randrange(self.count)
                if chosen < self.sample_budget:
                    self.sample[chosen] = value

    def summarize(self, top_k, quantiles):
        # Preserve exact values for small inputs. For larger inputs use the sketch
        # for cardinality and the uniform sample for frequencies and quantiles.
        sample = self.sample
        counts = Counter(sample)
        exhaustive = len(sample) == self.count
        result = {"non_null_rows": self.count + self.nonfinite, "null_rows": self.nulls,
                  "nonfinite_rows": self.nonfinite, "sample_rows": len(sample),
                  "distinct_estimate": len(counts) if exhaustive else self.sketch.estimate_cardinality(),
                  "distinct_relative_standard_error": 0.0 if exhaustive else self.sketch.standard_error,
                  "common_values": [{"value": value, "sample_count": count,
                                     "estimated_count": round(count * self.count / len(sample))}
                                    for value, count in counts.most_common(top_k)]}
        if sample and type(sample[0]) in (int, float):
            values = np.quantile(sample, quantiles).tolist()
            result["quantiles"] = dict(zip(map(str, quantiles), values))
        return result


def profile_file(path, *, columns=None, sample_size=4096, top_k=10,
                 quantiles=(0.05, 0.5, 0.95), precision=12, seed=0, batch_size=65536):
    """Profile scalar CSV/Parquet columns in batches using PyArrow.

    Null and nonfinite counts are exact. Frequencies and quantiles use a
    uniform sample per column. Distinct counts use a HyperLogLog sketch
    once the number of observations exceeds the sample budget.
    """
    import pyarrow as pa

    path = Path(path)
    if isinstance(columns, str):
        columns = [columns]
    if columns is not None:
        columns = list(columns)
        if not columns or len(columns) != len(set(columns)):
            raise ValueError("Select one or more distinct column names")
    positive_int(sample_size, "sample_size")
    positive_int(top_k, "top_k", zero=True)
    positive_int(batch_size, "batch_size")
    positive_int(precision, "precision")
    if not 4 <= precision <= 18:
        raise ValueError("precision must be between 4 and 18")
    quantiles = [real(q, "quantile", low=0, high=1) for q in quantiles]
    if path.suffix.lower() == ".parquet":
        batches = _parquet_batches(path, columns, batch_size)
    elif path.suffix.lower() == ".csv":
        batches = _csv_batches(path, columns or [])
    else:
        raise ValueError("Use a CSV or Parquet file")

    stats, rows = {}, 0
    for batch in batches:
        if not stats:
            names = batch.schema.names
            if len(set(names)) != len(names):
                raise ValueError("File has duplicate column names")
            if columns is not None and set(columns) - set(names):
                raise KeyError(f"Unknown columns: {set(columns) - set(names)}")
            for field in batch.schema:
                dtype = field.type
                if not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype)
                        or pa.types.is_boolean(dtype) or pa.types.is_string(dtype)
                        or pa.types.is_large_string(dtype) or pa.types.is_null(dtype)):
                    raise TypeError(f"Unsupported profile type for {field.name}: {dtype}")
                stats[field.name] = _ColumnProfile(sample_size, seed, precision)
        rows += batch.num_rows
        for name, values in zip(batch.schema.names, batch.columns):
            stats[name].add(values.to_pylist())
    return WorkflowReport({"rows": rows, "columns": {
        name: stat.summarize(top_k, quantiles) for name, stat in stats.items()
    }}, name="file_profile")

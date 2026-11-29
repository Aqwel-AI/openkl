import os
import tempfile
import pytest
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import openkl as okl
from openkl import DataFrame, col
from openkl.scan import ParquetScanner, scan_parquet, parse_hive_partitions_py

@pytest.fixture
def partitioned_dataset(tmp_path):
    """
    Creates a simulated Hive partitioned Parquet dataset:
    data/
      year=2023/
        region=US/
          data.parquet (10 rows)
      year=2024/
        region=EU/
          data.parquet (15 rows)
        region=APAC/
          data.parquet (20 rows)
    Total = 45 rows across 3 partitions.
    """
    base_dir = str(tmp_path / "lakehouse")

    partitions = [
        ("2023", "US", 10, 100.0),
        ("2024", "EU", 15, 200.0),
        ("2024", "APAC", 20, 300.0),
    ]

    for year, region, count, base_price in partitions:
        part_dir = os.path.join(base_dir, f"year={year}", f"region={region}")
        os.makedirs(part_dir, exist_ok=True)
        file_path = os.path.join(part_dir, "data.parquet")

        table = pa.Table.from_arrays(
            [
                pa.array([f"id_{i}" for i in range(count)]),
                pa.array([base_price + float(i) for i in range(count)]),
                pa.array([10 * (i + 1) for i in range(count)]),
            ],
            names=["item_id", "price", "volume"]
        )
        pq.write_table(table, file_path)

    return base_dir

def test_parse_hive_partitions():
    """Verify parsing Hive partition directories."""
    path = "/data/warehouse/year=2024/month=12/country=US/part-00001.parquet"
    parts = parse_hive_partitions_py(path)
    assert parts == {"year": 2024, "month": 12, "country": "US"}

    # C++ binding test
    cpp_parts = okl._openkl.parse_hive_partitions(path)
    assert len(cpp_parts) == 3
    assert cpp_parts[0].key == "year" and cpp_parts[0].value == "2024"
    assert cpp_parts[1].key == "month" and cpp_parts[1].value == "12"
    assert cpp_parts[2].key == "country" and cpp_parts[2].value == "US"

def test_multi_file_parquet_scan_with_hive_partitions(partitioned_dataset):
    """Verify multi-file Parquet reading and automatic partition inference."""
    glob_pattern = os.path.join(partitioned_dataset, "**", "*.parquet")
    df = okl.read_parquet(glob_pattern)

    assert len(df) == 45
    assert set(df.columns) == {"item_id", "price", "volume", "year", "region"}

    # Verify partition values match
    years = list(df["year"])
    regions = list(df["region"])
    assert years.count(2023) == 10
    assert years.count(2024) == 35
    assert regions.count("US") == 10
    assert regions.count("EU") == 15
    assert regions.count("APAC") == 20

def test_lazy_scan_parquet_with_partition_pruning(partitioned_dataset):
    """Verify LazyFrame partition pruning when filtering on Hive partition columns."""
    glob_pattern = os.path.join(partitioned_dataset, "**", "*.parquet")
    lf = scan_parquet(glob_pattern)

    # Prune year=2023 out
    df_2024 = lf.filter(col("year") == 2024).collect()
    assert len(df_2024) == 35
    assert set(df_2024["year"]) == {2024}
    assert "US" not in list(df_2024["region"])

def test_lazy_scan_parquet_with_projection_pushdown(partitioned_dataset):
    """Verify projection pushdown only loads selected columns."""
    glob_pattern = os.path.join(partitioned_dataset, "**", "*.parquet")
    lf = scan_parquet(glob_pattern)

    df_proj = lf.select("price", "region").collect()
    assert list(df_proj.columns) == ["price", "region"]
    assert len(df_proj) == 45

def test_cpp_bindings_pruning():
    """Verify C++ Hive pruning and row group pruning bindings."""
    f1 = okl._openkl.PartitionedFile()
    f1.path = "data/year=2023/f1.parquet"
    p1 = okl._openkl.parse_hive_partitions(f1.path)
    f1.partitions = p1

    f2 = okl._openkl.PartitionedFile()
    f2.path = "data/year=2024/f2.parquet"
    p2 = okl._openkl.parse_hive_partitions(f2.path)
    f2.partitions = p2

    pruned = okl._openkl.prune_hive_files([f1, f2], "year", "==", "2024")
    assert len(pruned) == 1
    assert pruned[0].path == f2.path

    # Row group pruning
    rg1 = okl._openkl.RowGroupStats()
    rg1.index = 0
    rg1.min_double = {"val": 10.0}
    rg1.max_double = {"val": 50.0}

    rg2 = okl._openkl.RowGroupStats()
    rg2.index = 1
    rg2.min_double = {"val": 100.0}
    rg2.max_double = {"val": 200.0}

    active_rgs = okl._openkl.prune_row_groups([rg1, rg2], "val", ">", 80.0)
    assert len(active_rgs) == 1
    assert active_rgs[0].index == 1

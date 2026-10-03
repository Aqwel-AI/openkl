"""
Tests for Phase 42: Hardware-Accelerated Dynamic Codec & Compressed Execution (openkl.codec).
"""

import math
import pytest
import openkl as okl
from openkl.codec import (
    CompressionType,
    compression_type_to_string,
    string_to_compression_type,
    CompressedColumn,
    CompressedTable,
    DynamicCodecEngine,
    compress,
)


def test_bitpacking_compression():
    raw_vals = [i % 32 for i in range(2000)]
    s = okl.Series(raw_vals)

    comp = s.codec.compress("bitpacking")
    assert comp.type == CompressionType.BitPacking
    assert comp.bit_width == 5
    assert comp.compression_ratio > 5.0

    decomp = comp.decompress()
    assert isinstance(decomp, okl.Series)
    assert len(decomp) == 2000
    decomp_list = [int(decomp[i]) for i in range(len(decomp))]
    assert decomp_list == raw_vals


def test_frame_of_reference_and_compute_over_compressed():
    base = 100000000
    raw_vals = [base + (i % 16) for i in range(5000)]
    s = okl.Series(raw_vals)

    comp = s.codec.compress("for")
    assert comp.type == CompressionType.FOR
    assert comp.base_value == base
    assert comp.bit_width == 4
    assert comp.compression_ratio > 6.0

    # Direct compute-over-compressed-data (without RAM decompression)
    expected_sum = sum(raw_vals)
    expected_min = min(raw_vals)
    expected_max = max(raw_vals)
    expected_mean = expected_sum / len(raw_vals)

    assert math.isclose(comp.sum(), expected_sum, abs_tol=1e-3)
    assert int(comp.min()) == expected_min
    assert int(comp.max()) == expected_max
    assert math.isclose(comp.mean(), expected_mean, abs_tol=1e-3)

    # Direct filter on compressed payload
    thresh = base + 10
    expected_matches = [i for i, v in enumerate(raw_vals) if v > thresh]
    matches = comp.filter(">", thresh)
    assert list(matches) == expected_matches


def test_delta_of_delta_compression():
    # Constant 10-interval timestamps
    raw_ts = [1700000000 + i * 10 for i in range(1000)]
    s = okl.Series(raw_ts)

    # Test auto-recommendation
    rec = s.codec.recommend()
    assert rec == "DeltaOfDelta"

    comp = s.codec.compress("delta")
    assert comp.type == CompressionType.DeltaOfDelta

    decomp = comp.decompress()
    assert isinstance(decomp, okl.Series)
    assert len(decomp) == 1000
    decomp_list = [int(decomp[i]) for i in range(len(decomp))]
    assert decomp_list == raw_ts


def test_dictionary_encoding_string():
    cats = ["finance", "healthcare", "technology", "retail"]
    raw_cats = [cats[i % len(cats)] for i in range(1200)]
    s = okl.Series(raw_cats)

    comp = s.codec.compress("dict")
    assert comp.type == CompressionType.Dictionary
    assert len(comp.dictionary_str) == 4

    decomp = comp.decompress()
    assert isinstance(decomp, okl.Series)
    assert len(decomp) == 1200
    decomp_list = [str(decomp[i]) for i in range(len(decomp))]
    assert decomp_list == raw_cats


def test_dataframe_table_compression():
    n = 1000
    data = {
        "id": [i for i in range(n)],
        "sensor_val": [50000 + (i % 16) for i in range(n)],
        "status": ["OK", "WARN", "CRIT", "INFO"] * (n // 4),
    }
    df = okl.DataFrame(data)

    comp_tbl = df.codec.compress("auto")
    assert comp_tbl.num_columns == 3
    assert comp_tbl.num_rows == n
    assert comp_tbl.compression_ratio > 3.0
    assert set(comp_tbl.column_names) == {"id", "sensor_val", "status"}

    decomp_df = comp_tbl.decompress()
    assert isinstance(decomp_df, okl.DataFrame)
    assert len(decomp_df) == n
    assert len(decomp_df.columns) == 3
    assert set(decomp_df.columns) == {"id", "sensor_val", "status"}


def test_top_level_exports():
    assert hasattr(okl, "CompressionType")
    assert hasattr(okl, "compression_type_to_string")
    assert hasattr(okl, "string_to_compression_type")
    assert hasattr(okl, "CompressedColumn")
    assert hasattr(okl, "CompressedTable")
    assert hasattr(okl, "DynamicCodecEngine")
    assert hasattr(okl, "compress_codec")

    assert okl.compression_type_to_string(okl.CompressionType.FOR) == "FOR"
    assert okl.string_to_compression_type("for") == okl.CompressionType.FOR

"""
Phase 63: Parser Fuzzing & Malformed Input Safety Tests.
Tests CSV, Parquet, JSON, and SQL parsers against random bytes, malformed rows,
corrupted headers, and SQL injection / fuzz strings to ensure zero segmentation faults.
"""
import os
import sys
import tempfile
import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))
import openkl as okl

SETTINGS = settings(max_examples=40, deadline=None)

@SETTINGS
@given(st.binary(min_size=1, max_size=1024))
def test_fuzz_csv_parser_random_bytes(tmp_path_factory, raw_bytes):
    """Writing raw bytes or corrupted strings to a CSV must never crash or segfault OpenKL."""
    p = str(tmp_path_factory.mktemp("fuzz_csv") / "fuzz.csv")
    with open(p, "wb") as f:
        f.write(raw_bytes)
        
    try:
        df = okl.read_csv(p)
        assert df is not None
    except (ValueError, RuntimeError, UnicodeDecodeError):
        # Graceful exception is expected for corrupt data
        pass

@SETTINGS
@given(st.lists(st.text(min_size=0, max_size=100), min_size=1, max_size=20))
def test_fuzz_csv_malformed_lines(tmp_path_factory, lines):
    p = str(tmp_path_factory.mktemp("fuzz_lines") / "lines.csv")
    with open(p, "w", encoding="utf-8", errors="ignore") as f:
        f.write("\n".join(lines))
        
    try:
        df = okl.read_csv(p)
        assert df is not None
    except (ValueError, RuntimeError):
        pass

@SETTINGS
@given(st.text(min_size=1, max_size=200))
def test_fuzz_sql_parser_malformed_syntax(sql_text):
    """Malformed SQL syntax or SQL injection queries must raise clean exceptions without memory corruption."""
    try:
        res = okl.sql(sql_text)
        assert res is not None
    except (ValueError, RuntimeError, KeyError):
        pass

@SETTINGS
@given(st.binary(min_size=1, max_size=512))
def test_fuzz_parquet_parser_corrupted_headers(tmp_path_factory, corrupt_bytes):
    p = str(tmp_path_factory.mktemp("fuzz_pq") / "corrupt.parquet")
    with open(p, "wb") as f:
        f.write(corrupt_bytes)
        
    try:
        df = okl.read_parquet(p)
        assert df is not None
    except (ValueError, RuntimeError):
        pass

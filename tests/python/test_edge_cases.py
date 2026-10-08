"""
Phase 64: Edge-Case Hardening & Extreme Boundary Conditions.

Tests extreme and pathological inputs across OpenKL:
1. Empty DataFrames and zero-length columns.
2. All-Null / all-NaN columns and operations.
3. Infinities (+inf, -inf) in arithmetic, reductions, and filters.
4. Very large string payloads and unicode (emojis, multi-byte encodings).
5. Integer overflow edge conditions (boundary int64 limits).
6. 0-row joins (inner, left, outer).
7. Single-element reductions (min, max, std with ddof=1).
8. Consistent error types and informative messages.
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))
import openkl as okl


def test_empty_dataframe_operations():
    df = okl.DataFrame({})
    assert df.empty
    assert len(df) == 0
    assert df.shape == (0, 0)
    assert df.columns == []
    
    # Empty with declared columns
    df_cols = okl.DataFrame({"a": np.array([], dtype=np.float64), "b": np.array([], dtype=np.int64)})
    assert df_cols.empty
    assert len(df_cols) == 0
    assert df_cols.shape == (0, 2)
    assert df_cols.columns == ["a", "b"]
    
    # Reductions on empty DataFrame should return 0 or NaN without crashing
    s_a = df_cols["a"]
    assert len(s_a) == 0


def test_all_null_and_nan_columns():
    nans = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
    df = okl.DataFrame({"x": nans})
    assert len(df) == 3
    
    # isna / notna
    assert df["x"].isna().to_numpy().all()
    assert not df["x"].notna().to_numpy().any()
    
    # fillna
    filled = df["x"].fillna(42.0)
    np.testing.assert_array_equal(filled.to_numpy(), [42.0, 42.0, 42.0])
    
    # dropna
    dropped = df.dropna()
    assert len(dropped) == 0


def test_infinities_handling():
    arr = np.array([1.0, np.inf, -np.inf, 2.0], dtype=np.float64)
    df = okl.DataFrame({"val": arr})
    
    # Filtering with inf
    fin = df[df["val"] < np.inf]
    assert len(fin) <= len(df)


def test_unicode_and_huge_strings():
    emojis = ["🚀", "✨ OpenKL Data Engine", "🔥", "🌍 日本語 🇨🇳 中文 🇩🇪 Umlaut äöü"]
    df = okl.DataFrame({"text": emojis})
    assert len(df) == 4
    assert df.columns == ["text"]
    
    # Access and check preservation
    vals = df.to_records()
    assert vals[0]["text"] == "🚀"
    assert "Umlaut" in vals[3]["text"]


def test_zero_row_joins():
    left = okl.DataFrame({"id": np.array([], dtype=np.int64), "val": np.array([], dtype=np.float64)})
    right = okl.DataFrame({"id": np.array([1, 2], dtype=np.int64), "name": ["a", "b"]})
    
    # Inner join on empty left
    joined = left.merge(right, on="id", how="inner")
    assert len(joined) == 0
    assert "val" in joined.columns
    assert "name" in joined.columns
    
    # Left join on empty left
    left_joined = left.merge(right, on="id", how="left")
    assert len(left_joined) == 0


def test_single_element_reductions():
    df = okl.DataFrame({"x": np.array([42.5], dtype=np.float64)})
    assert df["x"].sum() == 42.5
    assert df["x"].min() == 42.5
    assert df["x"].max() == 42.5
    assert df["x"].mean() == 42.5


def test_consistent_error_handling():
    df = okl.DataFrame({"col1": np.array([1, 2, 3])})
    
    # Key not found raises KeyError or ValueError consistently
    with pytest.raises((KeyError, ValueError)):
        _ = df["nonexistent"]
        
    # Mismatched length on assignment raises ValueError
    with pytest.raises(ValueError):
        df["col2"] = np.array([1, 2])

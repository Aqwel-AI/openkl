import pytest
import numpy as np
import openkl as okl
from openkl.reshape import melt, unpivot, pivot, pivot_table, crosstab, explode


def test_dataframe_melt_and_unpivot():
    df = okl.DataFrame({
        "id": [1, 2],
        "name": ["Alice", "Bob"],
        "math": [90.0, 80.0],
        "english": [85.0, 95.0],
    })

    # Test DataFrame.melt
    melted = df.melt(
        id_vars=["id", "name"],
        value_vars=["math", "english"],
        var_name="subject",
        value_name="score",
    )

    assert isinstance(melted, okl.DataFrame)
    assert len(melted) == 4
    assert set(melted.columns) == {"id", "name", "subject", "score"}

    # Test Polars-parity alias df.unpivot()
    unpivoted = df.unpivot(
        index=["id", "name"],
        on=["math", "english"],
        variable_name="subject",
        value_name="score",
    )
    assert len(unpivoted) == 4
    assert set(unpivoted.columns) == {"id", "name", "subject", "score"}

    # Test top-level okl.melt
    m_top = okl.melt(df, id_vars=["id"], value_vars=["math", "english"])
    assert len(m_top) == 4
    assert "variable" in m_top.columns
    assert "value" in m_top.columns


def test_dataframe_pivot_table():
    df = okl.DataFrame({
        "date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02"],
        "city": ["NY", "SF", "NY", "SF"],
        "temp": [30.0, 55.0, 32.0, 58.0],
    })

    pivoted = df.pivot_table(index="date", columns="city", values="temp", aggfunc="mean")
    assert isinstance(pivoted, okl.DataFrame)
    assert len(pivoted) == 2
    assert "date" in pivoted.columns
    assert "NY" in pivoted.columns
    assert "SF" in pivoted.columns

    # Check values
    p_dict = pivoted.to_dict()
    assert list(p_dict["NY"]) == [30.0, 32.0]
    assert list(p_dict["SF"]) == [55.0, 58.0]

    # Test df.pivot alias
    piv2 = df.pivot(index="date", columns="city", values="temp")
    assert len(piv2) == 2


def test_dataframe_pivot_table_aggregations():
    df = okl.DataFrame({
        "dept": ["sales", "sales", "eng", "eng"],
        "quarter": ["Q1", "Q1", "Q1", "Q2"],
        "amount": [100.0, 200.0, 300.0, 400.0],
    })

    # Sum agg
    p_sum = df.pivot_table(index="dept", columns="quarter", values="amount", aggfunc="sum")
    assert len(p_sum) == 2
    assert "Q1" in p_sum.columns
    assert "Q2" in p_sum.columns

    # Count agg
    p_count = df.pivot_table(index="dept", columns="quarter", values="amount", aggfunc="count")
    assert len(p_count) == 2

    # Top-level okl.pivot_table
    p_top = okl.pivot_table(df, index="dept", columns="quarter", values="amount", aggfunc="max")
    assert len(p_top) == 2


def test_crosstab():
    df = okl.DataFrame({
        "gender": ["F", "M", "F", "M", "F"],
        "handedness": ["R", "R", "L", "R", "R"],
    })

    ct = okl.crosstab(df["gender"], df["handedness"])
    assert isinstance(ct, okl.DataFrame)
    assert len(ct) == 2
    assert "gender" in ct.columns
    assert "R" in ct.columns
    assert "L" in ct.columns


def test_dataframe_explode():
    df = okl.DataFrame({
        "user": ["Alice", "Bob"],
        "tags": ['["python", "gpu"]', '["rust"]'],
    })

    exp = df.explode("tags")
    assert isinstance(exp, okl.DataFrame)
    assert len(exp) == 3
    assert set(exp.columns) == {"user", "tags"}

    d = exp.to_dict()
    assert list(d["user"]) == ["Alice", "Alice", "Bob"]
    assert list(d["tags"]) == ["python", "gpu", "rust"]

    # Top-level okl.explode
    exp2 = okl.explode(df, "tags")
    assert len(exp2) == 3


def test_reshape_accessor():
    df = okl.DataFrame({
        "id": [10, 20],
        "v1": [1.0, 2.0],
        "v2": [3.0, 4.0],
    })

    m = df.reshape.melt(id_vars=["id"], value_vars=["v1", "v2"])
    assert len(m) == 4
    assert "variable" in m.columns
    assert "value" in m.columns

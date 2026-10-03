import pytest
import os
import tempfile
import numpy as np
import openkl as okl
from openkl.nested import ListColumn, StructColumn, ListAccessor, StructAccessor, parse_ndjson, read_json, unnest


def test_list_column_and_accessor():
    list_col = ListColumn.from_int64s("scores", [
        [10, 20, 30],
        [40, 50],
        [60],
    ])
    assert list_col.size == 3

    # Wrap in Series
    df = okl.DataFrame({"scores": list_col})
    s = df["scores"]

    # 1. lengths
    lens = s.list.lengths()
    assert list(lens.to_numpy()) == [3, 2, 1]

    # 2. get element
    firsts = s.list.get(0)
    lasts = s.list.get(-1)
    assert list(firsts.to_numpy()) == [10, 40, 60]
    assert list(lasts.to_numpy()) == [30, 50, 60]

    # 3. membership
    c20 = s.list.contains(20)
    assert list(c20.to_numpy()) == [1, 0, 0]

    # 4. aggregations
    sums = s.list.sum()
    means = s.list.mean()
    assert list(sums.to_numpy()) == [60.0, 90.0, 60.0]
    assert list(means.to_numpy()) == [20.0, 45.0, 60.0]


def test_struct_column_and_accessor():
    df_raw = okl.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "age": [25, 30, 35],
    })

    user_struct = StructColumn("user", [df_raw["name"]._col, df_raw["age"]._col])
    assert user_struct.size == 3
    assert user_struct.field_names == ["name", "age"]

    # Test StructAccessor directly
    acc = StructAccessor(user_struct)
    assert acc.fields == ["name", "age"]

    name_s = acc.field("name")
    age_s = acc.field("age")
    assert list(name_s.to_numpy()) == ["Alice", "Bob", "Charlie"]
    assert list(age_s.to_numpy()) == [25, 30, 35]

    # Test unnest to DataFrame
    unnested_df = acc.unnest(prefix="u")
    assert "u_name" in unnested_df.columns
    assert "u_age" in unnested_df.columns
    assert len(unnested_df) == 3


def test_dataframe_with_struct_and_unnest():
    df_raw = okl.DataFrame({
        "name": ["Alice", "Bob"],
        "score": [100, 95],
    })
    user_struct = StructColumn("user", [df_raw["name"]._col, df_raw["score"]._col])

    df = okl.DataFrame({
        "dept": ["Engineering", "Product"],
        "user": user_struct,
    })

    # Access struct column
    assert "user" in df.columns
    assert df["user"].struct.field("name").to_numpy()[0] == "Alice"
    assert df["user"].struct.field("score").to_numpy()[1] == 95

    # Unnest DataFrame
    unnested = df.unnest("user")
    assert "dept" in unnested.columns
    assert "user_name" in unnested.columns
    assert "user_score" in unnested.columns
    assert len(unnested) == 2


def test_ndjson_parser():
    ndjson_data = (
        '{"id": 101, "name": "Alice", "score": 98.5, "active": true}\n'
        '{"id": 102, "name": "Bob", "score": 85.0, "active": false}\n'
        '{"id": 103, "name": "Charlie", "score": 91.0, "active": true}\n'
    )

    df = okl.parse_ndjson(ndjson_data)
    assert isinstance(df, okl.DataFrame)
    assert len(df) == 3
    assert set(df.columns) == {"id", "name", "score", "active"}

    d = df.to_dict()
    assert list(d["id"]) == [101, 102, 103]
    assert list(d["name"]) == ["Alice", "Bob", "Charlie"]
    assert list(d["active"]) == [1, 0, 1]


def test_read_json_file():
    ndjson_data = (
        '{"city": "Paris", "temp": 22.5}\n'
        '{"city": "Tokyo", "temp": 28.0}\n'
    )
    with tempfile.NamedTemporaryFile("w+", suffix=".ndjson", delete=False) as f:
        f.write(ndjson_data)
        f.flush()
        temp_path = f.name

    try:
        df = okl.read_json(temp_path)
        assert len(df) == 2
        assert "city" in df.columns
        assert "temp" in df.columns
        assert list(df["city"].to_numpy()) == ["Paris", "Tokyo"]
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

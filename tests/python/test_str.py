import pytest
import numpy as np
import openkl as okl
from openkl import col, lit


def test_regex_extraction_and_groups():
    data = [
        "user_id: 101, name: Alice, score: 98.5",
        "user_id: 102, name: Bob, score: 87.0",
        "corrupted_log_entry",
        "user_id: 103, name: Charlie, score: 92.3",
    ]
    s = okl.Series(data, name="logs")

    # Single group extraction
    user_ids = s.str.extract(r"user_id: (\d+)", group_index=1)
    assert len(user_ids) == 4
    assert user_ids.iloc[0] == "101"
    assert user_ids.iloc[1] == "102"
    assert user_ids.iloc[2] == ""
    assert user_ids.iloc[3] == "103"

    # Named capture groups with expand=True returning DataFrame
    pat_named = r"user_id: (?P<user_id>\d+), name: (?P<name>\w+), score: (?P<score>\d+\.\d+)"
    df_extracted = s.str.extract(pat_named, expand=True)
    assert isinstance(df_extracted, okl.DataFrame)
    assert df_extracted.columns == ["user_id", "name", "score"]
    assert len(df_extracted) == 4
    assert df_extracted["user_id"].iloc[0] == "101"
    assert df_extracted["name"].iloc[0] == "Alice"
    assert df_extracted["score"].iloc[0] == "98.5"
    assert df_extracted["name"].iloc[2] == ""


def test_extract_all_matches():
    data = [
        "Tags: #ai, #gpu, #data",
        "No tags here",
        "Single #deeplearning tag",
    ]
    s = okl.Series(data, name="posts")
    all_tags = s.str.extract_all(r"#[a-z]+")
    assert len(all_tags) == 3
    assert all_tags.iloc[0] == ["#ai", "#gpu", "#data"]
    assert all_tags.iloc[1] == []
    assert all_tags.iloc[2] == ["#deeplearning"]


def test_regex_replace_all():
    data = ["order-123-item-456", "test-999", "clean-record"]
    s = okl.Series(data, name="items")

    replaced = s.str.replace_all(r"\d+", "X")
    assert replaced.iloc[0] == "order-X-item-X"
    assert replaced.iloc[1] == "test-X"
    assert replaced.iloc[2] == "clean-record"


def test_str_split_and_expand():
    data = ["red;green;blue", "yellow;orange", "black"]
    s = okl.Series(data, name="colors")

    # Split into nested list
    split_series = s.str.split(";")
    assert len(split_series) == 3
    assert split_series.iloc[0] == ["red", "green", "blue"]
    assert split_series.iloc[1] == ["yellow", "orange"]
    assert split_series.iloc[2] == ["black"]

    # Split with expand=True returning DataFrame
    expanded_df = s.str.split(";", expand=True)
    assert isinstance(expanded_df, okl.DataFrame)
    assert len(expanded_df.columns) == 3
    assert expanded_df.iloc[0, 0] == "red"
    assert expanded_df.iloc[0, 1] == "green"
    assert expanded_df.iloc[0, 2] == "blue"
    assert expanded_df.iloc[1, 2] == ""
    assert expanded_df.iloc[2, 1] == ""


def test_slicing_padding_and_stripping():
    data = ["  Hello OpenKL  ", "apple", "-50", "+120", "xyz"]
    s = okl.Series(data, name="str_col")

    # Strip
    stripped = s.str.strip()
    assert stripped.iloc[0] == "Hello OpenKL"

    # Slice with positive and negative offsets
    sliced_pos = stripped.str.slice(0, 5)
    assert sliced_pos.iloc[0] == "Hello"

    sliced_neg = stripped.str.slice(-6, 6)
    assert sliced_neg.iloc[0] == "OpenKL"

    # Padding
    pad_start = stripped.str.pad_start(16, "*")
    assert pad_start.iloc[0] == "****Hello OpenKL"
    pad_end = stripped.str.pad_end(16, "-")
    assert pad_end.iloc[0] == "Hello OpenKL----"

    # zfill
    zfilled = s.str.zfill(6)
    assert zfilled.iloc[2] == "-00050"
    assert zfilled.iloc[3] == "+00120"
    assert zfilled.iloc[4] == "000xyz"

    # Count matches
    counts = s.str.count_matches("e")
    assert counts.iloc[0] == 2
    assert counts.iloc[1] == 1
    assert counts.iloc[2] == 0


def test_polars_expression_dsl_string_ops():
    df = okl.DataFrame({
        "name": ["alice smith", "bob jones", "charlie brown"],
        "code": ["SYS-101", "APP-202", "DB-303"]
    })

    # Select with str expressions
    res = df.select([
        col("name").str.to_uppercase().alias("upper_name"),
        col("name").str.slice(0, 3).alias("prefix"),
        col("code").str.extract(r"\d+").alias("num_code")
    ])
    assert res.columns == ["upper_name", "prefix", "num_code"]
    assert res["upper_name"].iloc[0] == "ALICE SMITH"
    assert res["prefix"].iloc[0] == "ali"
    assert res["num_code"].iloc[0] == "101"

    # with_columns with predicate contains
    res2 = df.with_columns([
        col("code").str.contains(r"SYS", is_regex=True).alias("is_system"),
        col("name").str.starts_with("a").alias("starts_with_a")
    ])
    assert "is_system" in res2.columns
    assert "starts_with_a" in res2.columns
    assert bool(res2["is_system"].iloc[0]) is True
    assert bool(res2["is_system"].iloc[1]) is False
    assert bool(res2["starts_with_a"].iloc[0]) is True
    assert bool(res2["starts_with_a"].iloc[1]) is False

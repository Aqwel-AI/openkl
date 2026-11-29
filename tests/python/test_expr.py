import pytest
import numpy as np
import openkl as okl
from openkl.expr import col, lit, when, select, with_columns


def test_select_arithmetic_and_aliases():
    df = okl.DataFrame({
        "a": [10.0, 20.0, 30.0],
        "b": [2.0, 5.0, 10.0],
    })

    # Polars-style select with list of expressions
    res = df.select([
        (col("a") * 2.0).alias("a_doubled"),
        (col("a") + col("b")).alias("total"),
    ])

    assert isinstance(res, okl.DataFrame)
    assert len(res) == 3
    assert set(res.columns) == {"a_doubled", "total"}
    d = res.to_dict()
    assert list(d["a_doubled"]) == [20.0, 40.0, 60.0]
    assert list(d["total"]) == [12.0, 25.0, 40.0]

    # Varargs select: df.select(expr1, expr2)
    res2 = df.select(col("a"), (col("b") * 10).alias("b10"))
    assert set(res2.columns) == {"a", "b10"}


def test_with_columns_mutation():
    df = okl.DataFrame({
        "x": [100.0, 200.0],
        "y": [10.0, 20.0],
    })

    mutated = df.with_columns([
        (col("x") / col("y")).alias("ratio"),
        (col("x") + lit(50.0)).alias("x_offset"),
    ])

    assert isinstance(mutated, okl.DataFrame)
    assert len(mutated) == 2
    assert set(mutated.columns) == {"x", "y", "ratio", "x_offset"}
    d = mutated.to_dict()
    assert list(d["ratio"]) == [10.0, 10.0]
    assert list(d["x_offset"]) == [150.0, 250.0]


def test_when_then_otherwise_ternary():
    df = okl.DataFrame({
        "student": ["Alice", "Bob", "Charlie"],
        "score": [95.0, 72.0, 88.0],
    })

    res = df.select([
        col("student"),
        col("score"),
        when(col("score") >= 90.0).then("Honors").otherwise("Standard").alias("track"),
    ])

    assert len(res) == 3
    assert "track" in res.columns
    tracks = list(res["track"].to_numpy())
    assert tracks == ["Honors", "Standard", "Standard"]


def test_multi_expression_group_by():
    df = okl.DataFrame({
        "dept": ["IT", "IT", "HR", "HR"],
        "salary": [100.0, 150.0, 80.0, 90.0],
        "active": [1, 0, 1, 1],
    })

    # GroupBy with filtered and multi-output aggregations
    grouped = df.group_by("dept").agg([
        col("salary").sum().alias("total_salary"),
        col("salary").filter(col("active")).mean().alias("active_mean_salary"),
        col("salary").count().alias("headcount"),
    ])

    assert isinstance(grouped, okl.DataFrame)
    assert len(grouped) == 2
    assert set(grouped.columns) == {"dept", "total_salary", "active_mean_salary", "headcount"}

    d = grouped.to_dict()
    assert list(d["total_salary"]) == [250.0, 170.0]
    assert list(d["active_mean_salary"]) == [100.0, 85.0]
    assert list(d["headcount"]) == [2.0, 2.0]


def test_window_expression_over():
    df = okl.DataFrame({
        "dept": ["IT", "IT", "Sales", "Sales"],
        "val": [10.0, 20.0, 100.0, 200.0],
    })

    res = df.select([
        col("dept"),
        col("val"),
        col("val").mean().over("dept").alias("dept_mean"),
    ])

    assert len(res) == 4
    d = res.to_dict()
    assert list(d["dept_mean"]) == [15.0, 15.0, 150.0, 150.0]

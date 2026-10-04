import pytest
import numpy as np
import openkl as okl
from openkl import Categorical, CategoricalDtype


def test_categorical_creation_and_dtype():
    raw = ["apple", "banana", "apple", "orange", "banana"]
    s = Categorical(raw, name="fruit")

    assert s.name == "fruit"
    assert s.dtype == "category"
    assert isinstance(s.dtype, CategoricalDtype)
    assert s.cat.categories == ["apple", "banana", "orange"]
    assert s.cat.ordered is False

    # Check integer codes
    codes = s.cat.codes
    assert len(codes) == 5
    assert codes.iloc[0] == 0
    assert codes.iloc[1] == 1
    assert codes.iloc[2] == 0
    assert codes.iloc[3] == 2
    assert codes.iloc[4] == 1

    # Check to_list and to_numpy reconstruction
    assert s.to_list() == raw
    assert list(s.to_numpy()) == raw


def test_categorical_ordered_and_reorder():
    sizes = ["M", "L", "S", "XL", "M"]
    cats = ["S", "M", "L", "XL"]
    s = Categorical(sizes, categories=cats, ordered=True, name="size")

    assert s.cat.ordered is True
    assert s.cat.categories == cats
    # "M" should have code 1 in ["S", "M", "L", "XL"]
    assert s.cat.codes.iloc[0] == 1
    # "S" should have code 0
    assert s.cat.codes.iloc[2] == 0

    # Reorder categories
    reversed_cats = ["XL", "L", "M", "S"]
    reordered = s.cat.reorder_categories(reversed_cats)
    assert reordered.cat.categories == reversed_cats
    # "M" in reversed_cats is at index 2
    assert reordered.cat.codes.iloc[0] == 2
    # "S" in reversed_cats is at index 3
    assert reordered.cat.codes.iloc[2] == 3


def test_categorical_add_remove_set():
    s = Categorical(["bronze", "silver", "gold"], name="medal")
    assert s.cat.categories == ["bronze", "silver", "gold"]

    # Add categories
    s2 = s.cat.add_categories(["platinum", "diamond"])
    assert s2.cat.categories == ["bronze", "silver", "gold", "platinum", "diamond"]
    assert s2.to_list() == ["bronze", "silver", "gold"]

    # Remove categories
    s3 = s.cat.remove_categories(["silver"])
    assert s3.cat.categories == ["bronze", "gold"]
    # "silver" should have become code -1
    assert s3.cat.codes.iloc[1] == -1

    # Set categories
    s4 = s.cat.set_categories(["gold", "bronze", "extra"])
    assert s4.cat.categories == ["gold", "bronze", "extra"]
    assert s4.cat.codes.iloc[0] == 1  # bronze is now index 1
    assert s4.cat.codes.iloc[1] == -1 # silver was dropped
    assert s4.cat.codes.iloc[2] == 0  # gold is now index 0


def test_dataframe_categorical_groupby_and_filtering():
    df = okl.DataFrame({
        "status": Categorical(["active", "pending", "active", "pending", "closed"]),
        "revenue": [100.0, 50.0, 200.0, 75.0, 300.0]
    })

    assert df["status"].dtype == "category"
    assert df["status"].cat.categories == ["active", "pending", "closed"]

    # Comparison filter
    mask = df["status"] == "active"
    filtered = df[mask]
    assert len(filtered) == 2
    assert list(filtered["revenue"].to_numpy()) == [100.0, 200.0]

    # Groupby
    grouped = df.groupby("status").sum()
    assert "status" in grouped.columns
    assert "revenue_sum" in grouped.columns or "revenue" in grouped.columns
    assert len(grouped) == 3


def test_astype_categorical():
    s = okl.Series(["cat", "dog", "cat", "bird"], name="animal")
    assert s.dtype != "category"

    s_cat = s.astype("category")
    assert s_cat.dtype == "category"
    assert s_cat.cat.categories == ["cat", "dog", "bird"]
    assert s_cat.cat.codes.iloc[0] == 0
    assert s_cat.cat.codes.iloc[1] == 1

    # astype with explicit CategoricalDtype
    dtype_ordered = CategoricalDtype(categories=["bird", "dog", "cat"], ordered=True)
    s_ordered = s.astype(dtype_ordered)
    assert s_ordered.cat.ordered is True
    assert s_ordered.cat.categories == ["bird", "dog", "cat"]
    # "cat" in ["bird", "dog", "cat"] is code 2
    assert s_ordered.cat.codes.iloc[0] == 2
    # "dog" is code 1
    assert s_ordered.cat.codes.iloc[1] == 1
    # "bird" is code 0
    assert s_ordered.cat.codes.iloc[3] == 0

import numpy as np
import pytest

import openkl as okl


def test_profile_data():
    df = okl.DataFrame({"x": [1.0, np.nan, np.inf], "s": ["a", "a", "a"]})
    result = df.custom.profile_data()
    assert result["x"]["missing_count"] == 1
    assert result["x"]["nonfinite_count"] == 1
    assert result["x"]["min"] == result["x"]["max"] == 1
    assert result["s"]["constant"]
    assert list(df.custom.profile_data("x")) == ["x"]


def test_validate_rules():
    df = okl.DataFrame({"x": [1, -1, 2]})
    result = df.custom.validate_rules({"positive": df["x"] > 0, "first": lambda f: [1, 0, 0]})
    assert result == {"passed": False, "rules_checked": 2, "failures": [
        {"row": 1, "rule": "positive", "reason": "false"},
        {"row": 1, "rule": "first", "reason": "false"},
        {"row": 2, "rule": "first", "reason": "false"}]}
    with pytest.raises(ValueError):
        df.custom.validate_rules({"bad": [True]})
    with pytest.raises(TypeError):
        df.custom.validate_rules({"bad": ["yes"] * 3})
    with pytest.raises(TypeError):
        df.custom.validate_rules({"bad": [2, 1, 0]})


def test_infer_contract():
    df = okl.DataFrame({"x": [1, 5], "s": ["a", "b"]})
    contract = df.custom.infer_contract(max_categories=2)
    assert contract["x"] == {"dtype": "DataType.Int32", "min": 1, "max": 5, "max_missing_rate": 0}
    assert contract["s"]["allowed"] == ["a", "b"]
    assert df.custom.validate_contract(contract)["passed"]
    assert "allowed" not in df.custom.infer_contract(max_categories=1)["s"]


def test_validate_contract():
    df = okl.DataFrame({"x": [1.0, np.nan, 7.0], "s": ["a", "b", "c"]})
    result = df.custom.validate_contract({"x": {"max_missing_rate": 0, "min": 2, "max": 5},
                                          "s": {"allowed": ["a", "b"]}, "missing": {}}, allow_extra=False)
    assert [(v["column"], v["row"], v["rule"]) for v in result["failures"]] == [
        ("x", None, "max_missing_rate"), ("x", 0, "min"), ("x", 2, "max"),
        ("s", 2, "allowed"), ("missing", None, "required")]
    assert df.custom.validate_contract({"absent": {"required": False}})["passed"]
    with pytest.raises(ValueError):
        df.custom.validate_contract({"x": {"maximum": 2}})
    with pytest.raises(TypeError):
        df.custom.validate_contract({"s": {"min": 0}})


def test_missing_patterns():
    df = okl.DataFrame({"x": [1.0, np.nan, np.nan], "y": [np.nan, 2.0, np.nan]})
    assert df.custom.missing_patterns() == [
        {"columns": ("y",), "count": 1, "rows": [0]},
        {"columns": ("x",), "count": 1, "rows": [1]},
        {"columns": ("x", "y"), "count": 1, "rows": [2]}]


def test_duplicate_groups():
    df = okl.DataFrame({"x": [1.0, 1.0, np.nan, np.nan], "y": [0, 1, 2, 2]})
    assert df.custom.duplicate_groups("x") == [
        {"key": (1.0,), "count": 2, "rows": [0, 1]},
        {"key": (None,), "count": 2, "rows": [2, 3]}]
    assert df.custom.duplicate_groups(["x", "y"])[0]["rows"] == [2, 3]
    with pytest.raises(ValueError):
        df.custom.duplicate_groups(min_count=0)


def test_quality_empty_and_validation():
    df = okl.DataFrame({"x": np.array([], dtype=np.float64)})
    assert df.custom.profile_data()["x"]["count"] == 0
    assert df.custom.duplicate_groups() == []
    assert df.custom.missing_patterns() == []
    assert df.custom.validate_rules({"empty": np.array([], dtype=bool)})["passed"]
    with pytest.raises(KeyError):
        df.custom.profile_data("absent")
    with pytest.raises(ValueError):
        df.custom.profile_data(["x", "x"])

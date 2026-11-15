import numpy as np
import pytest

import openkl as okl


def with_null(values, position):
    col = okl.Series(values)
    mask = np.zeros(len(values), dtype=bool)
    mask[position] = True
    return okl.Series(okl._openkl.set_null_mask(col._col, okl.Series(mask)._col))


def test_normalize_text_and_preserve_nulls_and_input():
    df = okl.DataFrame({"s": with_null([" Ａ\t B ", "hidden"], 1),
                        "n": with_null([10, 20], 1)})
    result = df.custom.normalize_text("s", case="casefold")
    assert result["data"]["s"].to_list()[0] == "a b"
    assert result["data"]["s"].is_null().to_list() == [0, 1]
    assert result["data"]["n"].is_null().to_list() == [0, 1]
    assert df["s"].to_list()[0] == " Ａ\t B "
    assert result["changes"] == [{"row": 0, "column": "s", "before": " Ａ\t B ", "after": "a b"}]
    with pytest.raises(ValueError):
        df.custom.normalize_text("s", case="title")
    with pytest.raises(TypeError):
        df.custom.normalize_text("n")


def test_parse_numeric_strict_separators_and_failures():
    df = okl.DataFrame({"s": ["1.234,50", "-2,5e1", "12.34,5", "NaN", "1e999", ",5 "]})
    result = df.custom.parse_numeric("s", decimal=",", thousands=".")
    np.testing.assert_allclose(result["data"]["s"].to_numpy(), [1234.5, -25, np.nan, np.nan, np.nan,.5], equal_nan=True)
    assert [f["row"] for f in result["failures"]] == [2, 3, 4]
    with pytest.raises(ValueError, match="row 2"):
        df.custom.parse_numeric("s", decimal=",", thousands=".", errors="raise")
    with pytest.raises(ValueError):
        df.custom.parse_numeric("s", decimal=",", thousands=",")
    spaced = okl.DataFrame({"s": ["\u00a01.5", ""]})
    assert spaced.custom.parse_numeric("s")["failures"][0]["row"] == 1
    assert spaced.custom.parse_numeric("s")["data"]["s"].to_list()[0] == 1.5


def test_parse_numeric_float_range_boundaries():
    df = okl.DataFrame({"s": ["1.7976931348623157e308", "5e-324", "-0.0", "1e309", "1e-999"]})
    result = df.custom.parse_numeric("s")
    values = result["data"]["s"].to_numpy()
    assert values[0] == np.finfo(np.float64).max
    assert values[1] == np.nextafter(0.0, 1.0)
    assert values[2] == 0.0 and np.signbit(values[2])
    assert [failure["row"] for failure in result["failures"]] == [3, 4]


def test_resolve_duplicates_priority_and_ties():
    df = okl.DataFrame({"key": [1, 1, 2, 2], "score": [3.0, 4.0, np.nan, 1.0], "row": [0, 1, 2, 3]})
    result = df.custom.resolve_duplicates("key", priority="score")
    assert result["data"]["row"].to_list() == [1, 3]
    assert [(r["row"], r["retained_row"]) for r in result["changes"]] == [(0, 1), (2, 3)]
    assert df.custom.resolve_duplicates("key", ties="last")["data"]["row"].to_list() == [1, 3]
    assert df.custom.resolve_duplicates("key", priority=["score", "row"], ascending=[True, False])["data"]["row"].to_list() == [0, 3]
    with pytest.raises(ValueError):
        df.custom.resolve_duplicates("key", priority="score", ascending=[])


def test_rare_categories_reference_and_thresholds():
    reference = okl.DataFrame({"s": ["a", "a", "b"]})
    df = okl.DataFrame({"s": ["a", "b", "c"]})
    result = df.custom.rare_categories("s", min_count=2, reference=reference)
    assert result["data"]["s"].to_list() == ["a", "__OTHER__", "__OTHER__"]
    assert df.custom.rare_categories("s", min_count=0, min_fraction=.5, reference=reference)["data"]["s"].to_list() == result["data"]["s"].to_list()
    with pytest.raises(ValueError, match="collides"):
        df.custom.rare_categories("s", replacement="a")
    with pytest.raises(ValueError):
        df.custom.rare_categories("s", min_fraction=2)


def test_winsorize_reference_and_reusable_bounds():
    reference = okl.DataFrame({"x": [0.0, 10.0]})
    df = okl.DataFrame({"x": [-100.0, 5.0, 100.0, np.nan, np.inf]})
    result = df.custom.winsorize("x", quantiles=(0, 1), reference=reference)
    np.testing.assert_allclose(result["data"]["x"].to_numpy(), [0, 5, 10, np.nan, np.inf], equal_nan=True)
    assert result["parameters"]["bounds"] == {"x": [0, 10]}
    again = df.custom.winsorize("x", bounds=result["parameters"]["bounds"])
    np.testing.assert_allclose(again["data"]["x"].to_numpy(), result["data"]["x"].to_numpy(), equal_nan=True)
    with pytest.raises(ValueError):
        df.custom.winsorize("x", bounds={"x": [10, 0]})


def test_fill_by_group_reference_and_fallback():
    baseline = okl.DataFrame({"g": ["a", "a", "b"], "x": [2.0, 4.0, np.nan]})
    df = okl.DataFrame({"g": ["a", "b", "c", "a"], "x": [np.nan, np.nan, np.nan, 9.0]})
    result = df.custom.fill_by_group("x", by="g", method="mean", fallback=0, reference=baseline)
    assert result["data"]["x"].to_list() == [3, 0, 0, 9]
    missing = df.custom.fill_by_group("x", by="g", reference=baseline)
    np.testing.assert_allclose(missing["data"]["x"].to_numpy(), [3, np.nan, np.nan, 9], equal_nan=True)
    with pytest.raises(ValueError):
        df.custom.fill_by_group("x", by="g", method="guess")


def test_cleaning_empty_and_unknown_columns():
    df = okl.DataFrame({"s": np.array([], dtype=str), "x": np.array([], dtype=np.float64)})
    assert df.custom.normalize_text("s")["data"].shape == (0, 2)
    assert df.custom.parse_numeric("s")["failures"] == []
    assert df.custom.rare_categories("s")["changes"] == []
    assert df.custom.winsorize("x")["parameters"]["bounds"] == {"x": None}
    assert df.custom.fill_by_group("x", "s")["changes"] == []
    assert df.custom.resolve_duplicates("s")["data"].shape == (0, 2)
    with pytest.raises(KeyError):
        df.custom.parse_numeric("missing")

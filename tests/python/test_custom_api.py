"""Small integration checks for dependency boundaries, masks and API coverage."""

import builtins
import inspect
from pathlib import Path
import runpy

import numpy as np
import pytest

import openkl as okl


def test_all_thirty_examples_without_optional_data_libraries(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"pandas", "polars", "scipy", "sklearn", "pyarrow"}:
            raise AssertionError(f"Custom workflow imported optional dependency {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    path = Path(__file__).resolve().parents[2] / "examples" / "11_custom_data_workflows.py"
    results = runpy.run_path(str(path))["run_examples"]()
    accessor = okl.DataFrame({"x": [1]}).custom
    public_methods = {name for name, value in inspect.getmembers(type(accessor), inspect.isfunction)
                      if not name.startswith("_")}
    assert len(results) == 30
    assert set(results) <= public_methods
    assert results["validate_contract"]["passed"]
    assert results["parse_numeric"]["failures"][0]["row"] == 1
    assert results["funnel_report"]["steps"][-1]["reached"] == 1
    assert results["compare_rows"]["changed"] == []
    assert results["schema_diff"]["added"] == ["session"]
    assert all(row["matched"] for row in results["reconcile_totals"])
    assert results["change_points"][0]["row"] == 3


def test_nullable_rule_mask():
    df = okl.DataFrame({"x": [1, 2, 3]})
    assert df.custom.validate_rules({"nullable": [True, None, False]})["failures"] == [
        {"row": 1, "rule": "nullable", "reason": "null"},
        {"row": 2, "rule": "nullable", "reason": "false"}]


def test_native_nullable_rule_and_boolean_data():
    df = okl.DataFrame({"x": [True, False]})
    mask = okl.Series(okl._openkl.set_null_mask(
        okl.Series([True, True])._col, okl.Series([True, False])._col))
    assert df.custom.validate_rules({"native": mask})["failures"] == [{"row": 0, "rule": "native", "reason": "null"}]
    assert df.custom.profile_data()["x"]["distinct_count"] == 2


def test_negative_zero_hash_membership_matches_positive_zero():
    from openkl.analytics.custom._utils import hash_fraction
    assert hash_fraction((-0.0,), 42) == hash_fraction((0.0,), 42)


def test_unmodified_nulls_survive_splitting_and_deduplication():
    original = okl.Series([10, 20, 30])
    masked = okl.Series(okl._openkl.set_null_mask(original._col, okl.Series([False, True, False])._col))
    df = okl.DataFrame({"id": [1, 2, 3], "n": masked})
    split = df.custom.time_split("id", [2])
    assert split["data"][1]["n"].is_null().to_list() == [1, 0]
    assert df.custom.resolve_duplicates("id")["data"]["n"].is_null().to_list() == [0, 1, 0]
    assert df.custom.sample_by_hash("id", 1)["data"]["n"].dtype == df["n"].dtype


def test_large_finite_cleaning_statistics():
    reference = okl.DataFrame({"g": [1, 1], "x": np.array([-1e308, 1e308], dtype=np.float64)})
    current = okl.DataFrame({"g": [1], "x": [np.nan]})
    for method in ("median", "mean"):
        assert current.custom.fill_by_group("x", "g", method=method, reference=reference)["data"]["x"].to_list() == [0]
    result = reference.custom.winsorize("x", quantiles=(.25,.75))
    np.testing.assert_allclose(result["data"]["x"].to_numpy(), [-5e307, 5e307])


def test_unsupported_vectors_are_rejected():
    df = okl.DataFrame({"embedding": okl.Series([[1, 2], [3, 4]], dtype=okl.Vector(2)), "id": [1, 2]})
    with pytest.raises(TypeError, match="scalar"):
        df.custom.profile_data("embedding")
    with pytest.raises(TypeError, match="scalar"):
        df.custom.sample_by_hash("id", 1)


@pytest.mark.parametrize("kwargs", [{"dtype": 1}, {"max_missing_rate": 2}, {"min": 5, "max": 1}])
def test_invalid_contract_arguments(kwargs):
    with pytest.raises((TypeError, ValueError)):
        okl.DataFrame({"x": [1]}).custom.validate_contract({"x": kwargs})

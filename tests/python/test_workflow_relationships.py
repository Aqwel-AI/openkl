import numpy as np
import pytest
import openkl as okl


def test_compound_uniqueness_and_foreign_keys():
    child = okl.DataFrame({"a": [1, 1, 2, 3], "b": ["x", "x", "y", "z"]})
    parent = okl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    unique = child.custom.validate_unique(["a", "b"])
    assert [f["row"] for f in unique["failures"]] == [0, 1]
    foreign = child.custom.validate_foreign_keys(parent, ["a", "b"])
    assert foreign["failures"] == [{"row": 3, "key": (3, "z"), "rule": "orphan_key"}]
    with pytest.raises(ValueError, match="unique"):
        child.custom.validate_foreign_keys(child, ["a", "b"])


def test_null_policy_and_conditional_requirements():
    df = okl.DataFrame({"key": [1., np.nan, 1.], "value": [np.nan, 2., 3.]})
    parent = okl.DataFrame({"key": [1.]})
    assert df.custom.validate_foreign_keys(parent, "key")["exempt_rows"] == 1
    assert df.custom.validate_foreign_keys(parent, "key", allow_null=False)["failures"][0]["rule"] == "null_key"
    assert len(df.custom.validate_unique("key")["failures"]) == 3
    result = df.custom.validate_required_when("value", [True, None, False])
    assert {(f["row"], f["reason"]) for f in result["failures"]} == {(0, "required_missing"), (1, "null_condition")}


def test_checked_merge_compound_outer_coalescing_and_payload_nulls():
    a = okl.DataFrame({"a": [1, 2], "b": ["x", "y"], "value": [10, 20]})
    b = okl.DataFrame({"a": [1, 3], "b": ["x", "z"], "value": [100, 300]})
    result = a.custom.checked_merge(b, on=["a", "b"], how="outer", validate="one_to_one")
    output = result["data"]
    assert output["a"].to_list() == [1, 2, 3]
    assert output["b"].to_list() == ["x", "y", "z"]
    assert output["value_x"].is_null().to_list() == [0, 0, 1]
    assert output["value_y"].is_null().to_list() == [0, 1, 0]
    assert result["unmatched_left"] == result["unmatched_right"] == [1]
    assert result["left_positions"].tolist() == [0, 1, -1]


def test_checked_merge_guards_before_materialization_and_empty_keys():
    a = okl.DataFrame({"id": [1, 1], "x": [10, 20]})
    b = okl.DataFrame({"id": [1, 1], "x": [100, 200]})
    with pytest.raises(ValueError, match="cardinality"):
        a.custom.checked_merge(b, "id")
    with pytest.raises(ValueError, match="4 rows"):
        a.custom.checked_merge(b, "id", validate="many_to_many", max_rows=3)
    assert len(a.custom.checked_merge(b, "id", validate="many_to_many")["data"]) == 4
    with pytest.raises(ValueError, match="duplicate output"):
        a.custom.checked_merge(b, "id", validate="many_to_many", suffixes=("", ""))
    empty = okl.DataFrame({"id": np.array([], dtype=np.int32), "x": np.array([], dtype=np.int32)})
    assert empty.custom.checked_merge(a, "id", how="outer", validate="one_to_many")["data"]["id"].to_list() == [1, 1]

import numpy as np
import pytest

import openkl as okl


def test_leakage_report_counts_and_capped_examples():
    a = okl.DataFrame({"id": [1, 1, 2], "t": [0, 1, 2], "x": [3, 4, 5]})
    b = okl.DataFrame({"id": [1, 3], "t": [1, 3], "x": [4, 6]})
    report = a.custom.leakage_report(b, entity="id", on="t", max_examples=0)
    assert report["entity_overlap_count"] == 1
    assert report["duplicate_row_overlap_count"] == 1
    assert report["entity_examples"] == report["duplicate_examples"] == []
    assert report["time_overlap"] == {"start": 1, "end": 2}
    assert report["warnings"] == ["shared_entities", "duplicate_rows", "overlapping_time_ranges"]
    with pytest.raises(ValueError):
        a.custom.leakage_report(b, max_examples=-1)


def test_group_split_coverage_disjointness_and_order_independence():
    df = okl.DataFrame({"g": ["a", "a", "b", "c", "d", "b"], "row": [0, 1, 2, 3, 4, 5]})
    report = df.custom.group_split("g", fractions=(.5,.5), seed=42)
    assert sorted(np.concatenate(report["positions"]).tolist()) == list(range(6))
    assignment = {}
    for index, part in enumerate(report["data"]):
        for group in part["g"].to_list():
            assert group not in assignment or assignment[group] == index
            assignment[group] = index
    reversed_df = df.take([5, 4, 3, 2, 1, 0])
    reversed_report = reversed_df.custom.group_split("g", fractions=(.5,.5), seed=42)
    assert [{*part["g"].to_list()} for part in report["data"]] == [{*part["g"].to_list()} for part in reversed_report["data"]]
    all_later = df.custom.group_split("g", fractions=(0, 1))
    assert len(all_later["data"][0]) == 0 and len(all_later["data"][1]) == 6
    with pytest.raises(ValueError):
        df.custom.group_split("g", fractions=(.5,.4))


def test_time_split_boundaries_input_order_and_large_integers():
    df = okl.DataFrame({"t": [20, 0, 10, 9, 21]})
    result = df.custom.time_split("t", [10, 20])
    assert [v.tolist() for v in result["positions"]] == [[1, 3], [2], [0, 4]]
    assert [part["t"].to_list() for part in result["data"]] == [[0, 9], [10], [20, 21]]
    large = okl.DataFrame({"t": np.array([2**60, 2**60 + 1], dtype=np.int64)})
    assert [v.tolist() for v in large.custom.time_split("t", [2**60 + 1])["positions"]] == [[0], [1]]
    with pytest.raises(ValueError):
        df.custom.time_split("t", [10, 10])


def test_purged_time_split_label_overlap_and_embargo():
    df = okl.DataFrame({"t": [0, 8, 10, 11, 12, 20], "end": [5, 10, 11, 15, 19, 22]})
    report = df.custom.purged_time_split("t", "end", [10, 20], embargo=2)
    assert [v.tolist() for v in report["positions"]] == [[0], [4], []]
    assert report["excluded"] == [{"row": 1, "reasons": ["label_overlap"]},
                                     {"row": 2, "reasons": ["embargo"]},
                                     {"row": 3, "reasons": ["embargo"]},
                                     {"row": 5, "reasons": ["embargo"]}]
    exact = df.custom.purged_time_split("t", "end", [10], embargo=0)
    assert 2 in exact["positions"][1]
    with pytest.raises(ValueError):
        okl.DataFrame({"t": [5], "end": [4]}).custom.purged_time_split("t", "end", [10])


def test_sample_by_hash_reproducible_and_group_consistent():
    df = okl.DataFrame({"id": list(range(20)) + [0]})
    a = df.custom.sample_by_hash("id", fraction=.5, seed=7)
    b = df.take(list(reversed(range(21)))).custom.sample_by_hash("id", fraction=.5, seed=7)
    assert set(a["data"]["id"].to_list()) == set(b["data"]["id"].to_list())
    assert 0 < len(a["data"]) < len(df)
    assert (0 in a["positions"]) == (20 in a["positions"])
    assert len(df.custom.sample_by_hash("id", fraction=0)["data"]) == 0
    assert len(df.custom.sample_by_hash("id", fraction=1)["data"]) == len(df)
    with pytest.raises(ValueError):
        df.custom.sample_by_hash("id", fraction=2)


def test_feature_health_flags_and_pairwise_finite_correlations():
    df = okl.DataFrame({"id": [1, 2, 3, 4], "scaled": [2, 4, 6, 8], "fixed": [1, 1, 1, 1],
                        "missing": [np.nan, np.nan, np.nan, 3.0], "text": ["a", "a", "b", "b"]})
    report = df.custom.feature_health(identifier_min_count=4, missing_threshold=.5)
    assert report["columns"]["id"]["flags"] == ["near_identifier"]
    assert report["columns"]["fixed"]["flags"] == ["constant"]
    assert report["columns"]["missing"]["flags"] == ["constant", "mostly_missing"]
    assert report["correlated_pairs"] == [{"left": "id", "right": "scaled", "correlation": 1.0, "count": 4}]
    assert list(df.custom.feature_health(columns="text")["columns"]) == ["text"]
    with pytest.raises(ValueError):
        df.custom.feature_health(correlation_threshold=2)


def test_empty_features_and_missing_keys():
    df = okl.DataFrame({"t": np.array([], dtype=np.float64), "id": np.array([], dtype=np.int64)})
    assert all(len(part) == 0 for part in df.custom.group_split("id")["data"])
    assert all(len(part) == 0 for part in df.custom.time_split("t", [1])["data"])
    assert df.custom.purged_time_split("t", "t", [1])["excluded"] == []
    assert df.custom.sample_by_hash("id")["positions"].tolist() == []
    assert df.custom.leakage_report(df, entity="id", on="t")["warnings"] == []
    assert df.custom.feature_health()["correlated_pairs"] == []
    missing = okl.DataFrame({"id": [np.nan]})
    with pytest.raises(ValueError):
        missing.custom.group_split("id")
    with pytest.raises(KeyError):
        df.custom.sample_by_hash("unknown")

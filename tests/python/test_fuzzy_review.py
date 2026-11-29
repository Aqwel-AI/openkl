"""Review, persist and reuse fuzzy match approvals."""

import pytest

import openkl as okl


def test_review_approvals_survive_reorder_but_not_changed_evidence(tmp_path):
    left = okl.DataFrame({"order": [1, 2, 3], "name": ["Acme Ltd.", "Acme Ltd.", "No match"],
                          "country": ["US", "GB", "US"]})
    right = okl.DataFrame({"customer": [40, 20, 30], "name": ["Acme Limited"] * 3,
                           "market": ["GB", "US", "US"], "region": ["UK", "west", "east"]})
    review = left.custom.fuzzy_join_review(
        right, left_id="order", right_id="customer", left_on="name",
        block_by="country", right_block_by="market", aliases={"ltd": "limited"})
    assert [row["status"] for row in review["rows"]] == ["ambiguous", "suggested", "unmatched"]
    assert review["rows"][0]["candidates"][0]["method"] == "normalized_exact"
    with pytest.raises(ValueError, match="not offered"):
        review.approve([((1,), (40,))])

    path = tmp_path / "matches.json"
    review.approve([((1,), (20,)), ((2,), (40,))]).save(path)
    approvals = okl.ApprovedMatches.load(path)
    assert approvals.apply(left, right.take([2, 0, 1]))["right_positions"].tolist() == [2, 1, -1]
    right["name"] = ["New name", "Acme Limited", "Acme Limited"]
    result = approvals.apply(left, right, right_columns=["region"])
    assert result["data"]["matched_region"].is_null().to_list() == [0, 1, 1]
    assert result["stale"][0]["left_key"] == (2,)


def test_fuzzy_join_bounds_candidate_work_and_detects_hidden_ties():
    left = okl.DataFrame({"id": [1], "name": ["A"]})
    right = okl.DataFrame({"id": [2, 3], "name": ["A", "A"]})
    kw = dict(left_id="id", right_id="id", left_on="name")
    with pytest.raises(ValueError, match="comparison limit"):
        left.custom.fuzzy_join_review(right, max_comparisons=1, **kw)
    review = left.custom.fuzzy_join_review(right, top_k=1, **kw)
    assert review["rows"][0]["status"] == "ambiguous"
    assert len(review["rows"][0]["candidates"]) == 1


def test_join_preview_matches_outer_join_without_expansion(monkeypatch):
    left = okl.DataFrame({"key": [1, 1, 2]})
    right = okl.DataFrame({"key": [1, 1, 1, 3]})
    joined = left.custom.checked_merge(right, "key", how="outer", validate="many_to_many")

    def no_expansion(*args):
        pytest.fail("Join preview expanded output rows")

    monkeypatch.setattr("openkl.analytics.custom.relationships.join_positions", no_expansion)
    report = left.custom.join_preview(right, "key", how="outer")
    assert report["rows"] == len(joined["data"]) == 8
    assert report["expansion_examples"] == [
        {"key": (1,), "left_rows": 2, "right_rows": 3, "output_rows": 6}
    ]
    assert report["unmatched_left_sample"].tolist() == [2]
    assert report["unmatched_right_sample"].tolist() == [3]


def test_mean_change_explains_population_mix_and_within_group_change():
    before = okl.DataFrame({"g": ["A", "B", "B"], "rate": [0, 1, 1]})
    after = okl.DataFrame({"g": ["A", "A", "B", "C"], "rate": [0, 1, 1, 0]})
    report = after.custom.explain_mean_change(before, by="g", value="rate")
    assert report["delta"] == pytest.approx(0.5 - 2 / 3)
    assert report["within_effect"] == pytest.approx(5 / 24)
    assert report["mix_effect"] == pytest.approx(-3 / 8)
    assert sum(row["delta"] for row in report["groups"]) == pytest.approx(report["delta"])


def test_audit_html_escapes_source_values_and_can_hide_them(tmp_path):
    from openkl.analytics.custom.audit_view import TraceComparison

    unsafe = "<script>alert(1)</script>"
    report = TraceComparison({
        "groups": [{"group": ("east",), "before": 50, "after": 0}],
        "changed_rows": [{"row_key": (unsafe,), "before": ("matched", (1,), ("east",), 987654),
                          "after": ("filtered", None, None, None)}],
    })
    assert unsafe not in report._repr_html_()
    assert "&lt;script&gt;" in report._repr_html_()
    path = tmp_path / "audit.html"
    rendered = report.to_html(path, show_keys=False, show_values=False)
    assert "alert" not in rendered
    assert "987654" not in rendered
    assert "matched → filtered" in rendered
    assert path.read_text() == rendered

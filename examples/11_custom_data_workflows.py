"""Small CPU examples for all 30 custom workflows; no optional dependencies.

From a source checkout:
    PYTHONPATH=python python examples/11_custom_data_workflows.py
"""

import numpy as np
import openkl as okl


def run_examples():
    events = okl.DataFrame({
        "id": [1, 2, 3, 4, 5, 6],
        "user": ["a", "a", "a", "b", "b", "c"],
        "time": [0, 2, 5, 0, 4, 10],
        "label_end": [1, 3, 6, 1, 5, 11],
        "event": ["view", "cart", "buy", "view", "buy", "view"],
        "amount": [10.0, 11.0, 20.0, np.nan, 9.0, 8.0],
    }, device="cpu")
    baseline = events.custom.sample_by_hash("id", fraction=1)["data"]
    results = {}

    # 1–6: inspect data and turn requirements into checkable rules.
    results["profile_data"] = events.custom.profile_data()
    results["validate_rules"] = events.custom.validate_rules({"positive": events["amount"] > 0})
    contract = events.custom.infer_contract(max_categories=10)
    results["infer_contract"] = contract
    results["validate_contract"] = events.custom.validate_contract(contract)
    results["missing_patterns"] = events.custom.missing_patterns(["amount", "event"])
    results["duplicate_groups"] = events.custom.duplicate_groups("user")

    # 7–12: transformations return data, changes and explicit parameters.
    text = okl.DataFrame({"label": [" Ａ  ", "B\tB"], "price": ["1,000.50", "bad"]})
    results["normalize_text"] = text.custom.normalize_text("label", case="casefold")
    results["parse_numeric"] = text.custom.parse_numeric("price", thousands=",")
    results["resolve_duplicates"] = events.custom.resolve_duplicates("user", priority="time", ascending=False)
    results["rare_categories"] = events.custom.rare_categories("event", min_count=2)
    results["winsorize"] = events.custom.winsorize("amount", quantiles=(0, .8), reference=baseline)
    results["fill_by_group"] = events.custom.fill_by_group("amount", "user", method="median", fallback=0)

    # 13–18: event ordering, funnel steps, cohorts and interval boundaries.
    events["session"] = events.sessionize("time", gap=3, by="user")
    results["session_summary"] = events.custom.session_summary("session", "time", values="amount")
    results["event_gaps"] = events.custom.event_gaps("time", by="user")
    results["funnel_report"] = events.custom.funnel_report("event", "time", ["view", "cart", "buy"], "user", max_duration=5)
    results["cohort_retention"] = events.custom.cohort_retention("user", "time", period=5, max_periods=3)
    intervals = okl.DataFrame({"start": [0, 2, 8], "end": [5, 6, 9]})
    windows = okl.DataFrame({"start": [4, 10], "end": [8, 11]})
    results["interval_join"] = intervals.custom.interval_join(windows, closed="left", how="left")
    results["interval_coverage"] = intervals.custom.interval_coverage("start", "end", window=(0, 10))

    # 19–24: compare a current dataset against an explicit baseline.
    results["categorical_drift"] = events.custom.categorical_drift(baseline, "event")
    results["missingness_drift"] = events.custom.missingness_drift(baseline, "amount")
    results["schema_diff"] = events.custom.schema_diff(baseline)
    results["compare_rows"] = events.custom.compare_rows(baseline, keys="id", columns="amount", atol=.01)
    results["reconcile_totals"] = events.custom.reconcile_totals(baseline, "user", "amount", atol=.01)
    timeline = okl.DataFrame({"value": [0, 0, 0, 5, 5, 5]})
    results["change_points"] = timeline.custom.change_points("value", threshold=4, min_segment=3)

    # 25–30: reproducible membership and explicit leakage warning reports.
    results["leakage_report"] = events.custom.leakage_report(baseline, entity="user", on="time", max_examples=2)
    results["group_split"] = events.custom.group_split("user", fractions=(.7, .3), seed=42)
    results["time_split"] = events.custom.time_split("time", cutoffs=[3, 8])
    results["purged_time_split"] = events.custom.purged_time_split("time", "label_end", cutoffs=[3, 8], embargo=1)
    results["sample_by_hash"] = events.custom.sample_by_hash("user", fraction=.5, seed=42)
    results["feature_health"] = events.custom.feature_health(["id", "amount"], identifier_min_count=5)
    return results


if __name__ == "__main__":
    results = run_examples()
    print(f"Executed {len(results)} custom workflow examples on small CPU datasets.")
    print("Functions: " + ", ".join(results))

"""End-to-end example of the eight workflow additions on small CPU data.

    PYTHONPATH=python python examples/12_reusable_audited_workflows.py

Optional --output DIRECTORY retains the JSON, HTML, CSV and SQLite artifacts.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np
import openkl as okl
from openkl.analytics.custom import CleaningPipeline, BaselineMonitor, WorkflowReport


def run_examples(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    train = okl.DataFrame({"id": [1, 2, 3, 4], "customer": ["a", "a", "b", "b"],
                          "amount": np.array([10., 20., 30., 40.]), "label": [" A ", "A", "B", "B"]}, device="cpu")
    incoming = okl.DataFrame({"id": [5, 6], "customer": ["a", "b"],
                             "amount": np.array([np.nan, 1000.]), "label": [" A ", "C"]}, device="cpu")
    # 1. Fit preprocessing once; future transformations reuse these statistics.
    pipeline = train.custom.pipeline([
        {"operation": "normalize_text", "columns": "label", "case": "casefold"},
        {"operation": "rare_categories", "columns": "label", "min_count": 2},
        {"operation": "fill_by_group", "columns": "amount", "by": "customer", "fallback": 0},
        {"operation": "winsorize", "columns": "amount", "quantiles": [0, 1]},
    ])
    pipeline.save(output / "pipeline.json")
    restored = CleaningPipeline.load(output / "pipeline.json")
    cleaned = restored.transform(incoming)

    # 2. Existing dictionary-like access still works; exports include frame metadata.
    assert cleaned["data"]["amount"].to_list() == [15, 40]
    cleaned.to_json(output / "cleaning_report.json")
    cleaned.to_html(output / "cleaning_report.html")
    summary = cleaned.summary()
    roundtrip = WorkflowReport.from_json(cleaned.to_json())
    assert roundtrip["data"]["$frame"]["rows"] == 2

    # 3. Validate relationships and constrain join cardinality before expansion.
    customers = okl.DataFrame({"customer": ["a", "b"], "region": ["north", "south"]}, device="cpu")
    unique = incoming.custom.validate_unique("id")
    foreign = incoming.custom.validate_foreign_keys(customers, "customer")
    required = incoming.custom.validate_required_when("amount", incoming["id"] > 5)
    joined = cleaned["data"].custom.checked_merge(customers, "customer", how="left", validate="many_to_one")

    # 4–5. Record executions and inspect actual CPU materialization policies.
    history = train.custom.history()
    history.run("winsorize", columns="amount", bounds={"amount": [0, 35]})
    history.run("validate_unique", keys="id")
    history.report().to_json(output / "history.json")
    inspection = restored.explain()

    # 6. The existing disk dataset supplies read-only batches; examples are capped.
    source = output / "incoming.csv"
    source.write_text("id,amount\n5,\n6,1000\n", encoding="utf-8")
    schema = {"id": "int64", "amount": "float64"}
    with okl.DiskDataset(output / "incoming.sqlite") as disk:
        disk.import_csv(source, "incoming", schema)
        profile = disk.custom.profile("SELECT id, amount FROM incoming ORDER BY id", schema, batch_size=1)
        validation = disk.custom.validate_contract("SELECT id, amount FROM incoming ORDER BY id", schema,
                        {"amount": {"max": 50, "max_missing_rate": .1}}, batch_size=1, max_failures=2)

    # 7. Monitoring stores summaries, not raw training rows, and uses explicit limits.
    monitor = train.custom.fit_monitor(["amount", "label"], bins=4)
    monitor.save(output / "baseline.json")
    monitored = BaselineMonitor.load(output / "baseline.json").compare(incoming,
                         {"amount": {"drift": .2, "missing_rate_increase": .1}})
    monitored.to_json(output / "monitoring_report.json")

    # 8. State IID assumptions; a paired comparison resamples aligned pairs.
    outcomes = okl.DataFrame({"converted": [True, False, True, True]}, device="cpu")
    proportion = outcomes.custom.proportion_interval("converted")
    mean = train.custom.mean_interval("amount", resamples=100, seed=42)
    difference = train.custom.mean_difference_interval(train, "amount", paired=True, resamples=100, seed=42)
    assert difference["interval"] == [0, 0]
    return {"pipeline": restored, "cleaned": cleaned, "summary": summary,
            "unique": unique, "foreign": foreign, "required": required, "joined": joined,
            "history": history.explain(), "inspection": inspection,
            "disk_profile": profile, "disk_validation": validation,
            "monitoring": monitored, "proportion": proportion, "mean": mean, "difference": difference}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if arguments.output is None:
        with tempfile.TemporaryDirectory(prefix="openkl-audited-example-") as temporary:
            results = run_examples(temporary)
    else:
        results = run_examples(arguments.output)
    print("Completed the eight capability groups on small CPU datasets.")
    print("Cleaned amounts:", results["cleaned"]["data"]["amount"].to_list())
    print("Monitoring passed:", results["monitoring"]["passed"])
    print("Disk validation failures:", results["disk_validation"]["failure_count"])

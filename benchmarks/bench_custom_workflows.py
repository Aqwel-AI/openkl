"""Reproducible CPU workflow benchmarks, including selected pandas equivalents.

Run from the repository: PYTHONPATH=python python benchmarks/bench_custom_workflows.py
Generation/import/fitting for transform-only cases happens outside timing.
File export timings include buffered writes, not durable fsync. No RSS claim.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import openkl as okl
from openkl.analytics.custom import CleaningPipeline, BaselineMonitor, WorkflowReport
from openkl.analytics.custom.reports import encode


@dataclass
class Case:
    name: str
    call: object
    rows: int
    scope: str = "Full operation, including result/report materialization"
    verify: object = None


def fixtures(n, seed, folder):
    rng = np.random.default_rng(seed)
    ids = np.arange(n, dtype=np.int64)
    group_count = min(50, max(1, n // 3))
    group = np.asarray([f"g{i % group_count}" for i in range(n)])
    event = np.asarray([("view", "cart", "buy")[(i // group_count) % 3] for i in range(n)])
    base = rng.normal(10, 2, n)
    base[::37] = np.nan
    current = base.copy()
    current[1::101] += 5
    y = base * 2 + rng.normal(0,.05, n)
    raw = {"id": ids, "group": group, "time": ids * 2, "x": current, "y": y,
           "event": event, "flag": ids % 2}
    reference = dict(raw, x=base.copy())
    df, ref = okl.DataFrame(raw, device="cpu"), okl.DataFrame(reference, device="cpu")
    text_raw = {"label": np.asarray([f" Label {i % 20} " for i in range(n)]),
                "number": np.asarray(["bad" if i % 101 == 0 else "1,234.50" for i in range(n)])}
    text = okl.DataFrame(text_raw, device="cpu")
    lookup_raw = {"group": np.asarray([f"g{i}" for i in range(group_count)]),
                  "limit": np.arange(group_count, dtype=np.int64)}
    lookup = okl.DataFrame(lookup_raw, device="cpu")
    interval_n = min(n, 1000)
    starts = np.arange(interval_n, dtype=np.int64) * 3
    intervals = okl.DataFrame({"start": starts, "end": starts + 4}, device="cpu")
    windows = okl.DataFrame({"start": starts + 1, "end": starts + 2}, device="cpu")
    training = okl.DataFrame({"group": group, "x": current,
                             "label": text_raw["label"], "number": text_raw["number"]}, device="cpu")
    steps = [{"operation": "normalize_text", "columns": "label", "case": "casefold"},
             {"operation": "parse_numeric", "columns": "number", "thousands": ","},
             {"operation": "rare_categories", "columns": "label", "min_count": 2},
             {"operation": "fill_by_group", "columns": "x", "by": "group", "fallback": 0},
             {"operation": "winsorize", "columns": "x", "quantiles": [.01,.99]}]
    pipeline = training.custom.pipeline(steps)
    monitor = ref.custom.fit_monitor(["x", "event"], bins=10)
    contract = df.custom.infer_contract()
    report = df.custom.report({"data": df, "profile": df.custom.profile_data(), "changes": []}, name="benchmark")
    history = df.custom.history()
    history.run("winsorize", columns="x", bounds={"x": [5, 15]})
    history.run("profile_data", columns="x")
    pipeline_path, monitor_path = folder / "pipeline.json", folder / "monitor.json"
    pipeline.save(pipeline_path)
    monitor.save(monitor_path)
    ci_n = min(n, 10000)
    ci = okl.DataFrame({"x": current[:ci_n], "flag": raw["flag"][:ci_n]}, device="cpu")
    ci_other = okl.DataFrame({"x": base[:ci_n]}, device="cpu")
    # One disk database per workload. Ingestion is outside timed operations.
    import csv
    csv_path = folder / "input.csv"
    schema = {"id": "int64", "group": "string", "time": "int64", "x": "float64",
              "y": "float64", "event": "string", "flag": "int64"}
    with csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(schema)
        for row in zip(*(raw[name].tolist() for name in schema)):
            writer.writerow([None if isinstance(v, float) and math.isnan(v) else v for v in row])
    dataset = okl.DiskDataset(folder / "data.sqlite")
    dataset.import_csv(csv_path, "data", schema)
    return locals()


def original_cases(f):
    d, r, t, n = f["df"], f["ref"], f["text"], f["n"]
    cases = []
    def add(name, call, rows=n, scope=None, verify=None):
        cases.append(Case(name, call, rows, scope or "Full operation, including result/report materialization", verify))
    add("profile_data", lambda: d.custom.profile_data())
    add("validate_rules", lambda: d.custom.validate_rules({"positive": d["x"] > 0}))
    add("infer_contract", lambda: d.custom.infer_contract())
    add("validate_contract", lambda: d.custom.validate_contract(f["contract"]))
    add("missing_patterns", lambda: d.custom.missing_patterns(["x", "y"]))
    add("duplicate_groups", lambda: d.custom.duplicate_groups("group"))
    add("normalize_text", lambda: t.custom.normalize_text("label", case="casefold"))
    add("parse_numeric", lambda: t.custom.parse_numeric("number", thousands=","))
    add("resolve_duplicates", lambda: d.custom.resolve_duplicates("group", priority="time"))
    add("rare_categories", lambda: d.custom.rare_categories("event", min_count=2))
    add("winsorize", lambda: d.custom.winsorize("x", bounds={"x": [5, 15]}))
    add("fill_by_group", lambda: d.custom.fill_by_group("x", "group", fallback=0))
    add("session_summary", lambda: d.custom.session_summary("group", "time", values="x"))
    add("event_gaps", lambda: d.custom.event_gaps("time", by="group"))
    add("funnel_report", lambda: d.custom.funnel_report("event", "time", ["view", "cart", "buy"], "group"))
    add("cohort_retention", lambda: d.custom.cohort_retention("group", "time", 1000, max_periods=12))
    add("interval_join", lambda: f["intervals"].custom.interval_join(f["windows"]), f["interval_n"],
        "Each side capped at 1000 intervals; output overlap positions and durations")
    add("interval_coverage", lambda: f["intervals"].custom.interval_coverage("start", "end"), f["interval_n"])
    add("categorical_drift", lambda: d.custom.categorical_drift(r, "event"))
    add("missingness_drift", lambda: d.custom.missingness_drift(r, ["x", "y"]))
    add("schema_diff", lambda: d.custom.schema_diff(r), scope="Metadata only; no data scan")
    add("compare_rows", lambda: d.custom.compare_rows(r, "id", columns="x"))
    add("reconcile_totals", lambda: d.custom.reconcile_totals(r, "group", "x", atol=.01))
    add("change_points", lambda: d.custom.change_points("y", threshold=5, min_segment=5),
        scope="Null positions replaced with 20 outside timing; finite numeric CUSUM", verify=None)
    # CUSUM explicitly rejects nulls; its own finite input is prepared outside timing.
    finite_timeline = okl.DataFrame({"y": np.nan_to_num(f["y"], nan=20)}, device="cpu")
    cases[-1].call = lambda: finite_timeline.custom.change_points("y", threshold=5, min_segment=5)
    add("leakage_report", lambda: d.custom.leakage_report(r, entity="group", on="time", max_examples=20))
    add("group_split", lambda: d.custom.group_split("group", fractions=(.7,.2,.1), seed=2026))
    add("time_split", lambda: d.custom.time_split("time", [n, int(n * 1.6)]))
    label_frame = okl.DataFrame(dict(f["raw"], label_end=f["ids"] * 2 + 5), device="cpu")
    add("purged_time_split", lambda: label_frame.custom.purged_time_split("time", "label_end", [n, int(n * 1.6)], embargo=5))
    add("sample_by_hash", lambda: d.custom.sample_by_hash("group", fraction=.3, seed=2026))
    add("feature_health", lambda: d.custom.feature_health(["id", "x", "y", "event"]))
    add("sessionize", lambda: d.sessionize("time", gap=150, by="group"))
    add("drift_report", lambda: d.drift_report(r, ["x", "y"]))
    add("outlier_scores", lambda: d.outlier_scores(["x", "y"]))
    return cases


def reference_cases(f):
    """Selected result-equivalent pandas wrappers; input construction is not timed."""
    try:
        import pandas as pd
    except ImportError:
        return [], "pandas is unavailable; equivalent comparison cases skipped"
    a, b = pd.DataFrame(f["raw"]), pd.DataFrame(f["reference"])
    text, lookup = pd.DataFrame(f["text_raw"]), pd.DataFrame(f["lookup_raw"])
    dtypes = {name: str(dtype) for name, dtype in f["df"].dtypes.items()}
    def profile():
        result = {}
        for name in a.columns:
            s = a[name]
            present = s.dropna()
            distinct = int(present.nunique())
            info = {"dtype": dtypes[name], "count": len(s), "missing_count": int(s.isna().sum()),
                    "missing_rate": float(s.isna().sum() / len(s)), "distinct_count": distinct,
                    "constant": bool(len(present)) and distinct == 1}
            if s.dtype.kind in "iuf":
                finite = present[np.isfinite(present)]
                info.update(min=finite.min() if len(finite) else None, max=finite.max() if len(finite) else None,
                            nonfinite_count=int((~np.isfinite(present)).sum()))
            result[name] = info
        return result
    pattern = r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    def parse():
        raw = text["number"]
        stripped = raw.str.strip()
        valid = stripped.str.fullmatch(pattern, na=False)
        values = pd.to_numeric(stripped.where(valid).str.replace(",", "", regex=False), errors="coerce").astype("float64")
        values = values.where(np.isfinite(values))
        output = text.copy(deep=True)
        output["number"] = values
        old_values, new_values = raw.tolist(), values.tolist()
        failures = [{"row": row, "column": "number", "value": value, "reason": "invalid_numeric"}
                    for row, (value, parsed) in enumerate(zip(old_values, new_values))
                    if value is not None and math.isnan(parsed)]
        changes = [{"row": row, "column": "number", "before": old,
                    "after": None if math.isnan(new) else float(new)}
                   for row, (old, new) in enumerate(zip(old_values, new_values))
                   if old != (None if math.isnan(new) else new)]
        return {"data": output, "changes": changes, "failures": failures,
                "parameters": {"decimal": ".", "thousands": ",", "errors": "coerce"}}
    def checked_join():
        left_counts, right_counts = a["group"].value_counts(), lookup["group"].value_counts()
        unmatched_left = np.flatnonzero(~a["group"].isin(right_counts.index)).tolist()
        unmatched_right = np.flatnonzero(~lookup["group"].isin(left_counts.index)).tolist()
        if (right_counts > 1).any():
            raise ValueError("Right keys violate join cardinality")
        expected = int(left_counts.mul(right_counts, fill_value=0).sum()) + len(unmatched_left)
        if expected > 1000000:
            raise ValueError("Join exceeds max_rows")
        joined = a.assign(_leftpos=np.arange(len(a))).merge(
            lookup.assign(_rightpos=np.arange(len(lookup))), on="group", how="left", validate="many_to_one", sort=False)
        lpos = joined.pop("_leftpos").to_numpy(dtype=np.int64)
        rpos = joined.pop("_rightpos").fillna(-1).to_numpy(dtype=np.int64)
        return {"data": joined, "rows": expected, "unmatched_left": unmatched_left, "unmatched_right": unmatched_right,
                "left_positions": lpos, "right_positions": rpos,
                "parameters": {"on": ["group"], "how": "left", "validate": "many_to_one"}}
    def compare():
        merged = a[["id", "x"]].assign(current_row=np.arange(len(a))).merge(
            b[["id", "x"]].assign(reference_row=np.arange(len(b))), on="id", how="outer",
            validate="one_to_one", indicator=True, suffixes=("_current", "_reference"), sort=False)
        current_only, reference_only = merged["_merge"] == "left_only", merged["_merge"] == "right_only"
        matched = merged["_merge"] == "both"
        equal = (merged["x_current"] == merged["x_reference"]) | (merged["x_current"].isna() & merged["x_reference"].isna())
        changed = []
        for key, cr, rr, before, after in merged.loc[matched & ~equal, ["id", "current_row", "reference_row", "x_reference", "x_current"]].itertuples(index=False, name=None):
            changed.append({"key": (int(key),), "current_row": int(cr), "reference_row": int(rr), "column": "x",
                            "before": None if pd.isna(before) else float(before), "after": None if pd.isna(after) else float(after)})
        return {"inserted": [{"key": (int(key),), "row": int(row)} for key, row in
                             merged.loc[current_only, ["id", "current_row"]].itertuples(index=False, name=None)],
                "deleted": [{"key": (int(key),), "row": int(row)} for key, row in
                            merged.loc[reference_only, ["id", "reference_row"]].itertuples(index=False, name=None)],
                "changed": changed, "unchanged_count": int((matched & equal).sum())}
    pairs = [("profile_data", profile, lambda: f["df"].custom.profile_data()),
             ("parse_numeric", parse, lambda: f["text"].custom.parse_numeric("number", thousands=",")),
             ("checked_merge", checked_join, lambda: f["df"].custom.checked_merge(f["lookup"], "group", how="left")),
             ("compare_rows", compare, lambda: f["df"].custom.compare_rows(f["ref"], "id", columns="x"))]
    def equivalent(left, right):
        left, right = dict(left), dict(right)
        if "data" in left:
            native, pandas = left.pop("data"), right.pop("data")
            assert native.columns == list(pandas.columns)
            for name in native.columns:
                actual, expected = native[name].to_numpy(), pandas[name].to_numpy()
                if actual.dtype.kind in "biuf":
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
                else:
                    np.testing.assert_array_equal(actual, expected)
        assert encode(left) == encode(right)
    cases = []
    for name, call, native in pairs:
        equivalent(native(), call())
        cases.append(Case("pandas." + name, call, f["n"],
                          "Equivalent full result/report wrapper; equality checked before timing; input conversion excluded"))
    return cases, None


def verify_result(case, value, f):
    """Cheap structural/invariant checks outside timing; exact references live in tests."""
    from collections.abc import Mapping
    if value is None:
        raise AssertionError(f"{case.name} returned None")
    if isinstance(value, Mapping) and "data" in value:
        data = value["data"]
        if isinstance(data, list):
            assert sum(len(part) for part in data) <= f["n"]
        elif hasattr(data, "shape"):
            assert data.shape[0] <= max(f["n"], 1)
    if case.name in {"validate_contract", "validate_foreign_keys", "validate_unique", "disk.validate_contract"}:
        assert value["passed"]
    if case.name == "checked_merge":
        assert value["rows"] == f["n"]
        assert not value["unmatched_left"] and not value["unmatched_right"]
    if case.name == "pipeline.transform":
        assert value["data"]["x"].null_count() == 0
    if case.name == "disk.profile":
        assert value["rows"] == f["n"]
    if case.name == "interval_join":
        assert len(value) >= f["interval_n"]
    if case.name.endswith("interval") and "interval" in value:
        assert value["interval"][0] <= value["interval"][1]
    if case.verify is not None:
        case.verify(value)


def measure(case, f, repeats, warmups):
    samples = []
    start = time.perf_counter()
    try:
        for _ in range(warmups):
            result = case.call()
            verify_result(case, result, f)
            del result
        gc.collect()
        for _ in range(repeats):
            before = time.perf_counter_ns()
            result = case.call()
            samples.append((time.perf_counter_ns() - before) / 1000000)
            del result
        # A final structural check is outside the timed region.
        verify_result(case, case.call(), f)
        return {"name": case.name, "workload_rows": f["n"], "effective_rows": case.rows,
                "median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)),
                "min_ms": min(samples), "samples_ms": samples, "status": "ok", "scope": case.scope}
    except Exception as error:
        return {"name": case.name, "workload_rows": f["n"], "effective_rows": case.rows,
                "status": "error", "error_type": type(error).__name__, "error": str(error), "scope": case.scope,
                "elapsed_ms": (time.perf_counter() - start) * 1000}


def environment():
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        cpu = platform.processor() or platform.machine()
    versions = {}
    for package in ("numpy", "pandas", "scipy", "polars"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
        # Some local distributions expose metadata with an empty Version field.
        # Prefer the actually imported runtime for libraries used in comparisons.
        if not versions[package] or package in {"numpy", "pandas"}:
            try:
                versions[package] = getattr(importlib.import_module(package), "__version__", "unknown")
            except ImportError:
                versions[package] = None
    build_dir = Path(os.environ.get("OPENKL_BUILD_DIR", Path(__file__).resolve().parents[1] / "build"))
    cache = build_dir / "CMakeCache.txt"
    match = re.search(r"^CMAKE_BUILD_TYPE:STRING=(.*)$", cache.read_text() if cache.exists() else "", re.MULTILINE)
    root = Path(__file__).resolve().parents[1]
    sources = sorted((root / "python/openkl/analytics/custom").glob("*.py"))
    sources += [root / path for path in ["python/bindings.cpp", "src/core/relational.cpp", "src/core/nulls.cpp",
                "src/core/cpu_engine.cpp", "src/core/table.cpp", "python/openkl/__init__.py", "python/openkl/core/dataframe.py",
                "python/openkl/core/series.py", "python/openkl/analytics/diagnostics.py", "python/openkl/storage/dataset.py",
                "python/openkl/storage/_dataset_worker.py", "benchmarks/bench_custom_workflows.py"]]
    fingerprints = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    fingerprint = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        head = "unknown"
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
            "executable": os.path.basename(sys.executable), "platform": platform.platform(), "cpu": cpu,
            "logical_cpu_count": os.cpu_count(), "package_versions": versions, "openkl": okl.__version__,
            "native_extension": os.path.basename(okl._openkl.__file__), "native_gather_fix_loaded": bool(getattr(okl._openkl, "_gather_preserves_nulls", False)),
            "cmake_build_type": match.group(1) if match else "unknown",
            "git_head": head, "source_tree_fingerprint": fingerprint, "source_files_sha256": fingerprints,
            "thread_environment": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def write_results(payload, output):
    import csv
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as target:
        fields = ["name", "workload_rows", "effective_rows", "status", "median_ms", "p95_ms", "scope", "error"]
        writer = csv.DictWriter(target, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["results"])


def write_report(payload, path):
    """Render all measurements and selected equivalent comparisons as reStructuredText."""
    import csv
    import io
    records = payload["results"]
    sizes = payload["configuration"]["sizes"]
    env = payload["environment"]
    success = sum(record["status"] == "ok" for record in records)
    lines = ["Local CPU workflow benchmarks", "==============================", "",
             f"Measured on {env['timestamp_utc']}. {success}/{len(records)} measurements completed successfully.", "",
             "Scope and method", "----------------", "",
             "This run covers the 30 original custom methods, three earlier diagnostics,",
             "the eight expansion capability groups (including persistence/inspection paths),",
             "native gather/filter/mask paths, and four result-equivalent pandas wrappers.", "",
             f"* Input sizes: {', '.join(map(str, sizes))} rows; seed={payload['configuration']['seed']}.",
             f"* One independent call per sample; {payload['configuration']['warmups']} warmup(s), {payload['configuration']['repeats']} timed repetitions.",
             "* Median and p95 wall-clock milliseconds; results are materialized before stopping the timer.",
             "* Generation, input conversion and initial disk ingestion are outside timings.",
             "* Disk timings include read-only query worker startup, SQL execution and exact batch diagnostics.",
             "* Interval inputs are capped at 1000 rows per side; bootstrap inputs at 10000 rows per group, with 100 resamples.",
             "* Artifact cases inspect/export precomputed state; source row count does not imply a new scan.",
             "* Persistence uses buffered writes without fsync. Filesystem caches are warm.",
             "* No GPU, process-memory, frequency-locking or cross-platform qualification is claimed.",
             f"* With {payload['configuration']['repeats']} repetitions, p95 is a sample percentile, not a production latency guarantee.", "",
             "Environment", "-----------", "",
             f"* Python: {env['python'].splitlines()[0]}.", f"* Platform: {env['platform']}.",
             f"* CPU identifier: {env['cpu']}; logical CPUs: {env['logical_cpu_count']}. The model name may be unavailable under the sandbox.",
             f"* Native build: {env['cmake_build_type']}; new null-preserving extension loaded: {env['native_gather_fix_loaded']}.",
             f"* OpenKL: {env['openkl']}; NumPy: {env['package_versions'].get('numpy')}; pandas: {env['package_versions'].get('pandas')}.",
             f"* Code fingerprint: ``{env['source_tree_fingerprint']}`` (per-file hashes in JSON).", "",
             "Selected pandas comparisons", "----------------------------", "",
             "Both implementations receive preconstructed inputs. The four wrappers produce",
             "equivalent data and report fields, checked before timing. These are specific",
             "workloads and baseline implementations, not a search over every possible pandas",
             "formulation or evidence of universal superiority.", ""]
    def table(headers, rows):
        target = io.StringIO()
        writer = csv.writer(target)
        writer.writerow(headers)
        writer.writerows(rows)
        return [".. csv-table::", " :header-rows: 1", "", *[" " + line for line in target.getvalue().splitlines()], ""]
    lookup = {(record["name"], record["workload_rows"]): record for record in records}
    comparisons = []
    for size in sizes:
        for name in ("profile_data", "parse_numeric", "checked_merge", "compare_rows"):
            native, pandas = lookup.get((name, size)), lookup.get(("pandas." + name, size))
            if native and pandas and native["status"] == pandas["status"] == "ok":
                a, b = native["median_ms"], pandas["median_ms"]
                comparisons.append([name, size, f"{a:.3f}", f"{b:.3f}",
                                    f"OpenKL {b / a:.2f}x" if a < b else f"pandas {a / b:.2f}x"])
    lines += table(["Operation", "Rows", "OpenKL median ms", "pandas median ms", "Lower median here"], comparisons)
    lines += ["Choosing a library", "------------------", "",
              "Read the measurements above directly: packaging audit/report workflows does not",
              "make them automatically faster. OpenKL's custom layer offers reusable fitted",
              "policies and integrated positional reports; much of it still materializes Python",
              "values and copies frames. Prefer a measured alternative when its supported",
              "operations fit the task and speed is the deciding factor. The interval candidate",
              "scan and multi-step copying are clear targets for future native optimization.", "",
              "Every measured case", "-------------------", "",
              "Effective rows may be smaller than the source workload. Full per-call samples,",
              "case-specific scope descriptions, versions and errors are available in the raw artifacts.", ""]
    rows = [[record["name"], record["workload_rows"], record["effective_rows"],
             f"{record['median_ms']:.3f}" if record["status"] == "ok" else "error",
             f"{record['p95_ms']:.3f}" if record["status"] == "ok" else "error", record["status"]]
            for record in records]
    lines += table(["Case", "Source rows", "Effective rows", "Median ms", "p95 ms", "Status"], rows)
    lines += ["Reproduce", "---------", "", ".. code-block:: sh", "",
              " cmake -S. -B build -DCMAKE_BUILD_TYPE=Release",
              " cmake --build build --target _openkl --parallel 4",
              " PYTHONPATH=python python benchmarks/bench_custom_workflows.py \\",
              " --sizes 1000 10000 --repeats 5 --warmups 1 --seed 2026 \\",
              " --output benchmarks/results/custom_workflows \\",
              " --report docs/workflow_benchmarks.rst", "",
              "Use the same Python ABI as the configured extension. This run used Python 3.12.", "",
              "`Raw JSON <../benchmarks/results/custom_workflows/results.json>`_ and",
              "`CSV table <../benchmarks/results/custom_workflows/results.csv>`_ retain all measurements.", ""]
    if payload["comparison_notes"]:
        lines += ["Comparison notes", "----------------", ""] + [str(note) for note in payload["comparison_notes"]] + [""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/custom_workflows"))
    parser.add_argument("--report", type=Path, help="Optional generated reStructuredText report path")
    args = parser.parse_args()
    if min(args.sizes) < 100 or len(set(args.sizes)) != len(args.sizes) or args.repeats < 2 or args.warmups < 1 or args.seed < 0:
        parser.error("Use distinct sizes >=100, repeats>=2, warmups>=1, seed>=0")
    payload = {"environment": environment(), "configuration": vars(args) | {"output": str(args.output), "report": str(args.report) if args.report else None},
               "notes": ["Wall-clock CPU timings; no memory or GPU measurements.",
                         "Data generation and initial ingestion are excluded. Disk cases include query worker startup.",
                         "Interval and uncertainty workloads are capped and report effective_rows.",
                         "Serialization/inspection cases operate on one precomputed artifact, not a full data scan.",
                         "p95 is a sample percentile of repeated calls, not a service-level latency guarantee.",
                         "Selected pandas wrappers are result-checked before timing; raw input conversions are excluded for both libraries."],
               "results": [], "comparison_notes": []}
    if not payload["environment"]["native_gather_fix_loaded"]:
        raise RuntimeError("Build the new native extension before benchmarking")
    for n in args.sizes:
        with tempfile.TemporaryDirectory(prefix="openkl-workflow-bench-") as temporary:
            folder = Path(temporary)
            f = fixtures(n, args.seed, folder)
            try:
                cases = original_cases(f) + expansion_cases(f, folder)
                public = {name for name in dir(type(f["df"].custom)) if not name.startswith("_")
                          and callable(getattr(type(f["df"].custom), name))}
                aliases = {"report": "report.create", "pipeline": "pipeline.factory", "history": "history.create", "fit_monitor": "monitor.factory"}
                assert {aliases.get(name, name) for name in public} <= {case.name for case in cases}
                try:
                    references, note = reference_cases(f)
                    cases.extend(references)
                    if note:
                        payload["comparison_notes"].append(note)
                except Exception as error:
                    payload["comparison_notes"].append(f"Reference equivalence failed at {n} rows: {type(error).__name__}: {error}")
                    payload["results"].append({"name": "reference_equivalence", "workload_rows": n,
                                               "effective_rows": n, "status": "error", "error": str(error)})
                for case in cases:
                    record = measure(case, f, args.repeats, args.warmups)
                    payload["results"].append(record)
                    value = f"{record['median_ms']:.3f} ms" if record["status"] == "ok" else f"ERROR: {record.get('error')}"
                    print(f"{n:>6} rows {case.name:<34} {value}", flush=True)
                    write_results(payload, args.output)
            finally:
                f["dataset"].close()
    write_results(payload, args.output)
    if args.report:
        write_report(payload, args.report)
    failures = [record for record in payload["results"] if record["status"] != "ok"]
    print(f"Completed {len(payload['results'])} measurements; {len(failures)} errors. Results: {args.output}", flush=True)
    return int(bool(failures))


def expansion_cases(f, folder):
    d, n, p, monitor, report, h = f["df"], f["n"], f["pipeline"], f["monitor"], f["report"], f["history"]
    snapshot = p.to_json()
    baseline = monitor.to_json()
    report_json = report.to_json()
    sql = 'SELECT id, "group", time, x, y, event, flag FROM data ORDER BY id'
    def history_run():
        return d.custom.history().run("winsorize", columns="x", bounds={"x": [5, 15]})
    items = [
        ("report.create", lambda: d.custom.report({"data": d, "profile": f["contract"]})),
        ("report.summary", report.summary), ("report.to_json", report.to_json),
        ("report.from_json", lambda: WorkflowReport.from_json(report_json)),
        ("report.to_html", report.to_html),
        ("report.save_json", lambda: report.to_json(folder / "report.json")),
        ("report.save_html", lambda: report.to_html(folder / "report.html")),
        ("pipeline.fit", lambda: CleaningPipeline(f["steps"]).fit(f["training"])),
        ("pipeline.factory", lambda: f["training"].custom.pipeline(f["steps"])),
        ("pipeline.transform", lambda: p.transform(f["training"])),
        ("pipeline.fit_transform", lambda: CleaningPipeline(f["steps"]).fit_transform(f["training"])),
        ("pipeline.explain", p.explain), ("pipeline.to_json", p.to_json),
        ("pipeline.from_json", lambda: CleaningPipeline.from_json(snapshot)),
        ("pipeline.save", lambda: p.save(f["pipeline_path"])),
        ("pipeline.load", lambda: CleaningPipeline.load(f["pipeline_path"])),
        ("validate_unique", lambda: d.custom.validate_unique("id")),
        ("validate_foreign_keys", lambda: d.custom.validate_foreign_keys(f["lookup"], "group")),
        ("validate_required_when", lambda: d.custom.validate_required_when("x", d["flag"] > 0)),
        ("checked_merge", lambda: d.custom.checked_merge(f["lookup"], "group", how="left", validate="many_to_one")),
        ("history.create", d.custom.history), ("history.run", history_run),
        ("history.explain", h.explain), ("history.report", h.report),
        ("monitor.fit", lambda: BaselineMonitor.fit(f["ref"], ["x", "event"], bins=10)),
        ("monitor.factory", lambda: f["ref"].custom.fit_monitor(["x", "event"], bins=10)),
        ("monitor.compare", lambda: monitor.compare(d, {"x": {"drift":.1, "missing_rate_increase":.05}})),
        ("monitor.describe", monitor.describe), ("monitor.to_json", monitor.to_json),
        ("monitor.from_json", lambda: BaselineMonitor.from_json(baseline)),
        ("monitor.save", lambda: monitor.save(f["monitor_path"])),
        ("monitor.load", lambda: BaselineMonitor.load(f["monitor_path"])),
        ("disk.profile", lambda: f["dataset"].custom.profile(sql, f["schema"], batch_size=4096)),
        ("disk.validate_contract", lambda: f["dataset"].custom.validate_contract(sql, f["schema"],
                 {"x": {"min": 0, "max_missing_rate":.1}}, batch_size=4096, max_failures=100)),
        ("proportion_interval", lambda: f["ci"].custom.proportion_interval("flag")),
        ("mean_interval", lambda: f["ci"].custom.mean_interval("x", resamples=100, seed=2026)),
        ("mean_difference_interval", lambda: f["ci"].custom.mean_difference_interval(f["ci_other"], "x", resamples=100, seed=2026)),
        ("mean_difference_interval.paired", lambda: f["ci"].custom.mean_difference_interval(f["ci_other"], "x", paired=True, resamples=100, seed=2026)),
        ("native.take_mixed", lambda: d.take(np.arange(n - 1, -1, -1))),
        ("native.take_numeric", lambda: okl._openkl.take(d["x"]._col, np.arange(n - 1, -1, -1, dtype=np.uint64))),
        ("native.filter_mixed", lambda: d[d["flag"] > 0]),
        ("native.set_null_mask", lambda: okl._openkl.set_null_mask(d["id"]._col, (d["flag"] > 0)._col)),
    ]
    cases = []
    for name, call in items:
        scope = "Full operation, including result/report materialization"
        rows = n
        if name.startswith("report.") or name.split(".")[-1] in {"explain", "to_json", "from_json", "save", "load", "describe", "report", "create"}:
            scope = "One metadata/state artifact; source frame row count shown; buffered writes without fsync where applicable"
        if name.startswith("disk."):
            scope = "End-to-end read-only query + worker startup + exact batch diagnostics; ingestion excluded"
        if name in {"mean_interval", "mean_difference_interval", "mean_difference_interval.paired", "proportion_interval"}:
            rows = f["ci_n"]
            scope = "Finite/binary sample, at most 10000 input rows per group; bootstrap uses 100 resamples"
        cases.append(Case(name, call, rows, scope))
    return cases


if __name__ == "__main__":
    raise SystemExit(main())

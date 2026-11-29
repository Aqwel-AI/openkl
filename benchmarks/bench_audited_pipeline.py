"""Benchmark equivalent CSV validation, filtering, joining and aggregation.

Run from the repo with PYTHONPATH=python. Each timed sample runs in a fresh
process. Peak RSS includes that process's runtime and loaded dependencies.
"""

import argparse
import csv
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np


def fixture(directory, rows, seed):
    rng = np.random.default_rng(seed)
    orders, customers = directory / "orders.csv", directory / "customers.csv"
    with orders.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["order_id", "customer", "status", "amount"])
        for offset in range(0, rows, 65_536):
            size = min(rows - offset, 65_536)
            keys = rng.integers(0, 1200, size)
            prices = rng.integers(-30, 10000, size)
            writer.writerows((i, int(key), "open" if i % 5 == 0 else "paid",
                              "" if (i + 1) % 97 == 0 else int(amount))
                             for i, key, amount in zip(range(offset, offset + size), keys, prices))
    with customers.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["customer", "region"])
        writer.writerows((key, f"region_{key % 25}") for key in range(1000))
    return orders, customers


def openkl_pipeline(orders, customers):
    import openkl as okl

    with okl.device("cpu"):
        start = perf_counter_ns()
        stages = {}
        stage = perf_counter_ns()
        left = okl.read_csv(orders, device="cpu")
        right = okl.read_csv(customers, device="cpu")
        stages["csv_read"] = perf_counter_ns() - stage
        # A missing amount passes the numeric bound and is ignored by sum.
        stage = perf_counter_ns()
        split = left.custom.split_contract({"amount": {"min": 0}})
        stages["contract_split"] = perf_counter_ns() - stage
        accepted = split["data"]
        stage = perf_counter_ns()
        paid = accepted[accepted["status"] == "paid"]
        stages["filter"] = perf_counter_ns() - stage
        stage = perf_counter_ns()
        joined = paid.custom.checked_merge(right, "customer", how="inner", max_rows=len(paid))
        stages["checked_join"] = perf_counter_ns() - stage
        stage = perf_counter_ns()
        data = joined["data"].groupby("region").agg({"amount": "sum"})
        stages["groupby"] = perf_counter_ns() - stage
        elapsed = perf_counter_ns() - start
        totals = sorted(zip(data["region"].to_list(), data["amount_sum"].to_list()))
        return elapsed, totals, split["rejected"]["order_id"].to_list(), joined["unmatched_left"], stages


def pandas_pipeline(orders, customers):
    import pandas as pd

    start = perf_counter_ns()
    stages = {}
    stage = perf_counter_ns()
    left = pd.read_csv(orders)
    right = pd.read_csv(customers)
    stages["csv_read"] = perf_counter_ns() - stage
    stage = perf_counter_ns()
    rejected = left.loc[left["amount"] < 0, "order_id"]
    paid = left.loc[~(left["amount"] < 0) & (left["status"] == "paid")].reset_index(drop=True)
    stages["contract_and_filter"] = perf_counter_ns() - stage
    stage = perf_counter_ns()
    joined = paid.merge(right, on="customer", how="left", validate="many_to_one", indicator=True)
    unmatched = joined.index[joined["_merge"] == "left_only"]
    stages["join"] = perf_counter_ns() - stage
    stage = perf_counter_ns()
    data = joined.loc[joined["_merge"] == "both"].groupby("region")["amount"].sum()
    stages["groupby"] = perf_counter_ns() - stage
    elapsed = perf_counter_ns() - start
    return elapsed, list(data.sort_index().items()), rejected.to_list(), unmatched.to_list(), stages


def _digest_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def worker(library, orders, customers):
    pipeline = {"openkl": openkl_pipeline, "pandas": pandas_pipeline}[library]
    elapsed, totals, rejected, unmatched, stages = pipeline(orders, customers)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        peak *= 1024
    result = {"totals": [[name, float(total)] for name, total in totals],
              "rejected": list(map(int, rejected)), "unmatched": list(map(int, unmatched))}
    encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    print(json.dumps({"runtime_ns": elapsed, "peak_rss_bytes": peak,
                      "result_sha256": sha256(encoded).hexdigest(), "stage_runtime_ns": stages}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", nargs="+", type=int, default=[100_000, 1_000_000, 10_000_000])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=12)
    p.add_argument("--output", type=Path, default=Path("audited_pipeline_results.json"))
    p.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(*args.worker)
        return
    if sys.platform not in {"darwin", "linux"}:
        p.error("The peak RSS comparison supports macOS and Linux")
    if args.repeats < 1 or any(rows < 1 for rows in args.rows):
        p.error("rows and repeats must be positive")

    versions = {}
    for name in ("numpy", "openkl", "pandas"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name == "numpy":
                versions[name] = np.__version__
            elif name == "openkl":
                import openkl
                versions[name] = openkl.__version__
            else:
                import pandas
                versions[name] = pandas.__version__
    payload = {"format_version": 1, "hardware": {"machine": platform.machine(),
                                                 "processor": platform.processor(),
                                                 "platform": platform.platform()},
               "software": {"python": platform.python_version(), **versions},
               "seed": args.seed, "repeats": args.repeats, "datasets": []}
    for rows in args.rows:
        with TemporaryDirectory(prefix="openkl-audited-bench-") as temp:
            orders, customers = fixture(Path(temp), rows, args.seed)
            cases = {}
            for library in ("openkl", "pandas"):
                command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                           library, str(orders), str(customers)]
                samples = [json.loads(subprocess.check_output(command, text=True))
                           for _ in range(args.repeats)]
                cases[library] = {"samples": samples,
                                  "median_runtime_ns": median(s["runtime_ns"] for s in samples),
                                  "median_peak_rss_bytes": median(s["peak_rss_bytes"] for s in samples)}
            hashes = {item["result_sha256"] for case in cases.values() for item in case["samples"]}
            if len(hashes) != 1:
                raise SystemExit(f"OpenKL and pandas results differ at {rows:,} rows")
            payload["datasets"].append({"rows": rows, "orders_sha256": _digest_file(orders),
                                        "customers_sha256": _digest_file(customers), "cases": cases,
                                        "checked_outputs": ["totals", "rejected orders", "unmatched paid rows"]})
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Verified results match: {args.output}")


if __name__ == "__main__":
    main()

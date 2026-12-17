"""Load, validate, join and explain revenue changes; export a browsable audit.

Run: PYTHONPATH=python python examples/15_revenue_audit_showcase.py --output /tmp/revenue-audit
Dependencies: openkl, pandas (independent result verification).
"""

from html import escape
from pathlib import Path

import numpy as np
import openkl as okl


def run_showcase(output_dir):
    import pandas as pd
    root = Path(__file__).resolve().parent / "data"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    validations, traces, inputs = {}, {}, {}
    with okl.device("cpu"), okl.profile() as session:
        for snapshot in ("before", "after"):
            with session.stage(f"{snapshot}: load CSV"):
                orders = okl.read_csv(str(root / f"revenue_{snapshot}.csv"))
                customers = okl.read_csv(str(root / f"revenue_customers_{snapshot}.csv"))
                inputs[snapshot] = (orders, customers)
            with session.stage(f"{snapshot}: validate"):
                validations[snapshot] = orders.custom.split_contract({"amount": {"min": 0}})
                accepted = validations[snapshot]["data"]
            with session.stage(f"{snapshot}: trace paid revenue"):
                traces[snapshot] = accepted.custom.trace_grouped_sum(
                    customers, row_key="order_id", right_key="customer", on="customer",
                    by="region", value="amount", predicate=lambda df: df["status"] == "paid")
        with session.stage("compare source evidence"):
            comparison = traces["before"]["data"].custom.compare_traces(traces["before"], traces["after"])

    # Verify complete totals independently, including validation and join cardinality.
    for snapshot, (orders, customers) in inputs.items():
        expected = (orders.to_pandas().query("amount >= 0 and status == 'paid'")
                    .merge(customers.to_pandas(), on="customer", validate="many_to_one")
                    .groupby("region").amount.sum().sort_index())
        actual = traces[snapshot]["data"].to_pandas().set_index("region").amount_sum.sort_index()
        assert list(actual.index) == list(expected.index)
        np.testing.assert_allclose(actual, expected)
        validations[snapshot].to_json(output / f"{snapshot}-validation.json")
        validations[snapshot]["rejected"].to_csv(str(output / f"{snapshot}-rejected.csv"))
        traces[snapshot]["data"].to_csv(str(output / f"{snapshot}-totals.csv"))
        traces[snapshot].to_json(output / f"{snapshot}-trace.json")

    comparison.to_html(output / "changes.html")
    comparison.to_json(output / "changes.json")
    execution = session.execution_report()
    execution.to_json(output / "execution.json")
    execution.to_html(output / "execution.html")
    # A query report adds operator row counts and output buffer measurements.
    query = inputs["after"][0].lazy().filter(okl.col("amount") >= 0).groupby("customer").agg({"amount": "sum"})
    query_report = query.analyze(device="cpu")
    query_report.to_json(output / "query.json")
    query_report.to_html(output / "query.html")
    changes = "".join(f"<tr><td>{escape(str(row['group'][0]))}</td><td>{row['before'] or 0:g}</td>"
                      f"<td>{row['after'] or 0:g}</td><td>{row['delta']:+g}</td></tr>"
                      for row in comparison["groups"])
    (output / "index.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenKL revenue audit</title>
<style>body{font:17px/1.6 system-ui;max-width:850px;margin:60px auto;padding:0 24px;color:#193329;background:#f6f8f5}
h1{font-size:42px;line-height:1.1}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:12px;border-bottom:1px solid #ddd}a{color:#146248}li{margin:12px 0}</style>
<h1>Why did revenue change?</h1><p>Two sales snapshots, checked from CSV to source-row evidence.</p>
<p>Both snapshots exclude the negative order. East loses 80: order 2 becomes unpaid (50),
and order 3 loses its customer match (30). North gains 9 when order 4 is paid and gains a customer match.
West stays at 100.</p><table><tr><th>Region</th><th>Before</th><th>After</th><th>Change</th></tr>""" + changes + """</table>
<p>Both snapshots were independently checked against pandas.</p><ol>
<li><a href="before-validation.json">Before validation</a> · <a href="after-validation.json">After validation</a>
· <a href="before-rejected.csv">Rejected orders before</a> · <a href="after-rejected.csv">Rejected orders after</a></li>
<li><a href="before-totals.csv">Before totals</a> · <a href="after-totals.csv">After totals</a></li>
<li><a href="changes.html">Explore changes and source rows</a> · <a href="changes.json">Download change evidence</a></li>
<li><a href="execution.html">Workflow timings and recorded devices</a> · <a href="execution.json">JSON</a></li>
<li><a href="query.html">Per-operator query report</a> · <a href="query.json">JSON</a></li></ol>
<p>Unknown device or memory measurements stay unknown. Output sizes are not peak memory.</p></html>""", encoding="utf-8")
    return comparison, execution


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="revenue-audit", help="Directory for CSV, JSON and HTML artifacts")
    args = parser.parse_args()
    run_showcase(args.output)
    print(f"Audit written to {Path(args.output).resolve() / 'index.html'}")

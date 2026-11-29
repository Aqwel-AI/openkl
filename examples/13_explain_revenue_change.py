"""Explain changes in sales totals and verify both snapshots against pandas."""

import numpy as np
import openkl as okl


def run_example():
    import pandas as pd

    orders = {"order_id": [1, 2, 3, 4, 5], "customer": [10, 11, 12, 13, 10],
              "amount": [100.0, 50.0, 30.0, 9.0, -20.0]}
    before = {**orders, "status": ["paid", "paid", "paid", "open", "paid"]}
    after = {**orders, "status": ["paid", "open", "paid", "paid", "paid"]}
    old_customers = {"customer": [10, 11, 12], "region": ["west", "east", "east"]}
    new_customers = {"customer": [10, 11, 13], "region": ["west", "east", "north"]}

    def trace(raw, customers):
        orders = okl.DataFrame(raw)
        accepted = orders.custom.split_contract({"amount": {"min": 0}})["data"]
        return accepted.custom.trace_grouped_sum(
            okl.DataFrame(customers), row_key="order_id", right_key="customer",
            on="customer", by="region", value="amount",
            predicate=lambda frame: frame["status"] == "paid",
        )

    with okl.device("cpu"), okl.profile() as profile:
        with profile.stage("before"):
            old = trace(before, old_customers)
        with profile.stage("after"):
            new = trace(after, new_customers)
        with profile.stage("compare"):
            report = old["data"].custom.compare_traces(old, new)

    for raw, customers, result in ((before, old_customers, old), (after, new_customers, new)):
        expected = (pd.DataFrame(raw).query("amount >= 0 and status == 'paid'")
                    .merge(pd.DataFrame(customers), on="customer", validate="many_to_one")
                    .groupby("region").amount.sum().sort_index())
        actual = result["data"].to_pandas().set_index("region")["amount_sum"].sort_index()
        assert list(actual.index) == list(expected.index)
        np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy())

    return report, profile.workflow_report()


def compare_devices():
    """Measure upload, arithmetic and readback together on available devices."""
    from statistics import median

    values = np.arange(1_000_000, dtype=np.float32)
    devices = ["cpu"] + (["metal"] if okl.is_metal_available() else [])
    for device in devices:
        timings = []
        for _ in range(6):
            with okl.device(device), okl.profile() as profile:
                with profile.stage("upload, add, read back"):
                    array = okl.array(values, device=device)
                    result = (array + array).to_numpy()
            np.testing.assert_array_equal(result, values * 2)
            timings.append(profile.workflow_report()["stages"][0]["wall_ns"])
        events = profile.workflow_report()["stages"][0]["events"]
        actual = ", ".join(sorted({event["device"] for event in events}))
        print(f"{device}: {median(timings[1:]) / 1e6:.2f} ms median, devices: {actual or 'unrecorded'}")
        for event in events:
            if event["fallback_reason"]:
                print(f"  {event['op_name']}: {event['fallback_reason']}")
    if "metal" not in devices:
        print("Metal unavailable on this build or machine.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-devices", action="store_true")
    args = parser.parse_args()
    report, profile = run_example()
    for group in report["groups"]:
        print(f"{group['group'][0]}: {group['before']} -> {group['after']} (delta {group['delta']:+g})")
    for change in report["changed_rows"]:
        print(change)
    for stage in profile["stages"]:
        devices = ", ".join(sorted({event["device"] for event in stage["events"]}))
        print(f"{stage['name']}: {stage['wall_ns'] / 1e6:.2f} ms, devices: {devices or 'unrecorded'}")
    if args.compare_devices:
        compare_devices()

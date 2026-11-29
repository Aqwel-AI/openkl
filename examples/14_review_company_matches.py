"""Review fuzzy company matches, apply approvals and explain their impact."""

from pathlib import Path
from tempfile import TemporaryDirectory

import openkl as okl


def run_example(output):
    output = Path(output)
    orders = okl.DataFrame({"order_id": [1, 2, 3], "buyer": ["ACME Ltd.", "North Supply", "Unknown"],
                            "country": ["US", "GB", "US"], "amount": [120, 80, 10]})
    customers = okl.DataFrame({"customer_id": [10, 20, 30],
                               "name": ["Acme Limited", "North Supply", "Acme Limited"],
                               "country": ["US", "GB", "GB"], "region": ["west", "north", "south"]})

    review = orders.custom.fuzzy_join_review(
        customers, left_id="order_id", right_id="customer_id",
        left_on="buyer", right_on="name", block_by="country", aliases={"ltd": "limited"},
    )
    path = output / "approved_matches.json"
    # Explicit decisions for the known example rows. Do not auto-approve from scores.
    review.approve([((1,), (10,)), ((2,), (20,))]).save(path)
    approved = okl.ApprovedMatches.load(path).apply(orders, customers, right_columns=["customer_id"])

    before = orders.copy()
    before["customer_id"] = [0, 20, 0]
    after = orders.copy()
    after["customer_id"] = [int(customers["customer_id"].iloc[i]) if i >= 0 else 0
                            for i in approved["right_positions"]]
    # A zero customer ID is an unmatched sentinel in this fixture.
    options = {"row_key": "order_id", "right_key": "customer_id", "on": "customer_id",
               "by": "region", "value": "amount", "predicate": [True, True, True]}
    dimension = customers[["customer_id", "region"]]
    old = before.custom.trace_grouped_sum(dimension, **options)
    new = after.custom.trace_grouped_sum(dimension, **options)
    audit = after.custom.compare_traces(old, new)
    audit.to_html(output / "match_audit.html")

    assert [item["status"] for item in review["rows"]] == ["suggested", "suggested", "unmatched"]
    assert approved["right_positions"].tolist() == [0, 1, -1]
    assert audit["groups"] == [{"group": ("west",), "before": None, "after": 120, "delta": 120}]
    return audit


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for the approval mapping and HTML report")
    args = parser.parse_args()
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        print(run_example(args.output)["groups"])
    else:
        with TemporaryDirectory() as directory:
            print(run_example(directory)["groups"])

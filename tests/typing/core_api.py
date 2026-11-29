"""Static type smoke fixture for the documented core public API."""

import openkl as okl
import numpy as np

sales: okl.DataFrame = okl.DataFrame({"amount": [2, 5]})
with okl.device("cpu"):
    totals: okl.DataFrame = okl.sql(
        "SELECT SUM(amount) AS total FROM sales", sales=sales
    )

orders: okl.DataFrame = okl.DataFrame(
    {"customer": ["A", "A", "B"], "status": ["paid", "open", "paid"], "amount": [5, 10, 7]}
)
paid: okl.DataFrame = orders[orders["status"] == "paid"]
grouped: okl.DataFrame = paid.groupby("customer").agg({"amount": "sum"})
sorted_totals: okl.DataFrame = grouped.sort_values("amount_sum", ascending=False)
positions: np.ndarray = sorted_totals.argsort("amount_sum")
amounts: okl.Series = sorted_totals["amount_sum"]
array: np.ndarray = amounts.to_numpy()
values: list[object] = amounts.to_list()

backend: okl.BackendInfo = okl.backend_info()
hip_available: bool = okl.is_hip_available()

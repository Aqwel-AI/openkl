import pytest
import numpy as np
import openkl as okl


def test_spillable_groupby_single_key():
    n_rows = 2000
    categories = [f"cat_{i % 20}" for i in range(n_rows)]
    sales = [10.0 + (i % 7) for i in range(n_rows)]

    df = okl.DataFrame({
        "category": categories,
        "sales": sales
    })

    # max_in_memory_keys=5 forces radix partition spilling to disk
    res = df.groupby_spill(
        by="category",
        agg={"sales": ["sum", "count", "mean", "min", "max"]},
        max_in_memory_keys=5,
        num_radix_bits=4
    )

    assert len(res) == 20
    assert set(res.columns) == {"category", "sales_sum", "sales_count", "sales_mean", "sales_min", "sales_max"}

    # Verify each group has 100 entries
    counts = res["sales_count"].to_list()
    assert all(c == 100 for c in counts)

    # Verify mathematical accuracy of mean == sum / count
    sums = res["sales_sum"].to_numpy()
    means = res["sales_mean"].to_numpy()
    np.testing.assert_allclose(means, sums / 100.0, rtol=1e-5)


def test_spillable_groupby_multi_key():
    df = okl.DataFrame({
        "region": ["North", "South", "North", "South", "North", "South"],
        "dept": ["IT", "HR", "IT", "HR", "Sales", "Sales"],
        "revenue": [100.0, 200.0, 150.0, 250.0, 300.0, 350.0]
    })

    res = okl.groupby_spill(
        df,
        by=["region", "dept"],
        agg={"revenue": ["sum", "count"]},
        max_in_memory_keys=2,
        num_radix_bits=2
    )

    assert len(res) == 4
    assert set(res.columns) == {"region", "dept", "revenue_sum", "revenue_count"}


def test_spillable_groupby_empty():
    df = okl.DataFrame({
        "a": [],
        "b": []
    })

    res = df.groupby_spill(by="a", agg={"b": "sum"})
    assert len(res) == 0
    assert "b_sum" in res.columns

import pytest
import numpy as np
import openkl as okl

def test_asof_temporal_and_numeric_tolerance():
    trades = okl.DataFrame({
        "time": [1000, 1500, 2000, 2500, 3000],
        "ticker": ["AAPL", "AAPL", "MSFT", "AAPL", "MSFT"],
        "price": [150.0, 151.0, 300.0, 152.0, 305.0]
    })

    quotes = okl.DataFrame({
        "time": [900, 1400, 1500, 2400, 2950],
        "ticker": ["AAPL", "AAPL", "AAPL", "AAPL", "MSFT"],
        "bid": [149.0, 150.5, 151.0, 151.8, 304.5]
    })

    # Exact matches allowed
    res_exact = trades.join_asof(quotes, on="time", by="ticker", direction="backward", tolerance=200, allow_exact_matches=True)
    assert len(res_exact) == 5
    assert "bid" in res_exact.columns
    # Row 1 (time 1500, AAPL): quotes has exact match at 1500 with bid 151.0
    bids = res_exact["bid"].to_numpy()
    assert bids[1] == 151.0

    # Strict inequality (allow_exact_matches=False)
    res_strict = trades.join_asof(quotes, on="time", by="ticker", direction="backward", tolerance=200, allow_exact_matches=False)
    assert len(res_strict) == 5
    # Row 1 (time 1500, AAPL): exact 1500 is forbidden, previous is 1400 (diff 100 <= 200) with bid 150.5
    strict_bids = res_strict["bid"].to_numpy()
    assert strict_bids[1] == 150.5


def test_asof_multi_column_partition_by():
    left = okl.DataFrame({
        "time": [10, 20, 30],
        "symbol": ["A", "A", "B"],
        "exchange": ["US", "EU", "US"],
        "val": [1.0, 2.0, 3.0]
    })
    right = okl.DataFrame({
        "time": [8, 19, 28],
        "symbol": ["A", "A", "B"],
        "exchange": ["US", "EU", "US"],
        "quote": [100.0, 200.0, 300.0]
    })

    res = okl.join.join_asof(left, right, on="time", by=["symbol", "exchange"], direction="backward")
    assert len(res) == 3
    assert res["quote"].to_numpy().tolist() == [100.0, 200.0, 300.0]


def test_cross_join():
    colors = okl.DataFrame({"color": ["red", "green", "blue"]})
    sizes = okl.DataFrame({"size": ["S", "M"]})

    # Via okl.join.cross_join
    cross1 = okl.join.cross_join(colors, sizes)
    assert len(cross1) == 6
    assert set(cross1.columns) == {"color", "size"}

    # Via df.merge(how="cross")
    cross2 = colors.merge(sizes, how="cross")
    assert len(cross2) == 6
    assert set(cross2.columns) == {"color", "size"}


def test_semi_and_anti_join():
    customers = okl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "name": ["Alice", "Bob", "Charlie", "David", "Eve"]
    })
    orders = okl.DataFrame({
        "id": [2, 4, 4, 6],
        "order_id": [101, 102, 103, 104]
    })

    # Semi join: customers who placed orders
    semi = customers.merge(orders, on="id", how="semi")
    assert len(semi) == 2
    assert semi["id"].to_numpy().tolist() == [2, 4]
    assert semi.columns == ["id", "name"]

    # Anti join: customers who did NOT place orders
    anti = customers.merge(orders, on="id", how="anti")
    assert len(anti) == 3
    assert anti["id"].to_numpy().tolist() == [1, 3, 5]
    assert anti.columns == ["id", "name"]


@pytest.mark.parametrize("how", ["inner", "left"])
def test_parallel_hash_join_matches_pandas_order_and_duplicates(how):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(72)
    left = okl.DataFrame({"key": rng.integers(0, 70_000, 300_000, dtype=np.int32),
                          "left_value": np.arange(300_000, dtype=np.int32)})
    right = okl.DataFrame({"key": rng.integers(0, 70_000, 100_000, dtype=np.int32),
                           "right_value": np.arange(100_000, dtype=np.int32)})
    actual = left.merge(right, on="key", how=how)
    expected = pd.DataFrame({"key": left["key"].to_numpy(), "left_value": left["left_value"].to_numpy()}).merge(
        pd.DataFrame({"key": right["key"].to_numpy(), "right_value": right["right_value"].to_numpy()}),
        on="key", how=how, sort=False)
    for name in expected.columns:
        got_values = actual[name].to_list()
        got_nulls = actual[name].is_null().to_list()
        expected_values = expected[name].to_list()
        assert len(got_values) == len(expected_values)
        for value, is_null, expected_value in zip(got_values, got_nulls, expected_values):
            if pd.isna(expected_value):
                assert is_null
            else:
                assert not is_null and value == expected_value


def test_sorted_merge_join():
    df1 = okl.DataFrame({
        "key": [10, 20, 30, 40, 50],
        "val1": [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    df2 = okl.DataFrame({
        "key": [20, 40, 60],
        "val2": [200.0, 400.0, 600.0]
    })

    # Inner sorted merge
    inner = df1.merge(df2, on="key", how="inner", strategy="sort_merge")
    assert len(inner) == 2
    assert inner["key"].to_numpy().tolist() == [20, 40]
    assert inner["val1"].to_numpy().tolist() == [2.0, 4.0]
    assert inner["val2"].to_numpy().tolist() == [200.0, 400.0]

    # Left sorted merge
    left = df1.merge(df2, on="key", how="left", strategy="sort_merge")
    assert len(left) == 5
    assert left["key"].to_numpy().tolist() == [10, 20, 30, 40, 50]

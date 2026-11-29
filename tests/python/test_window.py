import pytest
import numpy as np
import openkl as okl

def test_ewm_series():
    s = okl.Series([10.0, 20.0, 30.0, 40.0, 50.0], name="val")

    # EWM Mean
    ewm_m = s.ewm(alpha=0.5).mean()
    assert len(ewm_m) == 5
    arr = ewm_m.to_numpy()
    assert np.isclose(arr[0], 10.0)
    assert np.isclose(arr[1], 16.666666)
    assert np.isclose(arr[2], 24.285714)

    # EWM Span parameter conversion
    ewm_span = s.ewm(span=3).mean() # span=3 -> alpha = 2/(3+1) = 0.5
    assert np.allclose(ewm_span.to_numpy(), ewm_m.to_numpy())

    # EWM Variance & Std
    ewm_v = s.ewm(alpha=0.5).var()
    ewm_s = s.ewm(alpha=0.5).std()
    assert np.isnan(ewm_v.to_numpy()[0])
    assert np.isclose(np.sqrt(ewm_v.to_numpy()[1]), ewm_s.to_numpy()[1])


def test_ewm_dataframe():
    df = okl.DataFrame({
        "a": [10.0, 20.0, 30.0, 40.0],
        "b": [100.0, 200.0, 300.0, 400.0]
    })
    res_m = df.ewm(alpha=0.5).mean()
    assert set(res_m.columns) == {"a", "b"}
    assert len(res_m) == 4
    assert np.isclose(res_m["a"].to_numpy()[0], 10.0)
    assert np.isclose(res_m["b"].to_numpy()[0], 100.0)


def test_quantiles():
    s = okl.Series([10.0, 20.0, 30.0, 40.0, 50.0], name="v")

    # Scalar quantile
    assert np.isclose(s.quantile(0.0), 10.0)
    assert np.isclose(s.quantile(0.5), 30.0)
    assert np.isclose(s.quantile(1.0), 50.0)
    assert np.isclose(s.quantile(0.25), 20.0)

    # Multi quantile
    q_list = s.quantile([0.25, 0.75])
    assert isinstance(q_list, okl.Series)
    assert np.allclose(q_list.to_numpy(), [20.0, 40.0])

    # DataFrame quantile
    df = okl.DataFrame({
        "a": [10.0, 20.0, 30.0, 40.0, 50.0],
        "b": [1.0, 2.0, 3.0, 4.0, 5.0]
    })
    df_q = df.quantile(0.5)
    assert df_q["a"] == 30.0
    assert df_q["b"] == 3.0


def test_rolling_quantile():
    s = okl.Series([10.0, 20.0, 30.0, 40.0, 50.0], name="v")
    rq = s.rolling(window=3).quantile(0.5)
    assert len(rq) == 5
    arr = rq.to_numpy()
    assert np.isnan(arr[0]) and np.isnan(arr[1])
    assert arr[2] == 20.0
    assert arr[3] == 30.0
    assert arr[4] == 40.0

    # DataFrame rolling quantile
    df = okl.DataFrame({"x": [10.0, 20.0, 30.0, 40.0, 50.0]})
    df_rq = df.rolling(window=3).quantile(0.5)
    assert np.isnan(df_rq["x"].to_numpy()[0])
    assert df_rq["x"].to_numpy()[2] == 20.0


def test_cumulative_kernels():
    s = okl.Series([5, 3, 8, 2, 7], name="vals")

    cmin = s.cummin()
    assert cmin.to_numpy().tolist() == [5, 3, 3, 2, 2]

    cmax = s.cummax()
    assert cmax.to_numpy().tolist() == [5, 5, 8, 8, 8]

    cprod = s.cumprod()
    assert cprod.to_numpy().tolist() == [5, 15, 120, 240, 1680]

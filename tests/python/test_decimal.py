import pytest
import numpy as np
import openkl as kl
from openkl import Decimal, Decimal128, RoundingMode

def test_scalar_decimal_creation_and_properties():
    # From string
    d1 = Decimal("12345.67", precision=38, scale=2)
    assert d1.precision == 38
    assert d1.scale == 2
    assert d1.to_string() == "12345.67"
    assert pytest.approx(d1.to_double(), 1e-4) == 12345.67

    # Inferred scale from string
    d2 = Decimal("99.999")
    assert d2.scale == 3
    assert d2.to_string() == "99.999"

    # From int
    d3 = Decimal(500)
    assert d3.scale == 0
    assert d3.to_string() == "500"

    # From float
    d4 = Decimal(12.5, scale=2)
    assert d4.to_string() == "12.50"


def test_scalar_arithmetic_and_comparisons():
    a = Decimal("10.50", 38, 2)
    b = Decimal("2.25", 38, 2)

    # Addition
    sum_res = a + b
    assert sum_res.to_string() == "12.75"

    # Subtraction
    diff_res = a - b
    assert diff_res.to_string() == "8.25"

    # Multiplication
    prod_res = a * b
    assert prod_res.to_string() == "23.6250"

    # Division
    quot_res = a / Decimal("2.00", 38, 2)
    assert quot_res.to_string() == "5.25"

    # Comparisons
    assert a > b
    assert a >= b
    assert b < a
    assert b <= a
    assert a == Decimal("10.50", 38, 2)
    assert a != b


def test_bankers_rounding():
    # 2.5 with scale 0 -> 2 (even)
    r1 = Decimal("2.5").round(0, mode=RoundingMode.HalfEven)
    assert r1.to_string() == "2"

    # 3.5 with scale 0 -> 4 (even)
    r2 = Decimal("3.5").round(0, mode=RoundingMode.HalfEven)
    assert r2.to_string() == "4"

    # HalfUp mode
    r3 = Decimal("2.5").round(0, mode=RoundingMode.HalfUp)
    assert r3.to_string() == "3"

    # Truncate / Floor
    r4 = Decimal("3.9").round(0, mode=RoundingMode.Floor)
    assert r4.to_string() == "3"

    # Ceil
    r5 = Decimal("3.1").round(0, mode=RoundingMode.Ceil)
    assert r5.to_string() == "4"


def test_currency_formatting():
    d = Decimal("1234567.89", 38, 2)
    assert d.format_currency("$", decimals=2, grouping=True) == "$1,234,567.89"
    assert d.format_currency("€", decimals=2, grouping=True) == "€1,234,567.89"
    assert d.format_currency("¥", decimals=0, grouping=True) == "¥1,234,568"

    neg = Decimal("-42.50", 38, 2)
    assert neg.format_currency("$", decimals=2, grouping=True) == "-$42.50"


def test_series_decimal_construction():
    # Construction via dtype string
    s1 = kl.Series(["10.25", "20.50", "30.75"], dtype="decimal(38, 2)")
    assert s1.decimal.precision == 38
    assert s1.decimal.scale == 2
    assert s1.decimal.to_string().tolist() == ["10.25", "20.50", "30.75"]

    # Construction via list of Decimals
    dec_list = [Decimal("1.11"), Decimal("2.22"), Decimal("3.33")]
    s2 = kl.Series(dec_list)
    assert s2.decimal.scale == 2
    assert s2.decimal.to_string().tolist() == ["1.11", "2.22", "3.33"]


def test_series_decimal_arithmetic():
    s1 = kl.Series(["10.00", "20.00", "30.00"], dtype="decimal(38, 2)")
    s2 = kl.Series(["1.50", "2.50", "3.50"], dtype="decimal(38, 2)")

    # Vector addition
    s_add = s1 + s2
    assert s_add.decimal.to_string().tolist() == ["11.50", "22.50", "33.50"]

    # Vector subtraction
    s_sub = s1 - s2
    assert s_sub.decimal.to_string().tolist() == ["8.50", "17.50", "26.50"]

    # Scalar addition
    s_sc_add = s1 + "5.00"
    assert s_sc_add.decimal.to_string().tolist() == ["15.00", "25.00", "35.00"]

    # Scalar multiplication (integer preserves scale)
    s_mul = s1 * 2
    assert s_mul.decimal.to_string().tolist() == ["20.00", "40.00", "60.00"]

    # Scalar division
    s_div = s1 / 2
    assert s_div.decimal.to_string().tolist() == ["5.00", "10.00", "15.00"]


def test_series_decimal_comparisons():
    s = kl.Series(["10.00", "20.00", "30.00"], dtype="decimal(38, 2)")

    gt = s > "15.00"
    assert gt.tolist() == [False, True, True]

    le = s <= "20.00"
    assert le.tolist() == [True, True, False]

    eq = s == "20.00"
    assert eq.tolist() == [False, True, False]


def test_series_decimal_aggregations():
    s = kl.Series(["10.25", "20.50", "30.25"], dtype="decimal(38, 2)")

    tot = s.sum()
    assert isinstance(tot, Decimal)
    assert tot.to_string() == "61.00"

    mn = s.min()
    assert mn.to_string() == "10.25"

    mx = s.max()
    assert mx.to_string() == "30.25"

    avg = s.mean()
    assert avg.to_string() == "20.33"


def test_series_currency_formatting_and_rounding():
    s = kl.Series(["1234.567", "9876.543"], dtype="decimal(38, 3)")

    cur = s.decimal.format_currency(symbol="$", decimals=2, grouping=True)
    assert cur.tolist() == ["$1,234.57", "$9,876.54"]

    rounded = s.decimal.round(decimals=1, mode="half_even")
    assert rounded.decimal.to_string().tolist() == ["1234.6", "9876.5"]


def test_dataframe_with_decimal_column():
    df = kl.DataFrame({
        "account": ["A101", "B202", "C303"],
        "balance": kl.Series(["1500.50", "2300.75", "990.00"], dtype="decimal(38, 2)"),
        "active": [True, True, False]
    })

    assert "balance" in df.columns
    assert df["balance"].decimal.scale == 2
    assert df["balance"].sum().to_string() == "4791.25"

    # Filter DataFrame by decimal threshold
    rich = df.filter(df["balance"] > "2000.00")
    assert len(rich) == 1
    assert rich["account"].tolist() == ["B202"]


def test_pyarrow_and_polars_decimal_interop():
    import pyarrow as pa
    import polars as pl

    s = kl.Series(["42.50", "99.99", "1000.00"], dtype="decimal(38, 2)", name="amounts")

    # Roundtrip with PyArrow
    pa_arr = s.to_arrow()
    assert isinstance(pa_arr.type, pa.Decimal128Type)
    assert pa_arr.type.precision == 38
    assert pa_arr.type.scale == 2

    s_pa = kl.Series.from_arrow(pa_arr)
    assert s_pa.decimal.scale == 2
    assert s_pa.decimal.to_string().tolist() == ["42.50", "99.99", "1000.00"]

    # Roundtrip with Polars
    pl_s = pl.from_arrow(pa_arr)
    assert isinstance(pl_s.dtype, pl.Decimal)
    s_pl = kl.Series.from_arrow(pl_s.to_arrow())
    assert s_pl.decimal.to_string().tolist() == ["42.50", "99.99", "1000.00"]

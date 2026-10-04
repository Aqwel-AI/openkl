import pytest
import numpy as np
import openkl as okl


def test_multiindex_creation():
    tuples = [("US", "Tech"), ("US", "Finance"), ("EU", "Tech"), ("EU", "Finance")]
    mi = okl.MultiIndex.from_tuples(tuples, names=["region", "sector"])

    assert len(mi) == 4
    assert mi.nlevels == 2
    assert mi.names == ["region", "sector"]
    assert mi[0] == ("US", "Tech")
    assert mi.get_level_values(0) == ["US", "US", "EU", "EU"]
    assert mi.get_level_values("sector") == ["Tech", "Finance", "Tech", "Finance"]

    # from_arrays
    arrays = [["A", "A", "B", "B"], [1, 2, 1, 2]]
    mi2 = okl.MultiIndex.from_arrays(arrays, names=["letter", "number"])
    assert len(mi2) == 4
    assert mi2.to_tuples() == [("A", "1"), ("A", "2"), ("B", "1"), ("B", "2")]

    # from_product
    mi3 = okl.MultiIndex.from_product([["X", "Y"], [10, 20]], names=["var", "step"])
    assert len(mi3) == 4
    assert mi3.to_tuples() == [("X", "10"), ("X", "20"), ("Y", "10"), ("Y", "20")]


def test_dataframe_set_and_reset_index():
    df = okl.DataFrame({
        "country": ["USA", "USA", "FRA", "FRA"],
        "city": ["NYC", "LA", "PAR", "LYO"],
        "score": [90.0, 85.0, 88.0, 82.0]
    })

    df_indexed = df.set_index(["country", "city"])
    assert isinstance(df_indexed.index, okl.MultiIndex)
    assert len(df_indexed.index) == 4
    assert df_indexed.index.names == ["country", "city"]
    assert df_indexed.columns == ["score"]

    # Reset index
    df_reset = df_indexed.reset_index()
    assert len(df_reset) == 4
    assert set(df_reset.columns) == {"country", "city", "score"}


def test_dataframe_xs_cross_section():
    df = okl.DataFrame({
        "year": ["2022", "2022", "2023", "2023"],
        "quarter": ["Q1", "Q2", "Q1", "Q2"],
        "rev": [100.0, 110.0, 120.0, 130.0]
    })
    df_mi = df.set_index(["year", "quarter"])

    # Extract year 2022
    xs_2022 = df_mi.xs("2022", level="year")
    assert len(xs_2022) == 2
    assert xs_2022.columns == ["rev"]
    assert xs_2022["rev"].to_list() == [100.0, 110.0]
    assert xs_2022.index.names == ["quarter"]

    # Extract quarter Q1
    xs_q1 = df_mi.xs("Q1", level=1)
    assert len(xs_q1) == 2
    assert xs_q1["rev"].to_list() == [100.0, 120.0]
    assert xs_q1.index.names == ["year"]


def test_dataframe_unstack_and_stack():
    df = okl.DataFrame({
        "device": ["mobile", "mobile", "desktop", "desktop"],
        "os": ["iOS", "Android", "iOS", "Android"],
        "clicks": [50.0, 60.0, 70.0, 80.0]
    })
    df_mi = df.set_index(["device", "os"])

    # Unstack os
    unstacked = df_mi.unstack(level="os")
    assert len(unstacked) == 2
    assert "clicks_iOS" in unstacked.columns
    assert "clicks_Android" in unstacked.columns

    # Stack back
    stacked = unstacked.stack(columns=["clicks_iOS", "clicks_Android"])
    assert len(stacked) == 4
    assert "value" in stacked.columns

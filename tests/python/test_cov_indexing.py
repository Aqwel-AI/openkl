import pytest
import numpy as np
import openkl as okl

def test_iloc_series():
    s = okl.Series(np.array([10.0, 20.0, 30.0, 40.0]))
    assert s.iloc[0] == 10.0
    assert s.iloc[-1] == 40.0
    
    with pytest.raises(IndexError):
        _ = s.iloc[10]
        
    sliced = s.iloc[1:3]
    np.testing.assert_allclose(sliced.to_numpy(), [20.0, 30.0])
    
    selected = s.iloc[[0, 2]]
    np.testing.assert_allclose(selected.to_numpy(), [10.0, 30.0])
    
    with pytest.raises(IndexError):
        _ = s.iloc[[0, 100]]

    # Setitem
    s.iloc[0] = 99.0
    assert s.iloc[0] == 99.0

def test_iloc_dataframe():
    df = okl.DataFrame({
        "a": np.array([1, 2, 3]),
        "b": np.array([10.0, 20.0, 30.0]),
        "c": np.array([100, 200, 300])
    })
    # Scalar coordinate
    assert df.iloc[0, 1] == 10.0
    assert df.iloc[-1, -1] == 300
    
    with pytest.raises(IndexError):
        _ = df.iloc[5, 0]
    with pytest.raises(IndexError):
        _ = df.iloc[0, 5]
    with pytest.raises(IndexError):
        _ = df.iloc[(0, 1, 2)]

    # Slices
    sub_df = df.iloc[0:2, 1:]
    assert sub_df.shape == (2, 2)
    assert sub_df.columns == ["b", "c"]
    
    # List of indices
    sub_df2 = df.iloc[[0, 2], [0, 2]]
    assert sub_df2.shape == (2, 2)
    np.testing.assert_array_equal(sub_df2["a"].to_numpy(), [1, 3])
    
    # Single row access
    row = df.iloc[1]
    assert len(row) == 3
    
    # Setitem
    df.iloc[1, 1] = 55.0
    assert df.iloc[1, 1] == 55.0

def test_loc_dataframe_and_series():
    df = okl.DataFrame({
        "x": np.array([1.0, 2.0, 3.0, 4.0]),
        "y": np.array([10.0, 20.0, 30.0, 40.0])
    })
    
    # Mask indexing
    mask = df["x"] > 2.0
    filtered = df.loc[mask]
    assert len(filtered) == 2
    
    # List of bools
    filtered2 = df.loc[[True, False, True, False]]
    assert len(filtered2) == 2
    
    # Slices of columns
    sub = df.loc[:, "x":"y"]
    assert sub.shape == (4, 2)
    
    with pytest.raises(KeyError):
        _ = df.loc[:, "nonexistent"]
        
    # Assignment via loc
    df.loc[:, "z"] = np.array([5.0, 6.0, 7.0, 8.0])
    assert "z" in df.columns
    
    df.loc[mask, "z"] = 999.0
    np.testing.assert_array_equal(df["z"].to_numpy(), [5.0, 6.0, 999.0, 999.0])
    
    # Series loc
    s = df["x"]
    s_filtered = s.loc[mask]
    assert len(s_filtered) == 2
    s_filtered2 = s.loc[[False, True, False, True]]
    assert len(s_filtered2) == 2
    assert s.loc[0] == 1.0

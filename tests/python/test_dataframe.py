import sys
import os
import numpy as np

# Add python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))

import openkl as okl

def test_dataframe_creation():
    data = {
        "age": [25.0, 32.0, 45.0, 19.0],
        "salary": [50000.0, 75000.0, 120000.0, 42000.0]
    }
    df = okl.DataFrame(data)
    print("Created DataFrame:\n", df)
    assert df.shape == (4, 2)
    assert df.columns == ["age", "salary"]
    assert not df.empty

def test_schema_validation():
    # Mismatched lengths must throw ValueError
    try:
        okl.DataFrame({
            "a": [1.0, 2.0, 3.0],
            "b": [10.0, 20.0]  # Only 2 rows
        })
        assert False, "Should have raised ValueError on length mismatch"
    except ValueError as e:
        print(f"[PASS] Caught expected schema validation error: {e}")

def test_column_selection():
    df = okl.DataFrame({
        "a": [1.0, 2.0, 3.0],
        "b": [10.0, 20.0, 30.0],
        "c": [100.0, 200.0, 300.0]
    })

    # Single column access returns Series
    col_b = df["b"]
    assert isinstance(col_b, okl.Series)
    assert col_b.sum() == 60.0

    # Multi-column selection returns DataFrame
    sub_df = df[["a", "c"]]
    assert isinstance(sub_df, okl.DataFrame)
    assert sub_df.shape == (3, 2)
    assert sub_df.columns == ["a", "c"]
    print("Multi-column projection (a, c):\n", sub_df)

def test_column_assignment():
    df = okl.DataFrame({
        "price": [10.0, 20.0, 30.0],
        "qty": [2.0, 3.0, 4.0]
    })

    # Computed column assignment: total = price + qty
    df["total"] = df["price"] + df["qty"]
    assert "total" in df.columns
    assert np.allclose(df["total"].to_numpy(), [12.0, 23.0, 34.0])

    # Scalar broadcasting
    df["tax_rate"] = 0.08
    assert "tax_rate" in df.columns
    assert np.allclose(df["tax_rate"].to_numpy(), [0.08, 0.08, 0.08])
    print("After column assignment & scalar broadcast:\n", df)

def test_tabular_filtering():
    df = okl.DataFrame({
        "user_id": [101, 102, 103, 104],
        "age": [22.0, 35.0, 48.0, 19.0],
        "score": [88.5, 92.0, 79.5, 95.0]
    })

    # Filter where age > 30
    mask = df["age"] > 30.0
    adults = df[mask]
    assert adults.shape == (2, 3)
    assert np.allclose(adults["age"].to_numpy(), [35.0, 48.0])
    assert np.allclose(adults["score"].to_numpy(), [92.0, 79.5])
    print("Filtered DataFrame (age > 30):\n", adults)

def test_tabular_reductions():
    df = okl.DataFrame({
        "x": [10.0, 20.0, 30.0],
        "y": [1.0, 2.0, 3.0]
    })
    sums = df.sum()
    means = df.mean()
    assert sums["x"] == 60.0
    assert sums["y"] == 6.0
    assert means["x"] == 20.0
    assert means["y"] == 2.0
    print(f"Reductions - Sums: {sums}, Means: {means}")

def test_html_representation():
    df = okl.DataFrame({
        "item": [1.0, 2.0],
        "cost": [10.5, 20.5]
    })
    html = df._repr_html_()
    assert "<table" in html
    assert ">item</th>" in html
    assert ">cost</th>" in html
    print("[PASS] Jupyter HTML representation renders cleanly")

if __name__ == "__main__":
    print("Running OpenKL DataFrame Tests...")
    test_dataframe_creation()
    test_schema_validation()
    test_column_selection()
    test_column_assignment()
    test_tabular_filtering()
    test_tabular_reductions()
    test_html_representation()
    print("\nAll DataFrame tests PASSED successfully!")

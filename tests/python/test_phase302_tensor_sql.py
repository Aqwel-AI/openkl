"""
Test Suite for Phase 302: Embedded ANSI SQL Over N-D Tensor Hyperplanes & Slices
Validates direct tensor SQL querying, slicing syntax in FROM clauses,
multi-tensor joins, 3D coordinate layout, fluent tensor.sql(), and fast-path SIMD execution.
"""

import pytest
import numpy as np
import openkl as okl
from openkl import array as ka


class TestPhase302TensorSQL:
    def test_direct_tensor_sql_filter_and_aggregation(self):
        """Verify standard SQL query over a 2D tensor virtual table."""
        rows, cols = 50, 4
        t = ka.zeros((rows, cols), dtype="float64", order="F")
        t[5, 0] = 10.0
        t[5, 1] = 20.0
        t[15, 0] = 30.0
        t[15, 1] = 40.0

        # Query using explicit table pass
        res = okl.sql(
            "SELECT row_idx, col_0, col_1 FROM tensor WHERE col_0 >= 10.0 ORDER BY row_idx",
            tensor=t
        )
        assert len(res) == 2
        assert res["row_idx"][0] == 5
        assert res["row_idx"][1] == 15
        assert res["col_0"][0] == 10.0
        assert res["col_0"][1] == 30.0

        # Aggregation query
        agg_res = okl.sql(
            "SELECT COUNT(*) AS n_rows, SUM(col_0) AS sum_col0, AVG(col_1) AS avg_col1 FROM tensor WHERE col_0 > 0",
            tensor=t
        )
        assert agg_res["n_rows"][0] == 2
        assert agg_res["sum_col0"][0] == 40.0
        assert agg_res["avg_col1"][0] == 30.0

    def test_fluent_tensor_sql_method(self):
        """Verify tensor.sql() fluent interface using 'self' table identifier."""
        t = ka.zeros((20, 2), dtype="float64", order="F")
        t[2, 0] = 100.5
        t[8, 0] = 200.5

        res = t.sql("SELECT row_idx, col_0 FROM self WHERE col_0 > 50.0")
        assert len(res) == 2
        assert res["row_idx"][0] == 2
        assert res["row_idx"][1] == 8
        assert res["col_0"][0] == 100.5
        assert res["col_0"][1] == 200.5

    def test_tensor_slice_hyperplane_in_from_clause(self):
        """Verify tensor slicing syntax directly inside the SQL query."""
        t = ka.zeros((100, 4), dtype="float64", order="F")
        t[10, 2] = 77.0
        t[30, 2] = 88.0
        t[70, 2] = 99.0

        # Slicing rows [0:50]
        res = okl.sql(
            "SELECT row_idx, col_2 FROM t[0:50, :] WHERE col_2 > 0.0",
            t=t
        )
        assert len(res) == 2
        assert res["row_idx"][0] == 10
        assert res["row_idx"][1] == 30
        assert res["col_2"][0] == 77.0
        assert res["col_2"][1] == 88.0

    def test_cross_tensor_relational_join(self):
        """Verify joining two separate tensors in an SQL query."""
        A = ka.zeros((30, 2), dtype="float64", order="F")
        B = ka.zeros((30, 2), dtype="float64", order="F")

        A[12, 0] = 50.0
        B[12, 1] = 2.0

        res = okl.sql(
            "SELECT A.row_idx, (A.col_0 * B.col_1) AS multiplied "
            "FROM A JOIN B ON A.row_idx = B.row_idx "
            "WHERE A.col_0 > 0.0",
            A=A, B=B
        )
        assert len(res) == 1
        assert res["row_idx"][0] == 12
        assert res["multiplied"][0] == 100.0

    def test_3d_tensor_coordinate_layout(self):
        """Verify 3D tensor virtual table in Coordinate layout."""
        # 3D tensor: [2, 3, 4]
        t3d = ka.zeros((2, 3, 4), dtype="float64")
        # Set element [1, 2, 3] = 42.0
        t3d[1, 2, 3] = 42.0

        # Register explicitly with coordinate layout
        vtab = okl._openkl.TensorVirtualTable(t3d._handle, "vol", okl._openkl.TensorTableLayout.Coordinate)
        df_vol = okl.DataFrame(vtab.to_table())

        res = okl.sql(
            "SELECT dim_0, dim_1, dim_2, val FROM vol WHERE val > 0.0",
            vol=df_vol
        )
        assert len(res) == 1
        assert res["dim_0"][0] == 1
        assert res["dim_1"][0] == 2
        assert res["dim_2"][0] == 3
        assert res["val"][0] == 42.0

    def test_fast_path_vectorized_dot_product(self):
        """Verify fast-path SIMD evaluation for SELECT SUM(a * b) queries."""
        N = 1000
        a = ka.ones(N, dtype="float64")
        b = ka.ones(N, dtype="float64")

        res = okl.sql("SELECT SUM(a * b) FROM a, b", a=a, b=b)
        assert res["dot_product"][0] == float(N)

    def test_caller_scope_auto_discovery(self):
        """Verify tensor is automatically discovered from caller scope."""
        discovered_tensor = ka.zeros((10, 2), dtype="float64", order="F")
        discovered_tensor[7, 0] = 123.45

        # Query without passing discovered_tensor explicitly
        res = okl.sql("SELECT col_0 FROM discovered_tensor WHERE col_0 > 100.0")
        assert len(res) == 1
        assert res["col_0"][0] == 123.45

    def test_mathematical_functions_in_tensor_sql(self):
        """Verify math functions (sqrt, exp, abs, pow) over tensor values."""
        t = ka.zeros((10, 2), dtype="float64", order="F")
        t[0, 0] = 16.0
        t[1, 0] = 25.0

        res = okl.sql("SELECT SQRT(col_0) AS sq, POW(col_0, 2) AS pw FROM t WHERE col_0 > 0.0", t=t)
        assert len(res) == 2
        assert res["sq"][0] == 4.0
        assert res["sq"][1] == 5.0
        assert res["pw"][0] == 256.0
        assert res["pw"][1] == 625.0

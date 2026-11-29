"""Regression coverage for explicit ingestion policies and metadata preview."""

import numpy as np
import pytest

import openkl as okl


def test_typed_csv_handles_locale_and_preserves_nullable_integers(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "sales.csv"
    path.write_text("id;amount;day;active;extra\n1152921504606846977;1.234,50;31/01/2026;true;x\n"
                    ";2,50;01/02/2026;0;x\n")
    schema = {"id": "int64", "amount": "float64", "day": "timestamp",
              "active": "bool", "optional": "string"}
    report = okl.read_csv_schema(path, schema, delimiter=";", decimal=",", thousands=".",
                                 date_format="%d/%m/%Y", missing_columns="null", extra_columns="ignore")
    actual = report["data"].to_arrow().to_pydict()
    assert actual["id"] == [2**60 + 1, None]
    assert actual["amount"] == [1234.50, 2.50]
    assert actual["day"][0].strftime("%Y-%m-%d") == "2026-01-31"
    assert actual["active"] == [True, False]
    assert actual["optional"] == [None, None]
    assert report["missing_columns"] == ["optional"]
    assert report["ignored_columns"] == ["extra"]


def test_csv_quarantines_bad_records_and_resumes_after_wrong_width(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "orders.csv"
    path.write_text('id,name\n1,"two\nlines"\n2,extra,field\n3,"bad"tail\ninvalid,value\n4,last\n')
    schema = {"id": "int64", "name": "string"}
    report = okl.read_csv_schema(path, schema, invalid="quarantine", malformed="quarantine")
    assert report["data"].to_arrow().to_pydict() == {"id": [1, 4], "name": ["two\nlines", "last"]}
    assert [(item["kind"], item["record"], item["start_line"]) for item in report["rejected"]] == [
        ("malformed", 3, 4), ("malformed", 4, 5), ("invalid_type", 5, 6)]
    assert report["rejected"][0]["raw"] == "2,extra,field\n"
    with pytest.raises(ValueError, match="expected 2 fields"):
        okl.read_csv_schema(path, schema)


def test_csv_coerces_types_with_a_cell_error_report(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "data.csv"
    path.write_text("id,amount\n2,10.6\nnot_an_id,3.3\n")
    report = okl.read_csv_schema(path, {"id": "int64", "amount": "float64"}, invalid="coerce")
    assert report["data"].to_arrow()["id"].to_pylist() == [2, None]
    assert report["coerced"][0]["column"] == "id"
    assert report["coerced"][0]["start_line"] == 3


def test_reconciled_parquet_preserves_order_and_exact_widened_values(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    first, second, incompatible = [tmp_path / f"{name}.parquet" for name in ("first", "second", "bad")]
    pq.write_table(pa.table({"id": pa.array([1, 2], type=pa.int32()), "county": ["a", "b"]}), first)
    pq.write_table(pa.table({"id": pa.array([2**60 + 1, None], type=pa.int64()), "cost": [3, 4]}), second)
    pq.write_table(pa.table({"id": ["3"]}), incompatible)

    report = okl.read_parquet_reconciled([first, second])
    result = report["data"].to_arrow()
    assert result.column_names == ["id", "county", "cost"]
    assert result.to_pydict() == {"id": [1, 2, 2**60 + 1, None], "county": ["a", "b", None, None],
                                  "cost": [None, None, 3, 4]}
    assert report["sources"][0]["casts"] == [{"column": "id", "from": "int32", "to": "int64"}]
    with pytest.raises(ValueError, match="columns differ"):
        okl.read_parquet_reconciled([first, second], columns_policy="exact")
    with pytest.raises(TypeError, match="differs in type"):
        okl.read_parquet_reconciled([first, second], type_policy="exact")
    with pytest.raises(TypeError, match="Cannot safely reconcile"):
        okl.read_parquet_reconciled([first, incompatible])


def test_parquet_pruning_preview_matches_scan_and_preserves_unknown_statistics(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from openkl.analytics.scan import ParquetScanner

    paths = []
    for year in (2025, 2026):
        part = tmp_path / f"year={year}"
        part.mkdir()
        file = part / "data.parquet"
        pq.write_table(pa.table({"amount": [1, 2, 10, 11]}), file, row_group_size=2)
        paths.append(file)
    unknown = tmp_path / "year=2026" / "unknown.parquet"
    pq.write_table(pa.table({"amount": [1, 2]}), unknown, write_statistics=False)
    paths.append(unknown)
    predicates = [("year", "=", 2026), ("amount", ">", 9)]
    preview = okl.preview_parquet_pruning(paths, filters=predicates)
    assert preview["partition_pruned_files"] == 1
    assert preview["row_groups_selected"] == 2
    assert preview["row_groups_pruned"] == 1
    assert preview["candidate_rows"] == 4
    assert preview["files"][1]["row_groups_selected"] == [1]
    frame = ParquetScanner(paths, filters=predicates).execute()
    np.testing.assert_array_equal(frame["amount"].to_numpy(), [10, 11, 1, 2])


def test_empty_typed_csv_retains_column_types(tmp_path):
    pa = pytest.importorskip("pyarrow")
    path = tmp_path / "empty.csv"
    path.write_text("id,label\n")
    arrow = okl.read_csv_schema(path, {"id": "int64", "label": "string"})["data"].to_arrow()
    assert arrow.num_rows == 0
    assert arrow.schema.types == [pa.int64(), pa.string()]


def test_nested_parquet_projection_keeps_parent_nulls_and_small_integers(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "nested.parquet"
    address = pa.struct([("zip", pa.int16()), ("country", pa.string())])
    dtype = pa.struct([("address", address), ("name", pa.string())])
    customer = pa.array([None, {"address": None, "name": "B"},
                         {"address": {"zip": 123, "country": "GB"}, "name": "C"}], type=dtype)
    pq.write_table(pa.table({"customer": customer}), path, row_group_size=1)
    result = okl.read_parquet_fields(path, ["customer.address.zip", "customer.address.country"])
    assert result.to_arrow().to_pydict() == {"customer.address.zip": [None, None, 123],
                                             "customer.address.country": [None, None, "GB"]}


def test_sql_batches_bind_parameters_and_preserve_large_ints_and_nulls():
    import sqlite3

    pytest.importorskip("pyarrow")
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE input (id INTEGER, note TEXT)")
        connection.executemany("INSERT INTO input VALUES (?, ?)", [(2**60 + 1, "large"), (None, "missing"), (3, "skip")])
        query = "SELECT id AS event_id, note FROM input WHERE note != :skip ORDER BY rowid"
        batches = list(okl.read_sql_batches(query, connection, schema={"event_id": "int64", "note": "string"},
                                            params={"skip": "skip"}, batch_size=1))
        assert [part.to_arrow()["event_id"].to_pylist() for part in batches] == [[2**60 + 1], [None]]
        with pytest.raises(ValueError, match="Expected integral"):
            list(okl.read_sql_batches("SELECT 1.5 AS x", connection, schema={"x": "int64"}))
    finally:
        connection.close()


def test_excel_sheet_ranges_headers_and_source_names(tmp_path):
    pytest.importorskip("pyarrow")
    xl = pytest.importorskip("openpyxl")
    workbook = xl.Workbook()
    first = workbook.active
    first.title = "January"
    first.append(["Sales statement"])
    first.append([None, "order", "amount", "ignored"])
    first.append([None, 10, 50, "x"])
    first.append([None, 11, None, "y"])
    second = workbook.create_sheet("February")
    second.append(["order", "amount"])
    second.append([12, 60])
    path = tmp_path / "sales.xlsx"
    workbook.save(path)
    workbook.close()

    report = okl.read_excel_sheets(path, sheets=["February", "January"],
                                  ranges={"January": "B1:C4"}, header_rows={"January": 2},
                                  schemas={"January": {"order": "int64", "amount": "int64"}})
    assert list(report["sheets"]) == ["February", "January"]
    assert report["sheets"]["January"].to_arrow().to_pydict() == {
        "order": [10, 11], "amount": [50, None], "source_sheet": ["January", "January"]}
    assert report["rows"] == 3

"""Run against an installed wheel from outside the source checkout."""
import argparse
import importlib.metadata
import json
import runpy
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


def smoke_cli_and_worker():
    """Run native-runtime subprocess checks before importing OpenKL here."""
    for option in ("--help", "--version"):
        subprocess.run([sys.executable, "-I", "-m", "openkl.cli", option],
                       check=True, capture_output=True, text=True)
    request = {"source": "okl.Series([1.0, 2.0, 3.0], device='cpu').sum()", "device": "cpu"}
    worker = subprocess.run([sys.executable, "-I", "-m", "openkl.tui_runtime"],
                            input=json.dumps(request) + "\n", check=True,
                            capture_output=True, text=True, timeout=45)
    responses = [json.loads(line[len("OPENKL_TUI:"):]) for line in worker.stdout.splitlines()
                 if line.startswith("OPENKL_TUI:")]
    assert len(responses) == 2 and responses[0]["ready"]
    assert responses[1]["error"] is None and "6.0" in responses[1]["output"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    smoke_cli_and_worker()
    import numpy as np
    import openkl as okl
    from openkl import _openkl
    from openkl.tui import CLI_UI_VERSION, TerminalWorkspace

    source = args.source_root.resolve()
    for module in (okl, _openkl):
        path = Path(module.__file__).resolve()
        if path == source or source in path.parents:
            raise AssertionError(f"Imported checkout instead of installed wheel: {path}")
    assert Path(_openkl.__file__).name == "_openkl" + sysconfig.get_config_var("EXT_SUFFIX")
    assert importlib.metadata.version("openkl") == okl.__version__
    assert TerminalWorkspace and CLI_UI_VERSION
    if not _openkl.linalg_has_lapack():
        from openkl.numpy import linalg
        for name in ("lu", "svd", "qr", "eigh", "inv"):
            try:
                getattr(linalg, name)(np.eye(2, dtype=np.float64))
            except RuntimeError as error:
                assert "LAPACK" in str(error), (name, error)
            else:
                raise AssertionError(f"{name} returned results without a LAPACK backend")
    else:
        from openkl.numpy import linalg
        matrix = np.array([[4., 2.], [2., 5.]], dtype=np.float64)
        np.testing.assert_allclose(linalg.cholesky(matrix).to_numpy(), np.linalg.cholesky(matrix))
        np.testing.assert_allclose(linalg.inv(matrix).to_numpy(), np.linalg.inv(matrix))
        np.testing.assert_allclose(linalg.svd(matrix, compute_uv=False).to_numpy(), np.linalg.svd(matrix, compute_uv=False))
    with okl.device("cpu"):
        a = okl.array(np.arange(6, dtype=np.float32).reshape(2, 3), dtype="float32", device="cpu")
        b = okl.array(np.arange(6, dtype=np.float32).reshape(3, 2), dtype="float32", device="cpu")
        np.testing.assert_array_equal((a + a).to_numpy(), np.arange(6, dtype=np.float32).reshape(2, 3) * 2)
        np.testing.assert_allclose((a @ b).to_numpy(), np.array([[10, 13], [28, 40]], dtype=np.float32))
        assert okl.Series([1.0, 2.0, 3.0], device="cpu").sum() == 6
        tbl = okl.DataFrame({"amount": [2, 5]})
        result = okl.sql("SELECT SUM(amount) AS total FROM tbl", tbl=tbl)
        assert result["total"].to_numpy()[0] == 7
    with tempfile.TemporaryDirectory() as directory:
        # read_csv: typed and exact (it once parsed everything as float32).
        csv_path = Path(directory) / "typed.csv"
        csv_path.write_text('id,price,name\n9007199254740993,19.99,"a, b"\n2,,c\n')
        frame = okl.read_csv(str(csv_path))
        assert frame["id"].to_list() == [9007199254740993, 2], frame["id"].to_list()
        assert frame["price"].to_list()[0] == 19.99
        assert frame["name"].to_list() == ["a, b", "c"]
    # Sorting: stable, NaN last, large enough for the radix path.
    values = np.where(np.arange(5000) % 7 == 0, np.nan, np.arange(5000)[::-1].astype(np.float64))
    order = okl.DataFrame({"v": values}).sort_values("v")["v"].to_numpy()
    np.testing.assert_array_equal(order, np.concatenate([np.sort(values[~np.isnan(values)]), values[np.isnan(values)]]))
    # Joins keep left order and list duplicate right keys in input order.
    left = okl.DataFrame({"k": np.array([2, 1, 2], dtype=np.int64)})
    right = okl.DataFrame({"k": np.array([2, 2, 1], dtype=np.int64), "w": np.array([10.0, 20.0, 30.0])})
    assert left.merge(right, on="k")["w"].to_list() == [10.0, 20.0, 30.0, 10.0, 20.0]
    # Native SQL path agrees with the expected grouped result.
    grouped = okl.sql("SELECT k, SUM(w) AS s FROM right GROUP BY k ORDER BY k", right=right)
    assert grouped["k"].to_list() == [1, 2] and grouped["s"].to_list() == [30.0, 30.0]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "facts.csv").write_text("id,value\n9007199254740993,2\n9007199254740994,\n")
        with okl.DiskDataset(root / "facts.db", cache_mib=1) as dataset:
            assert dataset.import_csv(root / "facts.csv", "facts", {"id": "int64", "value": "int64"}, batch_size=1) == 2
            with dataset.query_batches("SELECT id, value FROM facts ORDER BY id", batch_size=1) as batches:
                assert [row for batch in batches for row in batch] == [(9007199254740993, 2), (9007199254740994, None)]
            profile = dataset.custom.profile("SELECT id, value FROM facts ORDER BY id", {"id": "int64", "value": "int64"}, batch_size=1)
            assert profile["rows"] == 2 and profile["columns"]["value"]["missing_count"] == 1
        # Exercise public workflow examples against installed modules, never a
        # checkout binary. These files also ship in the source distribution.
        examples = source / "examples"
        original = runpy.run_path(str(examples / "11_custom_data_workflows.py"))["run_examples"]()
        assert len(original) == 30 and original["validate_contract"]["passed"]
        reusable = runpy.run_path(str(examples / "12_reusable_audited_workflows.py"))["run_examples"](root / "workflows")
        assert reusable["cleaned"]["data"]["amount"].to_list() == [15, 40]
        assert reusable["joined"]["data"]["region"].to_list() == ["north", "south"]
        assert _openkl._gather_preserves_nulls
        column = okl.Series(np.array([1, 2], dtype=np.int16), device="cpu")
        column = okl.Series(_openkl.set_null_mask(column._col, okl.Series([False, True], device="cpu")._col))
        gathered = okl.DataFrame({"x": column}, device="cpu").take([1, 0])
        assert gathered["x"].is_null().to_list() == [1, 0]
    print(f"Installed OpenKL {okl.__version__}: CPU arrays, matmul, Series, SQL, disk datasets, all 30 custom workflows, reusable workflows, native nulls, UI worker, and CLI passed")


if __name__ == "__main__":
    main()

"""Run against an installed wheel from outside the source checkout."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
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
        root = Path(directory)
        (root / "facts.csv").write_text("id,value\n9007199254740993,2\n9007199254740994,\n")
        with okl.DiskDataset(root / "facts.db", cache_mib=1) as dataset:
            assert dataset.import_csv(root / "facts.csv", "facts", {"id": "int64", "value": "int64"}, batch_size=1) == 2
            with dataset.query_batches("SELECT id, value FROM facts ORDER BY id", batch_size=1) as batches:
                assert [row for batch in batches for row in batch] == [(9007199254740993, 2), (9007199254740994, None)]
    for option in ("--help", "--version"):
        subprocess.run([sys.executable, "-I", "-m", "openkl.cli", option], check=True, capture_output=True, text=True)
    request = {"source": "okl.Series([1.0, 2.0, 3.0], device='cpu').sum()", "device": "cpu"}
    worker = subprocess.run([sys.executable, "-I", "-m", "openkl.tui_runtime"],
                            input=json.dumps(request) + "\n", check=True, capture_output=True, text=True, timeout=45)
    responses = [json.loads(line[len("OPENKL_TUI:"):]) for line in worker.stdout.splitlines() if line.startswith("OPENKL_TUI:")]
    assert len(responses) == 2 and responses[0]["ready"]
    assert responses[1]["error"] is None and "6.0" in responses[1]["output"]
    print(f"Installed OpenKL {okl.__version__}: CPU arrays, matmul, Series, SQL, disk dataset, UI worker, and CLI passed")


if __name__ == "__main__":
    main()

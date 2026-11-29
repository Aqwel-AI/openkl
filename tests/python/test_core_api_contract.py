import ast
from pathlib import Path

import openkl as okl


def test_documented_core_api_is_exported_and_typed():
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "python/openkl/__init__.pyi").read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)

    documented = {"DataFrame", "Series", "read_csv", "sql", "device", "DeviceContext",
                  "backend_info", "is_metal_available", "is_cuda_available", "is_hip_available"}
    assert documented <= names
    sql_stub = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "sql")
    assert sql_stub.args.kwarg is not None and sql_stub.args.kwarg.arg == "tables"


def test_documented_core_sql_and_device_context_run():
    sales = okl.DataFrame({"amount": [2, 5]})
    with okl.device("cpu"):
        result = okl.sql("SELECT SUM(amount) AS total FROM sales", sales=sales)
    assert result["total"].to_list() == [7]
    assert isinstance(okl.backend_info(), dict)
    assert isinstance(okl.is_hip_available(), bool)

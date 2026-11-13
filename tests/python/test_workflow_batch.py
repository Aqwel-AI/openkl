import csv
import numpy as np
import pytest
from openkl import DiskDataset


def test_batch_profile_and_global_contract_counts(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("id,x,label\n1,1,a\n2,,b\n3,3,c\n4,,d\n", encoding="utf-8")
    schema = {"id": "int64", "x": "float64", "label": "string"}
    with DiskDataset(tmp_path / "data.sqlite") as dataset:
        assert dataset.import_csv(source, "data", schema) == 4
        profile = dataset.custom.profile("SELECT * FROM data ORDER BY id", schema, batch_size=1)
        assert profile["rows"] == 4
        assert profile["columns"]["x"]["sum"] == 4
        assert profile["columns"]["x"]["mean"] == 2
        assert profile["columns"]["x"]["missing_count"] == 2
        contract = {"x": {"min": 2, "max_missing_rate":.25}, "label": {"allowed": ["a", "b"]}}
        result = dataset.custom.validate_contract("SELECT * FROM data ORDER BY id", schema, contract,
                                                  batch_size=1, max_failures=2)
        assert result["failure_count"] == 4
        assert result["failure_counts"] == {"min": 1, "allowed": 2, "max_missing_rate": 1}
        assert len(result["failures"]) == 2 and result["failures_truncated"]
        subset = dataset.custom.profile("SELECT id FROM data WHERE id > ?", {"id": "int64"}, [2], batch_size=2)
        assert subset["rows"] == 2
        with pytest.raises(ValueError, match="width"):
            dataset.custom.profile("SELECT * FROM data", {"id": "int64"})


def test_batch_empty_dynamic_types_and_schema_contract(tmp_path):
    with DiskDataset(tmp_path / "data.sqlite") as dataset:
        report = dataset.custom.profile("SELECT 1 AS id WHERE 0", {"id": "int64"})
        assert report["rows"] == 0 and report["columns"]["id"]["mean"] is None
        mixed = dataset.custom.profile("SELECT 'wrong' AS id UNION ALL SELECT 2", {"id": "int64"})
        assert mixed["failure_count"] == 1 and mixed["columns"]["id"]["sum"] == 2
        required = dataset.custom.validate_contract("SELECT 1 AS id", {"id": "int64"}, {"missing": {}}, max_failures=0)
        assert not required["passed"] and required["failures_truncated"]
        with pytest.raises(ValueError):
            dataset.custom.validate_contract("SELECT 1 AS id", {"id": "int64"}, {"id": {"typo": 1}})

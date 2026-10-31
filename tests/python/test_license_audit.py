"""
License files and release inventory checks; these are not a transitive legal audit.
"""

from pathlib import Path
import re
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_license_file_exists_and_valid():
    """Verify LICENSE file exists and is valid Apache-2.0."""
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.exists(), "LICENSE file must exist in repository root"

    content = license_path.read_text(encoding="utf-8")
    assert "Apache License" in content
    assert "Version 2.0, January 2004" in content
    assert "Aqwel AI Research Group / Aksel Aghajanyan" in content


def test_notice_file_exists_and_attributes_deps():
    """Verify NOTICE file exists and attributes all third-party components."""
    notice_path = REPO_ROOT / "NOTICE"
    assert notice_path.exists(), "NOTICE file must exist in repository root"

    content = notice_path.read_text(encoding="utf-8")
    assert "OpenKL" in content
    assert "pybind11" in content
    assert "Apache Arrow" in content
    assert "NumPy" in content


def test_direct_runtime_dependencies_are_in_public_inventory():
    """Keep declared direct dependency names visible without inferring licenses."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.exists()
    content = pyproject_path.read_text(encoding="utf-8")

    import ast
    requirements = re.search(r"(?ms)^dependencies\s*=\s*(\[.*?\])", content)
    assert requirements
    inventory = (REPO_ROOT / "docs" / "licensing.rst").read_text().lower().replace("_", "-")
    for requirement in ast.literal_eval(requirements.group(1)):
        name = re.split(r"[\[<>=!~; ]", requirement, maxsplit=1)[0].lower().replace("_", "-")
        assert name in inventory


def test_license_audit_documentation_present():
    """Public inventory must describe its scope, rather than assert a blanket audit."""
    audit_doc = REPO_ROOT / "docs" / "licensing.rst"
    assert audit_doc.exists()
    content = audit_doc.read_text(encoding="utf-8")
    assert "Dependency inventory" in content
    assert "transitive" in content
    assert "pybind11" in content

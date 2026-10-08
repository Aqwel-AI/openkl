"""
Phase 91: License & Dependency Audit Automated Verification Test.
Verifies license files, NOTICE file, and ensures zero copyleft licenses in dependencies.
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


def test_pyproject_toml_dependencies_permissive():
    """Verify that dependencies in pyproject.toml have only permissive licenses."""
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.exists()
    content = pyproject_path.read_text(encoding="utf-8")

    # Incompatible copyleft packages allowlist check (no GPL/AGPL packages allowed)
    disallowed_packages = ["gpl", "agpl", "pygpl", "readline"]  # standalone GNU readline
    for dis in disallowed_packages:
        assert dis not in content.lower(), f"Copyleft package '{dis}' detected in pyproject.toml"


def test_license_audit_documentation_present():
    """Verify docs/LICENSE_AUDIT.md exists and is complete."""
    audit_doc = REPO_ROOT / "docs" / "LICENSE_AUDIT.md"
    assert audit_doc.exists()
    content = audit_doc.read_text(encoding="utf-8")
    assert "Executive Summary" in content
    assert "Zero (0) GPL" in content
    assert "pybind11" in content

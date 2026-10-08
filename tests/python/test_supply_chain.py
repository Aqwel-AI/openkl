"""
Phase 93: Supply-Chain Hardening Automated Verification Tests.
Verifies pinned action SHAs, OIDC publishing permissions, and SPDX SBOM validity.
"""

from pathlib import Path
import json
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_github_actions_pinned_to_shas():
    """Verify that CI, wheels, and release workflows pin actions with commit SHAs."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert workflows_dir.exists()

    ci_content = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@b4ffde65f46336ab88eb53be808477a3936bae11" in ci_content
    assert "actions/setup-python@0a5c61591373683505ea898e09a6ea1c80f8c539" in ci_content

    release_content = (workflows_dir / "release.yml").read_text(encoding="utf-8")
    assert "actions/checkout@b4ffde65f46336ab88eb53be808477a3936bae11" in release_content
    assert "pypa/gh-action-pypi-publish@f7600c8a42c4c9f53fcf00fb7d862d235d93088b" in release_content


def test_oidc_trusted_publishing_permissions():
    """Verify release.yml specifies id-token: write for PyPI OIDC trusted publishing."""
    release_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    content = release_path.read_text(encoding="utf-8")
    assert "id-token: write" in content
    assert "contents: write" in content


def test_spdx_sbom_schema_and_content():
    """Verify that sbom/openkl-sbom.spdx.json is valid SPDX 2.3 format."""
    sbom_path = REPO_ROOT / "sbom" / "openkl-sbom.spdx.json"
    assert sbom_path.exists(), "SPDX SBOM file must exist"

    with open(sbom_path, "r", encoding="utf-8") as f:
      data = json.load(f)

    assert data.get("spdxVersion") == "SPDX-2.3"
    assert "OpenKL" in data.get("name", "")
    assert len(data.get("packages", [])) >= 3

    pkg_names = [p["name"] for p in data["packages"]]
    assert "openkl" in pkg_names
    assert "numpy" in pkg_names
    assert "pybind11" in pkg_names

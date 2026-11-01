"""
Phase 93: Supply-Chain Hardening Automated Verification Tests.
Verifies pinned action SHAs, OIDC publishing permissions, and SPDX SBOM validity.
"""

from pathlib import Path
import json
import re
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_github_actions_pinned_to_shas():
    """Verify that CI, wheels, and release workflows pin actions with commit SHAs."""
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert workflows_dir.exists()

    external_actions = set()
    for workflow in workflows_dir.glob("*.yml"):
        for action in re.findall(r"^\s*(?:-\s*)?uses:\s*(\S+)", workflow.read_text(), re.MULTILINE):
            if action.startswith("./"):
                continue
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", action), (workflow.name, action)
            external_actions.add(action.split("@")[0])
    assert {"actions/checkout", "actions/setup-python", "pypa/gh-action-pypi-publish", "pypa/cibuildwheel"} <= external_actions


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

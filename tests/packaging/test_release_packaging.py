"""Packaging failures must fail the release, not reuse a checkout binary."""
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest
import setuptools
from setuptools import Distribution

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def setup_module_namespace(monkeypatch):
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: None)
    return runpy.run_path(str(ROOT / "setup.py"))


@pytest.mark.parametrize("suffix", [".cpython-312-darwin.so", ".cp312-win_amd64.pyd"])
def test_build_targets_exact_extension_and_ignores_checkout_binaries(setup_module_namespace, tmp_path, monkeypatch, suffix):
    namespace = setup_module_namespace
    source = tmp_path / "source"
    stale = source / "python/openkl"
    stale.mkdir(parents=True)
    (stale / "_openkl.cpython-310-darwin.so").write_bytes(b"wrong ABI")
    extension = namespace["CMakeExtension"]("openkl._openkl", source)
    command = namespace["CMakeBuild"](Distribution({"ext_modules": [extension]}))
    command.ensure_finalized()
    command.build_lib = str(tmp_path / "wheel")
    command.build_temp = str(tmp_path / "native")
    monkeypatch.setattr(command, "get_ext_filename", lambda name: "_openkl" + suffix)
    output = Path(command.get_ext_fullpath(extension.name)).resolve()
    calls = []

    def cmake(arguments):
        calls.append(arguments)
        if "--build" in arguments:
            output.write_bytes(b"fresh build")

    monkeypatch.setattr(subprocess, "check_call", cmake)
    monkeypatch.setenv("ARCHFLAGS", "-arch arm64 -arch x86_64")
    globals_ = namespace["CMakeBuild"].build_extension.__globals__
    monkeypatch.setitem(globals_, "sys", SimpleNamespace(executable=sys.executable, platform="darwin", implementation=sys.implementation))
    command.build_extension(extension)
    assert output.read_bytes() == b"fresh build"
    assert f"-DPython3_EXECUTABLE={sys.executable}" in calls[0]
    assert f"-DOPENKL_PYTHON_OUTPUT_DIR={output.parent}" in calls[0]
    assert "-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64" in calls[0]
    assert calls[1][calls[1].index("--target") + 1] == "_openkl"
    assert list(output.parent.iterdir()) == [output]
    assert (stale / "_openkl.cpython-310-darwin.so").read_bytes() == b"wrong ABI"


def test_missing_cmake_output_is_an_error(setup_module_namespace, tmp_path, monkeypatch):
    namespace = setup_module_namespace
    extension = namespace["CMakeExtension"]("openkl._openkl", tmp_path)
    command = namespace["CMakeBuild"](Distribution({"ext_modules": [extension]}))
    command.ensure_finalized()
    command.build_temp = str(tmp_path / "native")
    command.build_lib = str(tmp_path / "wheel")
    monkeypatch.setattr(subprocess, "check_call", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="expected native extension"):
        command.build_extension(extension)


def test_build_py_removes_only_stale_openkl_extension_abis(setup_module_namespace, tmp_path):
    remove = setup_module_namespace["remove_stale_native_extensions"]
    package = tmp_path / "openkl"
    package.mkdir()
    stale = package / "_openkl.cpython-310-darwin.so"
    unrelated = package / "other_extension.cpython-310-darwin.so"
    keep_data = package / "_openkl_stub.py"
    for path in (stale, unrelated, keep_data):
        path.write_bytes(b"fixture")

    remove(tmp_path)

    assert not stale.exists()
    assert unrelated.exists()
    assert keep_data.exists()


def test_distribution_rejects_duplicate_abis(tmp_path):
    validate = runpy.run_path(str(ROOT / "scripts/validate_distribution.py"))["validate"]
    path = tmp_path / "bad.whl"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("openkl/_openkl.cpython-310-darwin.so", b"old")
        archive.writestr("openkl/_openkl.cpython-312-darwin.so", b"new")
    with pytest.raises(ValueError, match="exactly one native extension"):
        validate(path)


def test_release_tag_must_match_package_version():
    result = subprocess.run([sys.executable, str(ROOT / "scripts/release_metadata.py"), "--tag", "v0.0.0"],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "must match" in result.stderr


def test_prerelease_metadata_is_detected(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "release_metadata.py"
    script.write_bytes((ROOT / "scripts/release_metadata.py").read_bytes())
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "3.1.0a1"\n')
    package = tmp_path / "python/openkl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "3.1.0a1"\n')
    result = subprocess.run([sys.executable, str(script), "--tag", "v3.1.0a1"],
                            check=True, capture_output=True, text=True)
    assert "prerelease=True" in result.stdout


def test_lakehouse_missing_arrow_reports_optional_extra(monkeypatch):
    import openkl.storage.lakehouse as lakehouse
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match=r"openkl\[cloud\]"):
        lakehouse._arrow_modules()

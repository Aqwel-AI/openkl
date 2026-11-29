"""Reject incomplete source archives and wheels with multiple native ABIs."""
import argparse
from pathlib import Path, PurePosixPath
import tarfile
import zipfile

NATIVE_SUFFIXES = (".so", ".pyd", ".dll", ".dylib")
WORKFLOW_MODULES = ("__init__", "_utils", "quality", "cleaning", "events", "comparison", "features",
                    "reports", "pipeline", "relationships", "history", "batch", "monitoring", "uncertainty")


def validate(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        extensions = [name for name in names if name.startswith("openkl/_openkl") and name.endswith((".so", ".pyd"))]
        if len(extensions) != 1:
            raise ValueError(f"Wheel must contain exactly one native extension: {extensions}")
        for required in ("openkl/__init__.py", "openkl/py.typed", "openkl/__init__.pyi", "openkl/tui.py",
                         "openkl/core/dataframe.pyi", "openkl/core/series.pyi",
                         "openkl/storage/dataset.py", "openkl/storage/_dataset_worker.py",
                         "openkl/analytics/diagnostics.py",
                         *(f"openkl/analytics/custom/{module}.py" for module in WORKFLOW_MODULES)):
            if required not in names:
                raise ValueError(f"Wheel missing {required}")
    else:
        with tarfile.open(path, "r:gz") as archive:
            names = [str(PurePosixPath(name).relative_to(PurePosixPath(name).parts[0])) for name in archive.getnames()]
        for required in ("CMakeLists.txt", "setup.py", "pyproject.toml", "LICENSE", "NOTICE", "README.rst",
                         "docs/getting_started.rst", "docs/API_STABILITY.rst", "docs/release_0_1_0.rst",
                         "python/bindings.cpp",
                         "scripts/qualify_disk_dataset.py", "scripts/Dockerfile.disk-qualification",
                         "tests/typing/core_api.py",
                         "include/openkl/compute/ndarray.hpp", "include/openkl/analytics/workflow.hpp",
                         "src/core/numeric_text.cpp", "src/core/cpu_engine.cpp", "src/metal/metal_engine.mm",
                         "src/cuda/cuda_engine.cu", "src/hip/hip_engine.hip", "tests/cpp/test_device_runtime.cpp",
                         "tests/cpp/test_backend_parity.cpp", "benchmarks/bench_cpu_reductions.cpp"):
            if required not in names:
                raise ValueError(f"Source archive missing {required}")
        for required in ("examples/11_custom_data_workflows.py", "examples/12_reusable_audited_workflows.py",
                         "python/openkl/analytics/diagnostics.py",
                         *(f"python/openkl/analytics/custom/{module}.py" for module in WORKFLOW_MODULES)):
            if required not in names:
                raise ValueError(f"Source archive missing {required}")
        forbidden = [name for name in names if name.endswith(NATIVE_SUFFIXES) or name.startswith("markdown/")]
        if forbidden:
            raise ValueError(f"Source archive contains local/binary files: {forbidden}")
    print(f"Validated {path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="+", type=Path)
    for path in parser.parse_args().artifacts:
        validate(path)


if __name__ == "__main__":
    main()

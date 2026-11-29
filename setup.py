import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py


def remove_stale_native_extensions(build_lib):
    """Keep cached extension ABIs out of wheels built for another Python."""
    package = Path(build_lib) / "openkl"
    if not package.is_dir():
        return
    for candidate in package.glob("_openkl*"):
        if candidate.is_file() and candidate.suffix in {".so", ".pyd", ".dll", ".dylib"}:
            candidate.unlink()


class CMakeAwareBuildPy(build_py):
    def run(self):
        remove_stale_native_extensions(self.build_lib)
        super().run()

class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def build_extension(self, ext):
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        import pybind11

        # Build for this interpreter into setuptools' staging directory. Never
        # reuse a checkout's binaries: their ABI, architecture, or code may differ.
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        build_temp = Path(self.build_temp).resolve() / ext.name / sys.implementation.cache_tag
        build_temp.mkdir(parents=True, exist_ok=True)
        generator = (["-G", "Ninja"] if os.name != "nt" and shutil.which("ninja")
                     and not os.environ.get("CMAKE_GENERATOR") else [])
        cmake_args = shlex.split(os.environ.get("CMAKE_ARGS", "")) + [
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
            "-DPYBIND11_FINDPYTHON=ON",
            f"-DOPENKL_PYTHON_OUTPUT_DIR={output.parent}",
        ]
        if sys.platform == "darwin":
            architectures = re.findall(r"-arch\s+(\S+)", os.environ.get("ARCHFLAGS", ""))
            if architectures:
                cmake_args.append("-DCMAKE_OSX_ARCHITECTURES=" + ";".join(architectures))
        parallel = int(self.parallel or os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or min(4, os.cpu_count() or 2))
        if parallel < 1:
            raise ValueError("Build parallelism must be at least 1")
        subprocess.check_call(["cmake", "-S", ext.sourcedir, "-B", str(build_temp)] + generator + cmake_args)
        subprocess.check_call(["cmake", "--build", str(build_temp), "--config", "Release",
                               "--target", "_openkl", "--parallel", str(parallel)])
        if not output.is_file():
            raise RuntimeError(f"CMake did not produce the expected native extension: {output}")

setup(
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    include_package_data=False,
    package_data={"openkl": ["py.typed", "__init__.pyi", "core/*.pyi"]},
    zip_safe=False,
    ext_modules=[CMakeExtension("openkl._openkl")],
    cmdclass={"build_ext": CMakeBuild, "build_py": CMakeAwareBuildPy},
)

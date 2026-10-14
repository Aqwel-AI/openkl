import os
import subprocess
import sys
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext

class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def build_extension(self, ext):
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        import glob
        import shutil

        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        cfg = "Release"

        # Copy built module if already exists (e.g. from cmake build step)
        pattern = os.path.join(ext.sourcedir, "python", "openkl", "_openkl*.so")
        built_modules = glob.glob(pattern)

        if not built_modules:
            cmake_args = [
                f"-DCMAKE_BUILD_TYPE={cfg}",
                f"-DPython3_EXECUTABLE={sys.executable}",
            ]

            build_temp = os.path.join(self.build_temp, ext.name)
            os.makedirs(build_temp, exist_ok=True)

            generator_args = ["-G", "Ninja"] if shutil.which("ninja") else []
            subprocess.check_call(["cmake", ext.sourcedir] + generator_args + cmake_args, cwd=build_temp)
            subprocess.check_call(["cmake", "--build", ".", "--config", cfg, "-j", str(os.cpu_count() or 2)], cwd=build_temp)

            built_modules = glob.glob(pattern)

        if built_modules:
            os.makedirs(extdir, exist_ok=True)
            for m in built_modules:
                shutil.copy(m, extdir)

setup(
    name="openkl",
    version="0.1.0",
    package_dir={"": "python"},
    packages=find_packages(where="python"),
    entry_points={
        "console_scripts": [
            "openkl=openkl.cli:main",
        ],
    },
    ext_modules=[CMakeExtension("openkl._openkl")],
    cmdclass={"build_ext": CMakeBuild},
)

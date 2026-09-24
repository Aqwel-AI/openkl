import os
import subprocess
import sys
from setuptools import setup, Extension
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

        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        cfg = "Release"

        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={cfg}",
            f"-DPython3_EXECUTABLE={sys.executable}",
        ]

        build_temp = os.path.join(self.build_temp, ext.name)
        os.makedirs(build_temp, exist_ok=True)

        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=build_temp)
        subprocess.check_call(["cmake", "--build", ".", "--config", cfg], cwd=build_temp)

        # Copy built module to extension target directory
        import glob
        pattern = os.path.join(ext.sourcedir, "python", "openkl", "_openkl*.so")
        built_modules = glob.glob(pattern)
        if built_modules:
            os.makedirs(extdir, exist_ok=True)
            import shutil
            for m in built_modules:
                shutil.copy(m, extdir)

setup(
    name="openkl",
    version="0.1.0",
    package_dir={"": "python"},
    packages=["openkl"],
    ext_modules=[CMakeExtension("openkl._openkl")],
    cmdclass={"build_ext": CMakeBuild},
)

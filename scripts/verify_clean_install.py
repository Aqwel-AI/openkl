"""Build/install a release artifact into a disposable environment and test it."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

from validate_distribution import validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, help="Existing wheel or source archive; defaults to building an sdist")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    artifact = args.artifact.resolve() if args.artifact else None
    with tempfile.TemporaryDirectory(prefix="openkl-clean-install-") as temporary:
        work = Path(temporary)
        venv.create(work / "venv", with_pip=True)
        python = work / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*command):
            subprocess.run([str(python), *map(str, command)], check=True, cwd=work)

        if artifact is None:
            run("-m", "pip", "install", "build")
            run("-m", "build", "--sdist", "--outdir", work / "dist", root)
            artifact, = (work / "dist").glob("*.tar.gz")
        validate(artifact)
        if artifact.suffix != ".whl":
            run("-m", "pip", "wheel", "--no-deps", artifact, "--wheel-dir", work / "wheels")
            artifact, = (work / "wheels").glob("*.whl")
            validate(artifact)
        run("-m", "pip", "install", artifact)
        run("-I", root / "scripts/release_smoke.py", "--source-root", root)


if __name__ == "__main__":
    main()

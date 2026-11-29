"""Validate release identity without depending on ignored local Markdown."""
import argparse
import ast
import os
from pathlib import Path
import re

from packaging.version import Version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', (root / "pyproject.toml").read_text())
    if match is None:
        raise SystemExit("pyproject.toml is missing a version string")
    version = match.group(1)
    parsed = Version(version)
    tree = ast.parse((root / "python/openkl/__init__.py").read_text())
    exported = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets))
    if version != exported:
        raise SystemExit(f"Package version {version} differs from runtime version {exported}")
    if args.tag and args.tag != "v" + version:
        raise SystemExit(f"Release tag {args.tag!r} must match v{version}")
    prerelease = parsed.is_prerelease or parsed.is_devrelease
    print(f"OpenKL {version}; prerelease={prerelease}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
            stream.write(f"version={version}\nprerelease={str(prerelease).lower()}\n")


if __name__ == "__main__":
    main()

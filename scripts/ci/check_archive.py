#!/usr/bin/env python3
"""Extract a release archive and smoke-test that binary, never a build-tree binary."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve()
    examples = Path(__file__).resolve().parents[2] / "examples/batch-integrations"
    smoke = examples / "smoke.py"
    with tempfile.TemporaryDirectory(prefix="meld-archive-") as directory:
        binary = Path(directory) / ("meld.exe" if archive.suffix == ".zip" else "meld")
        # Copy only the expected root member: no arbitrary archive paths are extracted.
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as package, package.open(binary.name) as source:
                with binary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
        else:
            with tarfile.open(archive, "r:gz") as package:
                source = package.extractfile(binary.name)
                if source is None:
                    raise ValueError("Archive binary is not a regular file")
                with source, binary.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
        binary.chmod(0o755)
        subprocess.run([str(binary), "--version"], cwd=directory, check=True)
        subprocess.run(
            ["cargo", "build", "--locked", "--manifest-path", str(examples / "command/Cargo.toml")],
            cwd=directory, check=True,
        )
        command = examples / "command/target/debug" / (
            "melder-arrow-command-example.exe" if sys.platform == "win32"
            else "melder-arrow-command-example"
        )
        subprocess.run(
            [sys.executable, str(smoke), str(binary), "--command", str(command)],
            cwd=directory, check=True,
        )


if __name__ == "__main__":
    main()

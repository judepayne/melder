#!/usr/bin/env python3
"""Exercise local host packaging in CI using the release archive acceptance gate."""
from pathlib import Path
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def main():
    root = Path(__file__).resolve().parents[2]
    binary = root / "target/release" / ("meld.exe" if os.name == "nt" else "meld")
    with tempfile.TemporaryDirectory(prefix="meld-package-") as directory:
        if os.name == "nt":
            archive = Path(directory) / "meld.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
                package.write(binary, binary.name)
        else:
            archive = Path(directory) / "meld.tar.gz"
            with tarfile.open(archive, "w:gz") as package:
                package.add(binary, arcname=binary.name)
        subprocess.run([sys.executable, str(root / "scripts/ci/check_archive.py"), str(archive)], check=True)


if __name__ == "__main__":
    main()

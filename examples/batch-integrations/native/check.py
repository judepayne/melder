#!/usr/bin/env python3
"""Locked external-consumer parity and dependency gate, using private build state."""
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "Cargo.toml"


def run(*args, cwd):
    command = ["cargo", *args, "--manifest-path", str(MANIFEST)]
    result = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    if args[0] != "tree":
        print(result.stdout, end="")
    if result.returncode:
        print(result.stderr, end="")
        raise SystemExit(result.returncode)
    return result.stdout


with tempfile.TemporaryDirectory(prefix="melder-native-cwd-") as cwd:
    # Keep target and invocation cwd outside the checkout/Dropbox. Override to
    # reuse a private target, never the repository's normal Cargo target.
    target = os.environ.get("NATIVE_TARGET_DIR", "/tmp/melder-native-example-private-target")
    for features in [[], ["--no-default-features"]]:
        tree = run("tree", "--locked", *features, "--prefix", "none", "--format", "{p}", cwd=cwd)
        packages = {line.split()[0] for line in tree.splitlines() if line.strip()}
        forbidden = {p for p in packages if p == "parquet" or p.startswith("arrow") or p.startswith("pyo3")}
        if forbidden:
            raise SystemExit(f"Unexpected integration dependencies: {sorted(forbidden)}")
        run("run", "--locked", *features, "--target-dir", target, cwd=cwd)
    run("fmt", "--check", cwd=cwd)
print("PASS default/minimal dependency and native parity gates from external cwd")

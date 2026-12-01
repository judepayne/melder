#!/usr/bin/env python3
"""Complete the fixed private snapshot and launch fresh verified evidence capture."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path.cwd()
dst = Path('/tmp/melder-io-verified-ixgcd3o9')
evidence = root / 'benchmarks/batch/io_connectors/phase2/evidence/verified'
paths = set(subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0'))
paths.update(subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z', 'src', 'tests']).decode().split('\0'))
manifest = {}
for name in sorted(paths):
    if not name or not (root / name).is_file():
        continue
    target = dst / name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, target)
    manifest[name] = hashlib.sha256(target.read_bytes()).hexdigest()
(evidence / 'source-snapshot.json').write_text(json.dumps(dict(source=str(dst), files=manifest, git_status=subprocess.check_output(['git', 'status', '--short']).decode(), note='Initial copy timed out copying unrelated untracked target directories; preserved copied sources and completed missing tracked files before build.'), indent=2) + '\n')
with open('/tmp/melder-phase2-verified-driver.log', 'w') as log:
    child = subprocess.Popen([sys.executable, str(evidence.parent.parent / 'acceptance.py'), '--source', str(dst), '--label', 'verified', '--compare', str(evidence.parent / 'baseline')], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(child.pid, flush=True)

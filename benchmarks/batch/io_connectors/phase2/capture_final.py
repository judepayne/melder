#!/usr/bin/env python3
"""Archive tracked and untracked production sources, then capture final serial matrix."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pyarrow

root = Path.cwd()
dst = Path(tempfile.mkdtemp(prefix='melder-io-final-', dir='/tmp'))
paths = set(subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0'))
paths.update(subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '-z', 'src']).decode().split('\0'))
manifest = {}
for name in sorted(paths):
    if not name or not (root / name).is_file():
        continue
    target = dst / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / name, target)
    manifest[name] = hashlib.sha256(target.read_bytes()).hexdigest()
evidence = root / 'benchmarks/batch/io_connectors/phase2/evidence/final'
evidence.mkdir(parents=True, exist_ok=True)
(evidence / 'source-snapshot.json').write_text(json.dumps(dict(source=str(dst), files=manifest, python=sys.executable, pyarrow=pyarrow.__version__, git_status=subprocess.check_output(['git', 'status', '--short']).decode()), indent=2) + '\n')
print(dst, flush=True)
subprocess.run([sys.executable, str(evidence.parent.parent / 'acceptance.py'), '--source', str(dst), '--label', 'final', '--compare', str(evidence.parent / 'baseline')], check=True)
subprocess.run([sys.executable, str(evidence.parent.parent / 'analyze.py'), str(evidence)], check=True)

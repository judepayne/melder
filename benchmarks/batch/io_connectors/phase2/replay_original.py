#!/usr/bin/env python3
"""Exact frozen-history replay into a fresh evidence label (no normalization)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from acceptance import snapshot, save

p = argparse.ArgumentParser()
p.add_argument('label')
args = p.parse_args()
root = Path(__file__).resolve().parent
base = root / 'evidence/baseline'
ev = root / 'evidence' / args.label
env = json.loads((ev / 'environment.json').read_text())
old_env = json.loads((base / 'environment.json').read_text())
binary = Path(env['target']) / 'release/meld'
results = {}
for key, old in json.loads((base / 'results.json').read_text()).items():
    if len(old.get('logs', [])) != 1:
        continue
    original = Path(old_env['work']) / key / old['logs'][0]
    case = Path(env['work']) / key
    archive = case / 'original-baseline-history'
    archive.mkdir(exist_ok=True)
    hashes = {}
    for f in original.parent.iterdir():
        if f.is_file() and '.ndjson' in f.name:
            shutil.copy2(f, archive / f.name)
            hashes[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    dest = case / 'baseline-replay'
    cfg = case / 'baseline-replay.yaml'
    config = (case / 'config.yaml').read_text().split('output:\n')[0] + 'output:\n'
    sinks = key.split('-')[3]
    for kind, setting, name in [('csv', 'csv_dir_path', 'csv'), ('parquet', 'parquet_dir_path', 'parquet'), ('sqlite', 'db_path', 'output.sqlite')]:
        if sinks in (kind, 'combined'):
            config += f'  {setting}: {dest / name}\n'
    config += f'live:\n  match_log_path: {archive / original.name}\n'
    cfg.write_text(config)
    command = [str(binary), 'export', '-c', str(cfg), '-o', str(dest / 'csv')]
    run = subprocess.run(command, cwd=case, capture_output=True, text=True)
    actual = json.loads(json.dumps(snapshot(dest)))
    expected = old['historical']['snapshot']
    differences = {k: {'expected': expected.get(k), 'actual': actual.get(k)} for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)}
    results[key] = dict(exit=run.returncode, argv=command, log_hashes=hashes, differences=differences, stderr=run.stderr)
    save(ev / 'baseline-replay.json', results)
print(json.dumps(dict(replays=len(results), failed=sum(r['exit'] != 0 for r in results.values()), changed=sum(bool(r['differences']) for r in results.values()))))

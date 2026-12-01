#!/usr/bin/env python3
"""Replay original archived baseline segments with the fixed candidate; exact inventory."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from acceptance import snapshot, save

root = Path(__file__).resolve().parent
ev = root / 'evidence/verified'
# Serial follow-up: do not compete with the matrix.
while not (ev / 'sha256.json').exists():
    time.sleep(10)
subprocess.run([sys.executable, str(root / 'analyze.py'), str(ev)], check=True)
env = json.loads((ev / 'environment.json').read_text())
base_env = json.loads((root / 'evidence/baseline/environment.json').read_text())
base = json.loads((root / 'evidence/baseline/results.json').read_text())
candidate = json.loads((ev / 'results.json').read_text())
binary = Path(env['target']) / 'release/meld'
replays = {}
for key, old in base.items():
    if len(old.get('logs', [])) != 1:
        continue
    original = Path(base_env['work']) / key / old['logs'][0]
    case = Path(env['work']) / key
    archive = case / 'original-baseline-history'
    archive.mkdir(exist_ok=True)
    hashes = {}
    for p in original.parent.iterdir():
        if p.is_file() and '.ndjson' in p.name:
            shutil.copy2(p, archive / p.name)
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    dest = case / 'baseline-replay'
    config = (case / 'config.yaml').read_text().split('output:\n')[0]
    sinks = key.split('-')[3]
    config += 'output:\n'
    if sinks in ('csv', 'combined'):
        config += f'  csv_dir_path: {dest}/csv\n'
    if sinks in ('parquet', 'combined'):
        config += f'  parquet_dir_path: {dest}/parquet\n'
    if sinks in ('sqlite', 'combined'):
        config += f'  db_path: {dest}/output.sqlite\n'
    config += f'live:\n  match_log_path: {archive / original.name}\n'
    cfg = case / 'baseline-replay.yaml'
    cfg.write_text(config)
    argv = [str(binary), 'export', '-c', str(cfg), '-o', str(dest / 'csv')]
    start = time.monotonic()
    p = subprocess.run(argv, cwd=case, capture_output=True, text=True)
    (ev / (key + '-baseline-replay.stdout')).write_text(p.stdout)
    (ev / (key + '-baseline-replay.stderr')).write_text(p.stderr)
    # Canonicalize Python PRAGMA tuples to the JSON arrays used in archived evidence.
    actual = json.loads(json.dumps(snapshot(dest)))
    expected = old['historical']['snapshot']
    delta = {t: {'expected': expected.get(t), 'actual': actual.get(t)} for t in sorted(expected.keys() | actual.keys()) if expected.get(t) != actual.get(t)}
    replays[key] = dict(exit=p.returncode, argv=argv, seconds=time.monotonic()-start, archived_log_hashes=hashes, snapshot=actual, differences=delta)
    save(ev / 'baseline-replay.json', replays)
# Full exact expected/actual values include metadata, field values, and ranks.
deltas = {}
for key, value in candidate.items():
    for phase in ('run', 'current', 'historical'):
        a, b = base[key].get(phase, {}), value.get(phase, {})
        if phase != 'run':
            a, b = a.get('snapshot', {}), b.get('snapshot', {})
        delta = {t: {'expected': a.get(t), 'actual': b.get(t)} for t in sorted(a.keys() | b.keys()) if a.get(t) != b.get(t)}
        if delta:
            deltas[key + ':' + phase] = delta
save(ev / 'exact-diagnosis.json', deltas)
src = json.loads((ev / 'source-snapshot.json').read_text())
source_mismatches = [n for n, digest in src['files'].items() if hashlib.sha256((Path(src['source']) / n).read_bytes()).hexdigest() != digest]
summary = dict(cases=len(candidate), failed_runs=sum(v['exit'] != 0 for v in candidate.values()), changed_case_phases=len(deltas), changed_tables=sum(len(d) for d in deltas.values()), original_baseline_replays=len(replays), failed_replays=sum(v['exit'] != 0 for v in replays.values()), replay_changed_cases=sum(bool(v['differences']) for v in replays.values()), source_hash_mismatches=source_mismatches, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), recorded_binary_sha256=env['binary_sha256'])
save(ev / 'verified-summary.json', summary)
save(ev / 'sha256.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ev.iterdir() if p.is_file() and p.name != 'sha256.json'})
print(json.dumps(summary, indent=2), flush=True)

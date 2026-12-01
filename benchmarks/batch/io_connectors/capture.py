#!/usr/bin/env python3
"""Private native baseline capture; run from repository root. No connector implementation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('BASELINE_SOURCE', '/tmp/melder-io-baseline.r3Ce1t'))
TARGET = Path(os.environ.get('BASELINE_TARGET', '/tmp/melder-io-baseline.r3Ce1t-private-target'))
WORK = Path(tempfile.mkdtemp(prefix='melder-io-evidence-'))
EVIDENCE = ROOT / 'evidence'
if EVIDENCE.exists():
    shutil.rmtree(EVIDENCE)  # Only this capture's owned evidence; avoid stale timestamped logs.
EVIDENCE.mkdir()
commands = []

def run(label, args, cwd=WORK, expected=0):
    p = subprocess.run([str(x) for x in args], cwd=cwd, capture_output=True, text=True)
    commands.append({'label': label, 'argv': [str(x) for x in args], 'cwd': str(cwd), 'exit': p.returncode})
    (EVIDENCE / (label + '.stdout')).write_text(p.stdout)
    (EVIDENCE / (label + '.stderr')).write_text(p.stderr)
    if p.returncode != expected:
        raise RuntimeError(f'{label}: expected exit {expected}, got {p.returncode}: {p.stderr[-2000:]}')

run('build', ['cargo', 'build', '--locked', '--release', '--manifest-path', SOURCE / 'Cargo.toml', '--target-dir', TARGET])
binpath = TARGET / 'release/meld'
run('rustc', ['rustc', '-Vv'])
run('cargo', ['cargo', '-V'])
fixtures = ROOT / 'fixtures'
fixtures.mkdir(exist_ok=True)
(fixtures / 'a.csv').write_text('a_id,name,country\na1,Alpha Trading,GB\na2,Beta Holdings,US\na3,Gamma Limited,FR\na4,Unused Entity,DE\n')
(fixtures / 'b.csv').write_text('b_id,name,country\nb1,Alpha Trading,GB\nb2,Beta Holding,US\nb3,Gamma Other,FR\nb4,Zzzzzzzzzz,JP\n')
for strategy in ('graph', 'greedy'):
    base = WORK / strategy
    base.mkdir()
    config = f'''job:
  name: native_phase1_{strategy}
datasets:
  a:
    path: {fixtures / 'a.csv'}
    id_field: a_id
  b:
    path: {fixtures / 'b.csv'}
    id_field: b_id
cross_map:
  backend: local
  path: {base / 'crossmap.csv'}
  a_id_field: a_id
  b_id_field: b_id
embeddings:
  model: all-MiniLM-L6-v2
  a_cache_dir: {base / 'cache-a'}
  b_cache_dir: {base / 'cache-b'}
vector_backend: flat
blocking:
  enabled: true
  operator: and
  fields:
    - field_a: country
      field_b: country
top_n: 4
bm25_fields:
  - field_a: name
    field_b: name
match_fields:
  - method: bm25
    weight: 0.0
  - field_a: name
    field_b: name
    method: fuzzy
    scorer: ratio
    weight: 0.8
  - field_a: country
    field_b: country
    method: exact
    weight: 0.2
thresholds:
  auto_match: 0.90
  review_floor: 0.60
batch:
  assignment:
    strategy: {strategy}
scoring_log:
  enabled: true
  compression: none
output:
  csv_dir_path: {base / 'output'}
  db_path: {base / 'output.sqlite'}
'''
    cfg = base / 'config.yaml'
    cfg.write_text(config)
    (fixtures / (strategy + '.yaml.template')).write_text(config.replace(str(fixtures), '${FIXTURES}').replace(str(base), '${RUN}'))
    run(strategy + '-validate', [binpath, 'validate', '-c', cfg])
    run(strategy + '-dry-run', [binpath, 'run', '-c', cfg, '--dry-run'])
    (EVIDENCE / (strategy + '-dry-run-files.json')).write_text(json.dumps(sorted(str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()), indent=2))
    run(strategy + '-failed-export', [binpath, 'export', '-c', cfg, '-o', base / 'missing-export'], expected=1)
    run(strategy + '-limit', [binpath, 'run', '-c', cfg, '--limit', '1'])
    if (base / 'output').exists():
        shutil.copytree(base / 'output', EVIDENCE / (strategy + '-limit-output'), dirs_exist_ok=True)
    # Fresh paths avoid resolved-record reuse from the limit exercise.
    full = base / 'full'
    full.mkdir()
    cfg.write_text(config.replace(str(base), str(full)))
    run(strategy + '-run', [binpath, 'run', '-c', cfg])
    run(strategy + '-export-without-log-selection', [binpath, 'export', '-c', cfg, '-o', full / 'unselected-export'], expected=1)
    logs = [p for p in (full / 'output').glob('*.ndjson') if '.scoring_log.' not in p.name]
    assert len(logs) == 1, logs
    cfg.write_text(cfg.read_text() + f'\nlive:\n  match_log_path: {logs[0]}\n')
    run(strategy + '-completed-export', [binpath, 'export', '-c', cfg, '-o', full / 'export'])
    for name in ('output', 'export'):
        if (full / name).exists():
            shutil.copytree(full / name, EVIDENCE / (strategy + '-' + name), dirs_exist_ok=True)
    if (full / 'output.sqlite').exists():
        import sqlite3
        db = sqlite3.connect(full / 'output.sqlite')
        tables = [r[0] for r in db.execute("select name from sqlite_master where type='table' order by name")]
        dump = {t: db.execute('select * from "' + t + '"').fetchall() for t in tables}
        (EVIDENCE / (strategy + '-sqlite.json')).write_text(json.dumps(dump, indent=2))
    golden = ROOT / 'golden' / strategy
    golden.mkdir(parents=True, exist_ok=True)
    for name in ('relationships.csv', 'unmatched.csv', 'candidate_edges.csv', 'field_scores.csv'):
        original = full / 'output' / name
        exported = full / 'export' / name
        if original.exists():
            with original.open() as f:
                rows = list(csv.reader(f))
            with exported.open() as f:
                exported_rows = list(csv.reader(f))
            assert rows[0] == exported_rows[0] and sorted(rows[1:]) == sorted(exported_rows[1:]), name
            with (golden / name).open('w', newline='') as f:
                writer = csv.writer(f, lineterminator='\n')
                writer.writerow(rows[0])
                writer.writerows(sorted(rows[1:]))
    # A deliberately truncated graph log exercises incomplete-publication export rejection.
    if strategy == 'graph':
        logs = [p for p in (full / 'output').glob('*.ndjson') if '.scoring_log.' not in p.name]
        for log in logs:
            lines = log.read_text().splitlines(True)
            if any('batch_assignment_completed' in line for line in lines):
                log.write_text(''.join(line for line in lines if 'batch_assignment_completed' not in line))
                run('graph-incomplete-export', [binpath, 'export', '-c', cfg, '-o', full / 'incomplete-export'], expected=1)
                break

(EVIDENCE / 'commands.json').write_text(json.dumps(commands, indent=2))
(EVIDENCE / 'environment.json').write_text(json.dumps({'source': str(SOURCE), 'target': str(TARGET), 'work': str(WORK), 'platform': platform.platform(), 'binary_sha256': hashlib.sha256(binpath.read_bytes()).hexdigest(), 'lock_sha256': hashlib.sha256((SOURCE / 'Cargo.lock').read_bytes()).hexdigest()}, indent=2))
hashes = {}
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and p.name != 'sha256.json':
        hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
(ROOT / 'sha256.json').write_text(json.dumps(hashes, indent=2) + '\n')
print([(c['label'], c['exit']) for c in commands])

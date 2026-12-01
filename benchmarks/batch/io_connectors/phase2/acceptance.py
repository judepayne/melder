#!/usr/bin/env python3
"""Serial private acceptance capture. Requires pyarrow for Parquet inspection."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT.parent / 'fixtures'
TABLES = ('relationships', 'unmatched', 'candidate_edges', 'field_scores')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def snapshot(base):
    import pyarrow.parquet as pq
    result = {}
    for suffix in ('csv', 'parquet'):
        for table in TABLES:
            p = base / suffix / (table + '.' + suffix)
            if not p.exists():
                continue
            if suffix == 'csv':
                with p.open(newline='') as f:
                    reader = csv.DictReader(f)
                    rows = list(reader)
                    schema = reader.fieldnames
            else:
                t = pq.read_table(p)
                schema = str(t.schema)
                rows = t.to_pylist()
            result[suffix + '/' + table] = {'schema': schema, 'rows': sorted(rows, key=lambda r: json.dumps(r, sort_keys=True))}
    p = base / 'output.sqlite'
    if p.exists():
        with sqlite3.connect(p) as db:
            for (table,) in db.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%' order by name"):
                quoted = '"' + table.replace('"', '""') + '"'
                schema = db.execute('pragma table_info(' + quoted + ')').fetchall()
                cols = [r[1] for r in schema]
                rows = [dict(zip(cols, r)) for r in db.execute('select * from ' + quoted)]
                result['sqlite/' + table] = {'schema': schema, 'rows': sorted(rows, key=lambda r: json.dumps(r, sort_keys=True))}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--compare', type=Path)
    ap.add_argument('--skip-build', action='store_true')
    ap.add_argument('--resume', action='store_true', help='Reuse completed cases and private work from this label')
    ap.add_argument('--target', type=Path)
    args = ap.parse_args()
    source = args.source.resolve()
    target = args.target or Path('/tmp') / ('melder-phase2-target-' + args.label)
    work = Path(tempfile.mkdtemp(prefix='melder-phase2-', dir='/tmp'))
    evidence = ROOT / 'evidence' / args.label
    evidence.mkdir(parents=True, exist_ok=True)
    if args.resume:
        work = Path(json.loads((evidence / 'environment.json').read_text())['work'])
    commands = json.loads((evidence / 'commands.json').read_text()) if args.resume else []
    def run(label, argv, cwd=work):
        start = time.monotonic()
        p = subprocess.run(list(map(str, argv)), cwd=cwd, capture_output=True, text=True)
        entry = dict(label=label, argv=list(map(str, argv)), cwd=str(cwd), exit=p.returncode, seconds=time.monotonic()-start)
        commands.append(entry)
        (evidence / (label + '.stdout')).write_text(p.stdout)
        (evidence / (label + '.stderr')).write_text(p.stderr)
        save(evidence / 'commands.json', commands)
        return p.returncode
    if not args.skip_build:
        if run('build', ['cargo', 'build', '--locked', '--release', '--features', 'parquet-format', '--manifest-path', source / 'Cargo.toml', '--target-dir', target]):
            raise SystemExit('Build failed; see evidence/build.stderr')
    binary = target / 'release/meld'
    run('rustc', ['rustc', '-Vv'])
    save(evidence / 'environment.json', dict(source=str(source), target=str(target), work=str(work), platform=platform.platform(), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), lock_sha256=hashlib.sha256((source/'Cargo.lock').read_bytes()).hexdigest()))
    # Copy all native fixture inputs into private storage; no runtime IO in Dropbox.
    shutil.copytree(FIXTURES, work / 'fixtures', dirs_exist_ok=True)
    results = json.loads((evidence / 'results.json').read_text()) if args.resume else {}
    for strategy, backend, scoring, sinks, scenario in itertools.product(('graph', 'greedy'), ('memory', 'sqlite'), (False, True), ('csv', 'parquet', 'sqlite', 'combined'), ('full', 'limit', 'protected')):
        key = '-'.join((strategy, backend, 'evidence' if scoring else 'plain', sinks, scenario))
        if key in results:
            continue
        case = work / key
        if case.exists():
            shutil.rmtree(case)
        case.mkdir()
        template = (FIXTURES / (strategy + '.yaml.template')).read_text()
        config = template.split('output:\n')[0].replace('${FIXTURES}', str(work / 'fixtures')).replace('${RUN}', str(case))
        config = config.replace('enabled: true\n  compression:', 'enabled: ' + str(scoring).lower() + '\n  compression:')
        if backend == 'sqlite':
            config = config.replace('batch:\n', f'batch:\n  db_path: {case}/scratch.sqlite\n')
        if scenario == 'protected':
            (case / 'crossmap.csv').write_text('a_id,b_id\na4,b1\n')
        def outputs(dest, selected=sinks):
            text = 'output:\n'
            if selected in ('csv', 'combined'):
                text += f'  csv_dir_path: {dest}/csv\n'
            if selected in ('parquet', 'combined'):
                text += f'  parquet_dir_path: {dest}/parquet\n'
            if selected in ('sqlite', 'combined'):
                text += f'  db_path: {dest}/output.sqlite\n'
            return text
        cfg = case / 'config.yaml'
        cfg.write_text(config + outputs(case))
        argv = [binary, 'run', '-c', cfg]
        if scenario == 'limit':
            argv += ['--limit', '1']
        rc = run(key + '-run', argv, case)
        item = {'exit': rc, 'run': snapshot(case)}
        if not rc:
            logs = [p for p in case.rglob('*.ndjson') if 'scoring_log' not in p.name]
            item['logs'] = [str(p.relative_to(case)) for p in logs]
            if len(logs) == 1:
                # Export the exact just-completed segment, then replay a copied historical
                # segment with original basename. Keep evidence sidecars alongside it.
                for kind in ('current', 'historical'):
                    selected = logs[0]
                    if kind == 'historical':
                        history = case / 'history'
                        history.mkdir()
                        for p in selected.parent.iterdir():
                            if p.is_file() and ('.ndjson' in p.name):
                                shutil.copy2(p, history / p.name)
                        selected = history / selected.name
                    dest = case / kind
                    cfg.write_text(config + outputs(dest) + f'live:\n  match_log_path: {selected}\n')
                    erc = run(key + '-' + kind, [binary, 'export', '-c', cfg, '-o', dest / 'csv'], case)
                    item[kind] = {'exit': erc, 'snapshot': snapshot(dest)}
            else:
                item['export_limitation'] = 'Expected exactly one native batch log; export not attempted'
        results[key] = item
        save(evidence / 'results.json', results)
    if args.compare:
        old = json.loads((args.compare / 'results.json').read_text())
        def comparable(v):
            return {k: value for k, value in v.items() if k != 'logs'}
        changes = {k: {'baseline': old.get(k), 'candidate': v} for k, v in results.items() if comparable(old.get(k, {})) != comparable(v)}
        save(evidence / 'differences.json', changes)
    save(evidence / 'sha256.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence.iterdir() if p.is_file() and p.name != 'sha256.json'})
    print(json.dumps({'cases': len(results), 'failed_runs': sum(v['exit'] != 0 for v in results.values()), 'evidence': str(evidence), 'work': str(work)}))


if __name__ == '__main__':
    main()

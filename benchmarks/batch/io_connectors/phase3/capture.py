#!/usr/bin/env python3
"""Serial integration evidence. Raw data/builds live outside Dropbox."""
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

import psutil
import pyarrow as pa

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RESULTS = []


def save():
    (HERE / 'results.json').write_text(json.dumps(RESULTS, indent=2))


def run(argv, cwd, label):
    start = time.monotonic()
    out = cwd / (label + '.stdout')
    err = cwd / (label + '.stderr')
    parent_peak = child_peak = tree_peak = 0
    with out.open('wb') as stdout, err.open('wb') as stderr:
        p = subprocess.Popen(list(map(str, argv)), cwd=cwd, stdout=stdout, stderr=stderr)
        while p.poll() is None:
            try:
                parent = psutil.Process(p.pid)
                own = parent.memory_info().rss
                children = 0
                for child in parent.children(recursive=True):
                    try:
                        children += child.memory_info().rss
                    except psutil.Error:
                        pass
                parent_peak = max(parent_peak, own)
                child_peak = max(child_peak, children)
                tree_peak = max(tree_peak, own + children)
            except psutil.Error:
                pass
            time.sleep(.02)
    record = dict(label=label, argv=list(map(str, argv)), cwd=str(cwd), exit=p.returncode,
                  seconds=time.monotonic()-start, parent_rss=parent_peak,
                  children_aggregate_rss=child_peak, simultaneous_tree_rss=tree_peak,
                  stdout=out.read_text(errors='replace')[-12000:], stderr=err.read_text(errors='replace')[-12000:])
    RESULTS.append(record)
    save()
    return record


def main():
    free = shutil.disk_usage('/tmp').free
    if free < 12 * 1024**3:
        raise SystemExit('need 12 GiB free before private release builds')
    work = Path(tempfile.mkdtemp(prefix='melder-phase3-', dir='/tmp')).resolve()
    source = work / 'source'
    source.mkdir()
    # Snapshot dirty and untracked implementation, excluding build/cache/history.
    subprocess.run(['git', 'ls-files', '-co', '--exclude-standard', '-z'], cwd=REPO, stdout=(work / 'files').open('wb'), check=True)
    hashes = {}
    for name in set((work / 'files').read_bytes().decode().split('\0')):
        path = REPO / name
        # Include only build inputs, fixtures, and worked examples. In particular
        # never copy unrelated user files or alternate Cargo target directories.
        if not (name in {'Cargo.toml', 'Cargo.lock', 'build.rs'} or name.startswith(('src/', 'tests/', 'examples/', 'models/'))) or not path.is_file():
            continue
        dest = source / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (HERE / 'environment.json').write_text(json.dumps(dict(work=str(work), free_bytes=free,
        platform=platform.platform(), python=sys.version, pyarrow=pa.__version__, snapshot_sha256=hashes), indent=2))
    target = work / 'target'
    build = run(['cargo', 'build', '--locked', '--release', '--features', 'connector-ipc', '--target-dir', target], source, 'build')
    if build['exit']:
        return
    meld = target / 'release/meld'
    command_dir = source / 'examples/batch-integrations/command'
    compiled = run(['cargo', 'build', '--release', '--manifest-path', command_dir / 'Cargo.toml', '--target-dir', target], source, 'command-build')
    command = target / 'release/melder-arrow-command-example'
    python = source / 'examples/batch-integrations/python/sqlite_connector.py'
    # Instrumented bounded consumer wraps the actual strict helper, not the packaged transactional sink.
    wrapper = work / 'consume.py'
    wrapper.write_text('''import os,sys,time,json
sys.path.insert(0,sys.argv[1])
from melder_io_v1 import strict_batches
stats={'batches':0,'rows':0,'max_rows':0,'max_bytes':0}
for b in strict_batches(sys.stdin.buffer):
 stats['batches']+=1; stats['rows']+=b.num_rows
 stats['max_rows']=max(stats['max_rows'],b.num_rows); stats['max_bytes']=max(stats['max_bytes'],b.nbytes)
 time.sleep(float(sys.argv[3]))
 if sys.argv[4]=='fail':
  open(sys.argv[2],'w').write(json.dumps(stats)); sys.exit(7)
open(sys.argv[2],'w').write(json.dumps(stats))
''')
    for n in (256, 2048):
        data = work / f'data-{n}'
        data.mkdir()
        db = sqlite3.connect(data / 'input.sqlite')
        for side in ('a', 'b'):
            rows = [(f'{side}{i:06}', f'unique company {i:06}') for i in range(n)]
            db.execute(f'CREATE TABLE {side}(id TEXT,name TEXT)')
            db.executemany(f'INSERT INTO {side} VALUES (?,?)', rows)
            with (data / f'{side}.csv').open('w') as f:
                writer = csv.writer(f); writer.writerow(['id', 'name']); writer.writerows(rows)
            with (data / f'{side}.arrow').open('wb') as f:
                schema = pa.schema([('id', pa.string()), ('name', pa.string())])
                with pa.ipc.new_stream(f, schema) as writer:
                    for offset in range(0, n, 256):
                        chunk = rows[offset:offset+256]
                        writer.write_batch(pa.record_batch([pa.array([r[j] for r in chunk]) for j in range(2)], schema=schema))
        db.commit(); db.close()
        for scratch in (False, True):
            for evidence in (False, True):
                for multi in (False, True):
                    for trial in range(3):
                        modes = ['file', 'python', 'compiled'] if trial % 2 == 0 else ['compiled', 'python', 'file']
                        for mode in modes:
                            if mode == 'compiled' and compiled['exit']:
                                continue
                            label = f'n{n}-scratch{int(scratch)}-e{int(evidence)}-multi{int(multi)}-t{trial}-{mode}'
                            case = work / label; case.mkdir()
                            config = {'job': {'name':'phase3'}, 'datasets': {},
                                'cross_map': {'backend':'local','path':str(case/'crossmap.csv'),'a_id_field':'id','b_id_field':'id'},
                                'embeddings': {'model':'all-MiniLM-L6-v2','a_cache_dir':str(work/'unused-cache')},
                                'vector_backend':'flat', 'bm25_fields':[{'field_a':'name','field_b':'name'}],
                                'match_fields':[{'method':'bm25','weight':0.0},{'field_a':'name','field_b':'name','method':'exact','weight':1.0}],
                                'thresholds':{'auto_match':.9,'review_floor':.5},
                                'scoring_log':{'enabled':evidence},
                                'output':{'sinks':[]}}
                            if scratch: config['batch']={'db_path':str(case/'scratch.sqlite')}
                            for side in ('a','b'):
                                ds = {'id_field':'id'}
                                if mode == 'file': ds['path']=str(data/f'{side}.csv')
                                else: ds['source']={'command': [sys.executable,str(python),str(data/'input.sqlite')] if mode=='python' else [str(command),str(data/f'{side}.arrow')]}
                                config['datasets'][side]=ds
                            datasets = ['relationships'] + (['unmatched'] + (['candidate_edges','field_scores'] if evidence else []) if multi else [])
                            for dataset in datasets:
                                config['output']['sinks'].append({'dataset':dataset,'command':[sys.executable,str(python),str(case/f'{dataset}.sqlite')]})
                            # Additional delayed bounded consumer observes real dispatcher output.
                            config['output']['sinks'].append({'dataset':'relationships','command':[sys.executable,str(wrapper),str(python.parent),str(case/'counts.json'),'.02','ok']})
                            cfg = case/'job.json'; cfg.write_text(json.dumps(config))
                            result = run([meld,'run','--config',cfg],case,'run')
                            result['case']=label
                            if (case/'counts.json').exists(): result['counts']=json.loads((case/'counts.json').read_text())
                            tables = {}
                            for dataset in datasets:
                                path = case/f'{dataset}.sqlite'
                                if not path.exists(): continue
                                with sqlite3.connect(path) as db:
                                    if not db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchone(): continue
                                    columns = [r[1] for r in db.execute(f'PRAGMA table_info({dataset})') if r[1]!='run_id']
                                    rows = sorted(db.execute('SELECT '+','.join('"'+c+'"' for c in columns)+f' FROM {dataset}').fetchall(),key=repr)
                                    tables[dataset]={'columns':columns,'rows':len(rows),'sha256':hashlib.sha256(json.dumps(rows).encode()).hexdigest()}
                                    if dataset=='relationships': result['identity_correct']=len(rows)==n and all(r[columns.index('a_id')][1:]==r[columns.index('b_id')][1:] for r in rows)
                            result['tables']=tables; save()
                            # One deliberate partial delivery per backend, not in timing trials.
                            if n==256 and not evidence and not multi and trial==0 and mode=='python':
                                config['output']['sinks'][-1]['command'][-1]='fail'
                                cfg.write_text(json.dumps(config))
                                failed=run([meld,'run','--config',cfg],case,'sink-failure')
                                failed['case']=label; save()
    run([sys.executable, source/'examples/batch-integrations/smoke.py',meld,'--command',command],work,'packaged-smoke')
    run(['cargo','run','--release','--manifest-path',source/'examples/batch-integrations/native/Cargo.toml','--no-default-features','--target-dir',target],work,'native-smoke')

if __name__ == '__main__':
    main()

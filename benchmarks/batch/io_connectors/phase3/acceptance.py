#!/usr/bin/env python3
"""Read-only historical audit plus tiny existing-binary deterministic controls."""
import collections
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORK = Path('/private/tmp/melder-phase3-ih42nn5g')
RESULTS = json.loads((HERE/'results.json').read_text())
runs = [r for r in RESULTS if r['label'] == 'run']

def digest(rows):
    return hashlib.sha256(json.dumps(sorted(rows, key=repr)).encode()).hexdigest()

def table(path, name):
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
        cols = [r[1] for r in db.execute(f'pragma table_info({name})') if r[1] != 'run_id']
        if not cols:
            return []  # transactional helper omits tables for empty streams
        return db.execute('select '+','.join('"'+c+'"' for c in cols)+' from '+name).fetchall()

def evidence(case):
    logs = list(case.glob('*.scoring_log.ndjson.zst'))
    assert len(logs) == 1, (case, logs)
    lines = subprocess.check_output(['zstd','-dc',str(logs[0])], text=True)
    edges, fields = [], []
    for line in lines.splitlines():
        obj = json.loads(line)
        if obj['type'] != 'scored':
            continue
        for c in obj['candidates']:
            a,b = (c['matched_id'],obj['query_id']) if obj['query_side']=='b' else (obj['query_id'],c['matched_id'])
            edges.append((a,b,c['rank'],c['score']))
            fields.extend((a,b,f['field_a'],f['field_b'],f['method'],f['score'],f['weight']) for f in c['field_scores'])
    return edges,fields

audit = []
for r in runs:
    if 'candidate_edges' not in r['tables']:
        continue
    case = WORK/r['case']
    edges, fields = evidence(case)
    delivered = [table(case/(name+'.sqlite'),name) for name in ('candidate_edges','field_scores')]
    audit.append(dict(case=r['case'], edges=len(edges), fields=len(fields),
                      same_run_exact=[digest(x)==digest(y) for x,y in zip((edges,fields),delivered)],
                      rank_one=digest([e for e in edges if e[2]==1]),
                      nonwinner_scores=sorted(set(e[3] for e in edges if e[2]>1)),
                      evidence_digest=digest(edges)))
assert all(all(a['same_run_exact']) for a in audit)
controls={}
for n in (256,2048):
    for scratch in (0,1):
        rows=[a for a in audit if a['case'].startswith(f'n{n}-scratch{scratch}-') and a['case'].endswith('-file')]
        controls[f'n{n}-scratch{scratch}']=dict(file_trials=len(rows), distinct_full=len({a['evidence_digest'] for a in rows}),distinct_rank_one=len({a['rank_one'] for a in rows}))

# A singleton has no tied shortlist cutoff: identical evidence, three input paths.
import pyarrow as pa
control=WORK/'acceptance-singleton-v2'
control.mkdir(exist_ok=True)
with (control/'a.csv').open('w') as f: f.write('id,name\na000000,unique company 000000\n')
with (control/'b.csv').open('w') as f: f.write('id,name\nb000000,unique company 000000\n')
with sqlite3.connect(control/'input.sqlite') as db:
    for side in ('a','b'):
        db.execute(f'create table if not exists {side}(id text,name text)')
        db.execute(f'delete from {side}')
        db.execute(f'insert into {side} values (?,?)',(side+'000000','unique company 000000'))
for side in ('a','b'):
    batch=pa.record_batch([pa.array([side+'000000']),pa.array(['unique company 000000'])],names=['id','name'])
    with (control/(side+'.arrow')).open('wb') as f:
        with pa.ipc.new_stream(f,batch.schema) as writer: writer.write_batch(batch)
fixed=[]
for mode in ('file','python','compiled'):
    case=control/mode; case.mkdir(exist_ok=True)
    cfg=json.loads((WORK/'n256-scratch0-e1-multi1-t0-file/job.json').read_text())
    cfg['cross_map']['path']=str(case/'crossmap.csv')
    python=WORK/'source/examples/batch-integrations/python/sqlite_connector.py'
    for side in ('a','b'):
        cfg['datasets'][side]={'id_field':'id'}
        if mode=='file': cfg['datasets'][side]['path']=str(control/(side+'.csv'))
        else: cfg['datasets'][side]['source']={'command':[sys.executable,str(python),str(control/'input.sqlite')] if mode=='python' else [str(WORK/'target/release/melder-arrow-command-example'),str(control/(side+'.arrow'))]}
    cfg['output']['sinks']=[{'dataset':d,'command':[sys.executable,str(python),str(case/(d+'.sqlite'))]} for d in ('relationships','unmatched','candidate_edges','field_scores')]
    (case/'job.json').write_text(json.dumps(cfg))
    p=subprocess.run([str(WORK/'target/release/meld'),'run','--config',str(case/'job.json')],cwd=case,capture_output=True,text=True)
    (case/'stdout').write_text(p.stdout); (case/'stderr').write_text(p.stderr)
    assert p.returncode==0,p.stderr
    e,f=evidence(case)
    fixed.append(dict(mode=mode,authoritative=[digest(e),digest(f)],tables={d:digest(table(case/(d+'.sqlite'),d)) for d in ('relationships','unmatched','candidate_edges','field_scores')}))
assert all(f['tables']==fixed[0]['tables'] and f['authoritative']==fixed[0]['authoritative'] for f in fixed)
env=json.loads((HERE/'environment.json').read_text())
changed=[name for name,sha in env['snapshot_sha256'].items() if not (HERE.parents[3]/name).exists() or hashlib.sha256((HERE.parents[3]/name).read_bytes()).hexdigest()!=sha]
timings={}
for n in (256,2048):
    for scratch in (0,1):
        for mode in ('file','python','compiled'):
            rows=[r for r in runs if r['case'].startswith(f'n{n}-scratch{scratch}-') and r['case'].endswith('-'+mode)]
            timings[f'n{n}-scratch{scratch}-{mode}']={'count':len(rows),'median_s':statistics.median(r['seconds'] for r in rows),'min_s':min(r['seconds'] for r in rows),'max_s':max(r['seconds'] for r in rows)}
report=dict(same_run_audit=audit,repeated_file_controls=controls,fixed_evidence_control=fixed,snapshot_changed_files=changed,timings=timings,failures=[{k:r.get(k) for k in ('label','exit','stderr','stdout')} for r in RESULTS if r['exit']!=0])
(HERE/'acceptance.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k not in ('same_run_audit','failures')},indent=2))

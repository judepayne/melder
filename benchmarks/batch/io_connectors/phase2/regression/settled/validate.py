#!/usr/bin/env python3
"""Serial nontrivial follow-up; raw rows, logs and runtime files stay in /tmp.
Requires the verified matrix to have completed; never builds production binaries.
"""
import argparse, csv, hashlib, json, shutil, sqlite3, subprocess, tempfile, time
from pathlib import Path
import yaml
HERE=Path(__file__).resolve().parent
OLD=HERE.parent
ap=argparse.ArgumentParser();ap.add_argument('--binary',required=True);args=ap.parse_args()
verified=OLD.parent/'evidence/verified'
assert (verified/'results.json').exists(), 'verified matrix not yet available'
matrix=json.loads((verified/'results.json').read_text());assert len(matrix)>=96, 'matrix incomplete'
# Refuse overlap with compilation or acceptance timing.
ps=subprocess.check_output(['ps','-axo','command'],text=True)
assert not any(('cargo build' in s or 'cargo test' in s or 'acceptance.py --' in s) and not s.startswith('ps ') for s in ps.splitlines()), 'matrix/build/test still active'
prov=json.loads((OLD/'provenance.json').read_text());base=prov['baseline']['binary'];candidate=str(Path(args.binary).resolve())
environment=json.loads((verified/'environment.json').read_text())
assert hashlib.sha256(Path(candidate).read_bytes()).hexdigest()==environment['binary_sha256'], 'binary differs from verified matrix'
oldwork=Path(json.loads((OLD/'results.json').read_text())['work'])
work=Path(tempfile.mkdtemp(prefix='melder-settled-',dir='/tmp'));results=[];tables={};configs={};sink_checks={}
def rows(dest):
 out={}
 for f in (dest/'csv').glob('*.csv'):
  with f.open() as stream:out[f.name]=sorted(csv.DictReader(stream),key=lambda r:json.dumps(r,sort_keys=True))
 return out
def run(key,binary,cfg,command='run',extra=()):
 path=work/(key+'.yaml');path.write_text(yaml.safe_dump(cfg));argv=[binary,command,'-c',str(path),*map(str,extra)]
 start=time.monotonic();p=subprocess.run(['/usr/bin/time','-l',*argv],cwd=work,capture_output=True,text=True,timeout=600)
 (work/(key+'.stdout')).write_text(p.stdout);(work/(key+'.stderr')).write_text(p.stderr)
 import re
 rss=re.search(r'(\d+)\s+maximum resident set size',p.stderr)
 results.append(dict(key=key,argv=argv,exit=p.returncode,seconds=time.monotonic()-start,rss_bytes=int(rss[1]) if rss else None))
 dest=Path(cfg['output']['csv_dir_path']).parent;tables[key]=rows(dest)
 (work/(key+'.rows.json')).write_text(json.dumps(tables[key]))
 import pyarrow.parquet as pq
 sink_checks[key]={}
 for f in (dest/'parquet').glob('*.parquet'):
  data=pq.read_table(f).to_pylist();csv_data=tables[key].get(f.stem+'.csv',[])
  # Formatting differs between typed Parquet and text CSV; retain schemas/counts,
  # and compare endpoint sets independently of score formatting.
  endpoint=lambda rs:sorted((str(r.get('a_id','')),str(r.get('b_id',''))) for r in rs)
  sink_checks[key][f.stem]={'parquet_rows':len(data),'csv_rows':len(csv_data),'endpoint_equal':endpoint(data)==endpoint(csv_data)}
 return dest
for label,binary in [('baseline',base),('baseline-repeat',base),('candidate',candidate)]:
 for backend in ['memory','sqlite']:
  case=work/(label+'-'+backend);shutil.copytree(oldwork/f'baseline-file-False-{backend}',case,ignore=shutil.ignore_patterns('scored*','cold','warm','crossmap.csv','scratch.sqlite'))
  cfg=yaml.safe_load((oldwork/f'baseline-file-False-{backend}'/'scored.yaml').read_text())
  # Rewrite all paths rooted in original case, preserving shared fixture locations.
  original=str(oldwork/f'baseline-file-False-{backend}')
  cfg=yaml.safe_load(yaml.safe_dump(cfg).replace(original,str(case)))
  cfg['output']={'csv_dir_path':str(case/'out/csv'),'parquet_dir_path':str(case/'out/parquet'),'db_path':str(case/'out/output.sqlite')}
  if backend=='memory':
   # Use flat retrieval: same exact retrieval, no independent ANN construction.
   cfg['vector_backend']='flat'
  key=label+'-'+backend;configs[key]=cfg;dest=run(key,binary,cfg)
  for db in dest.glob('*.sqlite'):
   with sqlite3.connect(db) as conn:
    checks={'integrity':conn.execute('pragma integrity_check').fetchall(),'foreign_keys':conn.execute('pragma foreign_key_check').fetchall()}
   (work/(key+'.sqlite-check.json')).write_text(json.dumps(checks))
  if label=='baseline' and backend=='memory':
   logs=[p for p in (dest/'csv').glob('*.match_log_*.ndjson') if not p.name.startswith('scores.')]
   assert len(logs)==1,logs
   for export_label,export_binary in [('baseline-export',base),('candidate-export',candidate)]:
    export_cfg=dict(cfg);out=work/export_label
    export_cfg['live']={'match_log_path':str(logs[0])};export_cfg['output']={'csv_dir_path':str(out/'csv'),'parquet_dir_path':str(out/'parquet'),'db_path':str(out/'output.sqlite')}
    run(export_label,export_binary,export_cfg,'export',['-o',out/'csv'])
# Fair comparison with earlier CSV+Parquet-only scratch timings.
for label,binary in [('baseline',base),('candidate',candidate)]:
 cfg=yaml.safe_load(yaml.safe_dump(configs[label+'-sqlite']))
 Path(cfg['cross_map']['path']).unlink(missing_ok=True)
 Path(cfg['batch']['db_path']).unlink(missing_ok=True)
 out=work/(label+'-sqlite-no-db');cfg['output']={'csv_dir_path':str(out/'csv'),'parquet_dir_path':str(out/'parquet')}
 run(label+'-sqlite-no-db',binary,cfg)
# Embedding cold/warm: clone source fixtures but delete vector cache for cold.
for label,binary in [('baseline',base),('candidate',candidate)]:
 original=oldwork/'baseline-file-True-memory';case=work/(label+'-embedding');shutil.copytree(original,case,ignore=shutil.ignore_patterns('cold','warm','crossmap.csv','scored*','embedding-csv-parquet'))
 cfg=yaml.safe_load(yaml.safe_dump(yaml.safe_load((original/'config.yaml').read_text())).replace(str(original),str(case)))
 for cache_key in ['a_cache_dir','b_cache_dir']:
  cache=cfg.get('embeddings',{}).get(cache_key)
  if cache and Path(cache).is_relative_to(case):shutil.rmtree(cache,ignore_errors=True)
 for temperature in ['cold','warm']:
  Path(cfg['cross_map']['path']).unlink(missing_ok=True)
  key=label+'-embedding-'+temperature;out=case/temperature
  cfg['output']={'csv_dir_path':str(out/'csv'),'parquet_dir_path':str(out/'parquet'),'db_path':str(out/'output.sqlite')}
  run(key,binary,cfg)
comparisons=[]
for left,right in [('baseline-memory','baseline-repeat-memory'),('baseline-memory','candidate-memory'),('baseline-sqlite','candidate-sqlite'),('baseline-export','candidate-export'),('baseline-embedding-cold','candidate-embedding-cold'),('candidate-embedding-cold','candidate-embedding-warm')]:
 a,b=tables[left],tables[right];comparisons.append(dict(left=left,right=right,counts={left:{k:len(v) for k,v in a.items()},right:{k:len(v) for k,v in b.items()}},equal={k:a.get(k)==b.get(k) for k in a.keys()|b.keys()}))
(HERE/'results.json').write_text(json.dumps(dict(work=str(work),binary=candidate,sha256=hashlib.sha256(Path(candidate).read_bytes()).hexdigest(),runs=results,comparisons=comparisons,sink_checks=sink_checks),indent=2)+'\n')
print(work)

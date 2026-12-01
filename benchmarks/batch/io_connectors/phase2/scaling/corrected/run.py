import csv,hashlib,itertools,json,pathlib,subprocess,time,shutil,re,statistics,sqlite3
import pyarrow.parquet as pq
import yaml
H=pathlib.Path(__file__).resolve().parent;R=H.parents[5];meta=json.loads((H/'provenance.json').read_text());W=pathlib.Path(meta['work']); results=[]
print('free GiB',shutil.disk_usage(W).free/2**30,flush=True)
assert shutil.disk_usage(W).free>25*2**30
cfg0=yaml.safe_load(pathlib.Path('/tmp/melder-settled-7n5h39ux/candidate-sqlite.yaml').read_text())
inputs={}
for side in ['a','b']:
 src=R/f'benchmarks/data/dataset_{side}_100k.csv'
 for n in [10000,100000]:
  dest=W/f'{side}-{n}.csv'
  with src.open() as f,dest.open('w') as g:
   rows=csv.reader(f);out=csv.writer(g);out.writerow(next(rows));out.writerows(itertools.islice(rows,n))
  inputs[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
meta['input_sha256']=inputs;meta['free_start_bytes']=shutil.disk_usage(W).free;(H/'provenance.json').write_text(json.dumps(meta,indent=2))
def run(label,n,rep,sinks):
 case=W/f'full-{n}-{sinks}-{rep}-{label}';case.mkdir();cfg=yaml.safe_load(yaml.safe_dump(cfg0))
 for side in ['a','b']:cfg['datasets'][side]['path']=str(W/f'{side}-{n}.csv')
 cfg['batch']['db_path']=str(case/'scratch.sqlite');cfg['cross_map']['path']=str(case/'crossmap.csv')
 cfg['output']={'csv_dir_path':str(case/'csv')}
 if sinks=='all':cfg['output'].update(parquet_dir_path=str(case/'parquet'),db_path=str(case/'output.sqlite'))
 (case/'config.yaml').write_text(yaml.safe_dump(cfg))
 start=time.monotonic()
 with (case/'stdout').open('w') as o,(case/'stderr').open('w') as e:
  p=subprocess.run(['/usr/bin/time','-l','-o',str(case/'time'),meta['sources'][label]['binary'],'run','-c',str(case/'config.yaml')],stdout=o,stderr=e)
 wall=time.monotonic()-start
 err=(case/'stderr').read_text();timing=(case/'time').read_text()
 stages={k:float(v) for k,v in re.findall(r'SCALING (\w+) ([0-9.]+)',err)}
 rss=re.search(r'(\d+)\s+maximum resident set size',timing)
 tables={}
 for f in sorted((case/'csv').glob('*.csv')):
  with f.open() as stream:
   reader=csv.DictReader(stream);rows=sorted(json.dumps(r,sort_keys=True,separators=(',',':')) for r in reader)
   tables[f.name]={'rows':len(rows),'sha256':hashlib.sha256(('\n'.join(rows)).encode()).hexdigest(),'columns':reader.fieldnames}
 sink_tables={};fk_check=[]
 for f in sorted((case/'parquet').glob('*.parquet')):
  table=pq.read_table(f);rows=sorted(json.dumps(r,sort_keys=True,separators=(',',':'),default=str) for r in table.to_pylist());sink_tables['parquet/'+f.name]={'rows':len(rows),'sha256':hashlib.sha256(('\n'.join(rows)).encode()).hexdigest(),'schema':str(table.schema)}
 if (case/'output.sqlite').exists():
  with sqlite3.connect(case/'output.sqlite') as db:
   fk_check=db.execute('PRAGMA foreign_key_check').fetchall();assert not fk_check,fk_check
   for (name,) in db.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'"):
    cur=db.execute('select * from "'+name+'"');cols=[d[0] for d in cur.description];rows=sorted(json.dumps(dict(zip(cols,r)),sort_keys=True,separators=(',',':'),default=str) for r in cur);sink_tables['sqlite/'+name]={'rows':len(rows),'sha256':hashlib.sha256(('\n'.join(rows)).encode()).hexdigest(),'columns':cols}
 entry=dict(foreign_key_check=fk_check,sink_tables=sink_tables,label=label,n=n,rep=rep,sinks=sinks,exit=p.returncode,wall=wall,stages=stages,rss_bytes=int(rss[1]) if rss else None,tables=tables,time_l=timing,input_rows=2*n,output_bytes=sum(f.stat().st_size for f in case.rglob('*') if f.is_file()))
 results.append(entry);(H/'results.json').write_text(json.dumps(results,indent=2));print(label,n,rep,sinks,round(wall,3),stages,flush=True)
 assert p.returncode==0,err[-3000:]
 # Release disk after preserving semantic hashes and timing; retain configs and stdout/stderr.
 for d in ['csv','parquet']:shutil.rmtree(case/d,ignore_errors=True)
 for f in case.glob('*.sqlite*'):f.unlink()
for n in [10000,100000]:
 for rep in ['warmup',0,1,2]:
  for label in (['baseline','candidate'] if rep in ['warmup',0,2] else ['candidate','baseline']):run(label,n,rep,'all')
 for label in ['baseline','candidate']:run(label,n,0,'csv')

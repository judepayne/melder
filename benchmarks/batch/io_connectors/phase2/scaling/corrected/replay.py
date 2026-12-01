import pathlib,json,sys,subprocess,shutil,hashlib,yaml
H=pathlib.Path(__file__).resolve().parent;P=H.parents[1];sys.path.insert(0,str(P))
from acceptance import snapshot
m=json.loads((H/'provenance.json').read_text());W=pathlib.Path(m['work']);base=P/'evidence/baseline';env=json.loads((base/'environment.json').read_text());results={}
for key,old in json.loads((base/'results.json').read_text()).items():
 if len(old.get('logs',[]))!=1:continue
 original=pathlib.Path(env['work'])/key/old['logs'][0];case=W/'original-replay'/key;case.mkdir(parents=True,exist_ok=True)
 archive=case/'history';archive.mkdir(exist_ok=True)
 for f in original.parent.iterdir():
  if f.is_file() and '.ndjson' in f.name:shutil.copy2(f,archive/f.name)
 cfg=yaml.safe_load((pathlib.Path(env['work'])/key/'config.yaml').read_text());dest=case/'output';sinks=key.split('-')[3];cfg['output']={}
 for kind,setting,name in [('csv','csv_dir_path','csv'),('parquet','parquet_dir_path','parquet'),('sqlite','db_path','output.sqlite')]:
  if sinks in (kind,'combined'):cfg['output'][setting]=str(dest/name)
 cfg['live']={'match_log_path':str(archive/original.name)};p=case/'config.yaml';p.write_text(yaml.safe_dump(cfg))
 run=subprocess.run([m['sources']['candidate']['binary'],'export','-c',str(p),'-o',str(dest/'csv')],capture_output=True,text=True)
 actual=json.loads(json.dumps(snapshot(dest)));expected=old['historical']['snapshot'];delta={k:{'expected':expected.get(k),'actual':actual.get(k)} for k in expected.keys()|actual.keys() if expected.get(k)!=actual.get(k)}
 results[key]={'exit':run.returncode,'differences':delta,'stderr':run.stderr,'history_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in archive.iterdir()}}
(H/'original-replay.json').write_text(json.dumps(results,indent=2));print({'runs':len(results),'failed':sum(v['exit']!=0 for v in results.values()),'changed':sum(bool(v['differences']) for v in results.values())})

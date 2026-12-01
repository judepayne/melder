import pathlib,json,statistics,sqlite3,subprocess,yaml,time
H=pathlib.Path(__file__).resolve().parent
m=json.loads((H/'provenance.json').read_text()); W=pathlib.Path(m['work']);r=json.loads((H/'results.json').read_text())
checks={}
for n in [10000,100000]:
 rows=[x for x in r if x['n']==n and x['sinks']=='all'];ref=rows[0]
 for x in rows:
  assert x['tables']==ref['tables'],(n,x['label'],x['rep'],'csv')
  assert x['sink_tables']==ref['sink_tables'],(n,x['label'],x['rep'],'sinks')
  assert not x['foreign_key_check']
 checks[str(n)]={'exact_all_tables':True,'foreign_key_check':[],'runs':len(rows),'tables':ref['sink_tables'],'dispersion':{label:{metric:{'min':min(v),'max':max(v),'stdev':statistics.stdev(v)} for metric in ['wall','rss_bytes'] for v in [[x[metric] for x in rows if x['label']==label and isinstance(x['rep'],int)]]} for label in ['baseline','candidate']}}
# Fresh evidence-off scratch, retained privately for inspection.
case=W/'evidence-off';case.mkdir(exist_ok=True)
cfg=yaml.safe_load((H/'logs/full-10000-all-0-candidate/config.yaml').read_text())
cfg['scoring_log']['enabled']=False
cfg['batch']['db_path']=str(case/'scratch.sqlite');cfg['cross_map']['path']=str(case/'crossmap.csv');cfg['output']={'csv_dir_path':str(case/'csv'),'db_path':str(case/'output.sqlite')}
p=case/'config.yaml';p.write_text(yaml.safe_dump(cfg))
(case/'scratch.sqlite').unlink(missing_ok=True)
run=subprocess.Popen([m['sources']['candidate']['binary'],'run','-c',str(p)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
tables={};ddl=[];samples=0
while run.poll() is None:
 if (case/'scratch.sqlite').exists():
  try:
   with sqlite3.connect('file:'+str(case/'scratch.sqlite')+'?mode=ro',uri=True,timeout=.05) as db:
    current=list(db.execute("select name,sql from sqlite_master where type='table'"))
    if current:
     ddl=current;samples+=1
     tables={name:db.execute('select count(*) from "'+name+'"').fetchone()[0] for name,_ in current}
     assert 'candidate_edges' not in tables,tables
     assert not any('candidate' in name or 'field_score' in name for name in tables),tables
  except sqlite3.OperationalError: pass
 time.sleep(.005)
stdout,stderr=run.communicate()
(H/'evidence-off.stdout').write_text(stdout);(H/'evidence-off.stderr').write_text(stderr);assert run.returncode==0
assert samples>0
checks['evidence_off']={'exit':run.returncode,'samples':samples,'scratch_tables':tables,'ddl':ddl,'scratch_removed_after_exit':not (case/'scratch.sqlite').exists()}
(H/'checks.json').write_text(json.dumps(checks,indent=2))
print(json.dumps({k:v.get('exact_all_tables',v.get('scratch_tables')) for k,v in checks.items()},indent=2))

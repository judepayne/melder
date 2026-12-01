import pathlib,json,hashlib,statistics,shutil,platform,subprocess
H=pathlib.Path(__file__).resolve().parent;m=json.loads((H/'provenance.json').read_text());W=pathlib.Path(m['work']);r=json.loads((H/'results.json').read_text());summary={}
for label,info in m['sources'].items():
 d=pathlib.Path(info['source']);info['file_sha256']={str(p.relative_to(d)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob('*')) if p.is_file() and (p.suffix=='.rs' or p.name in ['Cargo.lock','Cargo.toml','build.rs'])}
m['platform']=platform.platform();m['rustc']=subprocess.check_output(['rustc','-Vv'],text=True);(H/'provenance.json').write_text(json.dumps(m,indent=2))
for case in W.glob('full-*'):
 for name in ['stdout','stderr','time','config.yaml']:
  if (case/name).exists():dest=H/'logs'/case.name;dest.mkdir(parents=True,exist_ok=True);shutil.copy2(case/name,dest/name)
for n in [10000,100000]:
 a=[x for x in r if x['n']==n and x['sinks']=='all' and isinstance(x['rep'],int)];b=[x for x in a if x['label']=='baseline'];c=[x for x in a if x['label']=='candidate'];bw=statistics.median(x['wall'] for x in b);cw=statistics.median(x['wall'] for x in c)
 summary[n]={'wall_baseline':bw,'wall_candidate':cw,'ratio':cw/bw,'excess_seconds':cw-bw,'excess_seconds_per_query':(cw-bw)/n,'excess_seconds_per_input_row':(cw-bw)/(2*n),'paired_ratios':[next(y for y in c if y['rep']==x['rep'])['wall']/x['wall'] for x in sorted(b,key=lambda x:x['rep'])],'median_rss_bytes':{label:statistics.median(x['rss_bytes'] for x in a if x['label']==label) for label in ['baseline','candidate']},'stages':{stage:{label:statistics.median(x['stages'][stage] for x in a if x['label']==label) for label in ['baseline','candidate']} for stage in ['input','matching','output']}}
(H/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

import pathlib
p=pathlib.Path(__file__).with_name('run.py');s=p.read_text();s=s[:s.index('for n in [10000,100000]:\n for rep')];s=s.replace('for f in case.glob(\'*.sqlite*\'):f.unlink()','pass');s=s.replace('results=[]','results=json.loads((H/\'results.json\').read_text())')
exec(compile(s,str(p),'exec'))
for n in [10000,100000]:
 for label in ['baseline','candidate']:run(label,n,'verify','all')
import sqlite3,json
checks=[]
for n in [10000,100000]:
 rows={}
 for label in ['baseline','candidate']:
  db=sqlite3.connect(W/f'full-{n}-all-verify-{label}/output.sqlite')
  rows[label]=db.execute('select * from relationships').fetchall()
  print(n,label,db.execute('select relationship_type,count(*) from relationships group by 1').fetchall())
 base=set(rows['baseline']);cand=set(rows['candidate']);checks.append(dict(n=n,baseline_subset=base<=cand,missing=len(base-cand),extra=len(cand-base),extra_types=sorted(set(r[4] for r in cand-base))))
(H/'sqlite-parity.json').write_text(json.dumps(checks,indent=2))
print(checks)

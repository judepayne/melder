#!/usr/bin/env python3
"""Compact adjudication of private captured payloads; no timed workloads."""
import collections, json, sqlite3
from decimal import Decimal, InvalidOperation
from pathlib import Path
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
result=json.loads((HERE/'results.json').read_text());work=Path(result['work'])
def norm(r):
 out={}
 for k,v in r.items():
  if v is None:v=''
  if k in ['score','weight','best_score','rank'] and str(v)!='':
   try:v=str(Decimal(str(v)).normalize())
   except InvalidOperation:pass
  out[k]=v
 return out
def signature(rs):return collections.Counter(json.dumps(norm(r),sort_keys=True) for r in rs)
rows={p.stem.removesuffix('.rows'):json.loads(p.read_text()) for p in work.glob('*.rows.json')}
checks=[]
for c in result['comparisons']:
 a,b=rows[c['left']],rows[c['right']]
 checks.append({'left':c['left'],'right':c['right'],'numeric_normalized_equal':{k:signature(a.get(k,[]))==signature(b.get(k,[])) for k in a.keys()|b.keys()}})
# Per-endpoint comparisons distinguish ranking/retrieval from scoring.
deltas=[]
for left,right in [('baseline-memory','baseline-repeat-memory'),('baseline-memory','candidate-memory')]:
 entry={'left':left,'right':right}
 for table in ['candidate_edges.csv','field_scores.csv']:
  keys=['a_id','b_id']+(['field_a','field_b','method'] if table.startswith('field') else [])
  a={tuple(r[k] for k in keys):r for r in rows[left][table]};b={tuple(r[k] for k in keys):r for r in rows[right][table]};shared=a.keys()&b.keys()
  entry[table]={'left_only':len(a.keys()-b.keys()),'right_only':len(b.keys()-a.keys()),'shared_score_changed':sum(Decimal(a[k]['score'])!=Decimal(b[k]['score']) for k in shared),'shared_rank_changed':sum(a[k].get('rank')!=b[k].get('rank') for k in shared)}
 deltas.append(entry)
sinks={}
for key,table in rows.items():
 config=__import__('yaml').safe_load((work/(key+'.yaml')).read_text());dest=Path(config['output']['csv_dir_path']).parent
 sinks[key]={'parquet_tables':sorted(p.stem for p in (dest/'parquet').glob('*.parquet')),'csv_tables':sorted(table),'sqlite':{}}
 db=dest/'output.sqlite'
 if db.exists():
  with sqlite3.connect(db) as conn:
   sinks[key]['sqlite']={'integrity':conn.execute('pragma integrity_check').fetchall(),'fk_errors':conn.execute('pragma foreign_key_check').fetchall(),'counts':{t:conn.execute('select count(*) from "'+t+'"').fetchone()[0] for t, in conn.execute("select name from sqlite_master where type='table' and name not like 'sqlite_%'")}}
(HERE/'adjudication.json').write_text(json.dumps({'comparisons':checks,'endpoint_deltas':deltas,'sinks':sinks},indent=2)+'\n')
print(json.dumps({'comparisons':checks,'endpoint_deltas':deltas},indent=2))

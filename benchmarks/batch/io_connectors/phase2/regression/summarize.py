#!/usr/bin/env python3
"""Durable hash manifest, row counts, process RSS and exposed stage summaries."""
import csv,hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
data=json.loads((HERE/'results.json').read_text());work=Path(data['work'])
rows=[]
for c in data['commands']:
    raw=(HERE/(c['key']+'.stdout')).read_text()+'\n'+(HERE/(c['key']+'.stderr')).read_text()
    text=re.sub(r'\x1b\[[0-9;]*m','',raw)
    rss=re.search(r'(\d+)\s+maximum resident set size',c['time_l'])
    rows.append(dict(key=c['key'],exit=c['exit'],wall_seconds=c['wall_seconds'],rss_bytes=int(rss[1]) if rss else None,exposed_stage_lines=[s for s in text.splitlines() if any(t in s for t in ['Scoring:','elapsed:','Loaded ','loaded dataset','Encoder ready'])]))
(HERE/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
manifest={}
for fixture in ['live_10kx10k_inject3k','enroll_5k_inject1k']:
    for p in (ROOT/'benchmarks/accuracy'/fixture).rglob('*'):
        if p.is_file() and (p.parent.name in ['data','expected'] or p.name in ['config.yaml','run_test.py']):manifest[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
for source in ['/tmp/melder-io-baseline.r3Ce1t','/tmp/melder-io-final-7qe988on']:
    for p in (Path(source)/'src').rglob('*.rs'):manifest[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
for label in ['baseline','candidate']:
    for kind in ['export','embedding-csv-parquet']:
        case=work/f'{label}-file-{kind!="export"}-memory'
        snapshots={}
        for p in (case/kind/'csv').glob('*.csv'):
            with p.open() as f:snapshots[p.name]=sorted(list(csv.DictReader(f)),key=lambda r:json.dumps(r,sort_keys=True))
        (HERE/(label+'-'+kind+'.rows.json')).write_text(json.dumps(snapshots,sort_keys=True)+'\n')
for kind in ['export','embedding-csv-parquet']:
    a=json.loads((HERE/('baseline-'+kind+'.rows.json')).read_text());b=json.loads((HERE/('candidate-'+kind+'.rows.json')).read_text())
    checks.append(dict(kind=kind,exact_rows_equal=a==b,baseline_row_counts={k:len(v) for k,v in a.items()},candidate_row_counts={k:len(v) for k,v in b.items()}))
(HERE/'followup-comparisons.json').write_text(json.dumps(checks,indent=2)+'\n')
(HERE/'input-source-hashes.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')

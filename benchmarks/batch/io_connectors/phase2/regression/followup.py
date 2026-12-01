#!/usr/bin/env python3
"""Run after run.py: separate historical export and isolate SQLite output failure."""
import json,subprocess,time
from pathlib import Path
import yaml
HERE=Path(__file__).resolve().parent
work=Path(json.loads((HERE/'results.json').read_text())['work'])
prov=json.loads((HERE/'provenance.json').read_text())
results=[]
for label in ['baseline','candidate']:
    binary=prov[label]['binary']
    for kind in ['export','embedding-csv-parquet']:
        case=work/f'{label}-file-{kind!="export"}-memory'
        cfg=yaml.safe_load((case/'config.yaml').read_text())
        dest=case/kind
        cfg['output']={'csv_dir_path':str(dest/'csv'),'parquet_dir_path':str(dest/'parquet')}
        if kind=='export':
            logs=list((case/'warm/csv').glob('*.match_log_*.ndjson'))
            logs=[p for p in logs if not p.name.startswith('scores.')]
            assert len(logs)==1,logs
            cfg['live']={'match_log_path':str(logs[0])}
            argv=[binary,'export','-c',str(case/'followup.yaml'),'-o',str(dest/'csv')]
        else:
            (case/'crossmap.csv').unlink(missing_ok=True)
            argv=[binary,'run','-c',str(case/'followup.yaml')]
        (case/'followup.yaml').write_text(yaml.safe_dump(cfg))
        key=label+'-'+kind
        start=time.monotonic()
        p=subprocess.run(['/usr/bin/time','-l',*argv],cwd=case,capture_output=True,text=True,timeout=300)
        (HERE/(key+'.stdout')).write_text(p.stdout);(HERE/(key+'.stderr')).write_text(p.stderr)
        results.append(dict(key=key,argv=argv,cwd=str(case),exit=p.returncode,seconds=time.monotonic()-start))
(HERE/'followup.json').write_text(json.dumps(results,indent=2)+'\n')

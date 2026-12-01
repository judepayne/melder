#!/usr/bin/env python3
"""10k real records per side with explicit BM25 retrieval and fuzzy/exact scoring."""
import argparse,csv,json,re,subprocess,time
from pathlib import Path
import yaml
HERE=Path(__file__).resolve().parent
work=Path(json.loads((HERE/'results.json').read_text())['work'])
prov=json.loads((HERE/'provenance.json').read_text());results=[];snapshots={}
ap=argparse.ArgumentParser();ap.add_argument('--csv-parquet',action='store_true');args=ap.parse_args()
suffix='-no-db' if args.csv_parquet else ''
for label in ['baseline','candidate']:
    for backend in ['memory','sqlite']:
        case=work/f'{label}-file-False-{backend}'
        cfg=yaml.safe_load((case/'config.yaml').read_text())
        cfg['bm25_fields']=[{'field_a':'legal_name','field_b':'counterparty_name'}]
        cfg['match_fields'].insert(0,{'method':'bm25','weight':0.0})
        (case/'crossmap.csv').unlink(missing_ok=True);(case/'scratch.sqlite').unlink(missing_ok=True)
        dest=case/('scored'+suffix);cfg['output']={'csv_dir_path':str(dest/'csv'),'parquet_dir_path':str(dest/'parquet'),'db_path':str(dest/'out.sqlite')}
        if args.csv_parquet:cfg['output'].pop('db_path')
        config=case/('scored'+suffix+'.yaml');config.write_text(yaml.safe_dump(cfg));key=label+'-scored-'+backend+suffix
        argv=[prov[label]['binary'],'run','-c',str(config)]
        start=time.monotonic();p=subprocess.run(['/usr/bin/time','-l',*argv],cwd=case,capture_output=True,text=True,timeout=600)
        (HERE/(key+'.stdout')).write_text(p.stdout);(HERE/(key+'.stderr')).write_text(p.stderr)
        results.append(dict(key=key,argv=argv,exit=p.returncode,seconds=time.monotonic()-start))
        tables={}
        for f in (dest/'csv').glob('*.csv'):
            with f.open() as stream:tables[f.name]=sorted(list(csv.DictReader(stream)),key=lambda r:json.dumps(r,sort_keys=True))
        snapshots[key]=tables
        (HERE/(key+'.rows.json')).write_text(json.dumps(tables,sort_keys=True)+'\n')
        if backend=='memory' and p.returncode==0:
            logs=[x for x in (dest/'csv').glob('*.match_log_*.ndjson') if not x.name.startswith('scores.')];assert len(logs)==1
            cfg['live']={'match_log_path':str(logs[0])};export_dest=case/('scored-export'+suffix)/'csv';cfg['output']={'csv_dir_path':str(export_dest)}
            config=case/('scored-export'+suffix+'.yaml');config.write_text(yaml.safe_dump(cfg));argv=[prov[label]['binary'],'export','-c',str(config),'-o',str(export_dest)]
            start=time.monotonic();p=subprocess.run(['/usr/bin/time','-l',*argv],cwd=case,capture_output=True,text=True,timeout=300)
            (HERE/(key+'-export.stdout')).write_text(p.stdout);(HERE/(key+'-export.stderr')).write_text(p.stderr)
            results.append(dict(key=key+'-export',argv=argv,exit=p.returncode,seconds=time.monotonic()-start))
(HERE/('scored-results'+suffix+'.json')).write_text(json.dumps(results,indent=2)+'\n')
checks=[]
for backend in ['memory','sqlite']:
    a=snapshots['baseline-scored-'+backend+suffix];b=snapshots['candidate-scored-'+backend+suffix]
    checks.append(dict(backend=backend,baseline_row_counts={k:len(v) for k,v in a.items()},candidate_row_counts={k:len(v) for k,v in b.items()},common_table_equal={k:a[k]==b[k] for k in a.keys()&b.keys()},baseline_only_tables=list(a.keys()-b.keys()),candidate_only_tables=list(b.keys()-a.keys())))
(HERE/('scored-comparisons'+suffix+'.json')).write_text(json.dumps(checks,indent=2)+'\n')

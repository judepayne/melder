#!/usr/bin/env python3
"""Private serial real-fixture regression; Python3 + PyYAML. No repository runtime IO.
Waits for acceptance.py/capture_final.py to exit before any measured command.
"""
import argparse, csv, hashlib, json, os, platform, shutil, subprocess, tempfile, time
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', type=Path, default=Path('/tmp/melder-io-baseline.r3Ce1t'))
    ap.add_argument('--candidate', type=Path, default=Path('/tmp/melder-io-final-7qe988on'))
    ap.add_argument('--baseline-bin', type=Path, default=Path('/tmp/melder-phase2-target-baseline/release/meld'))
    ap.add_argument('--candidate-bin', type=Path, default=Path('/tmp/melder-phase2-target-final/release/meld'))
    args = ap.parse_args()
    while True:
        ps = subprocess.check_output(['ps','-axo','pid,command'], text=True)
        active = [s for s in ps.splitlines() if ('acceptance.py' in s or 'capture_final.py' in s) and 'python' in s]
        if not active: break
        time.sleep(15)
    work = Path(tempfile.mkdtemp(prefix='melder-phase2-regression-', dir='/tmp'))
    entries=[]
    def save():
        (HERE/'results.json').write_text(json.dumps(dict(work=str(work),platform=platform.platform(),commands=entries), indent=2)+'\n')
    def run(key, argv, cwd):
        out=HERE/(key+'.stdout'); err=HERE/(key+'.stderr'); timing=work/(key+'.time')
        start=time.monotonic()
        with out.open('w') as o, err.open('w') as e:
            try:
                p=subprocess.run(['/usr/bin/time','-l','-o',str(timing),*map(str,argv)],cwd=cwd,stdout=o,stderr=e,timeout=1800)
                rc=p.returncode
            except subprocess.TimeoutExpired: rc=124
        entries.append(dict(key=key,argv=list(map(str,argv)),cwd=str(cwd),exit=rc,wall_seconds=time.monotonic()-start,time_l=timing.read_text() if timing.exists() else '',timing='serialized after acceptance process exit'))
        save(); return rc
    provenance={}
    # Real scripts run unchanged in a private root, including their existing expected oracle.
    for label,source,binary in [('baseline',args.baseline,args.baseline_bin),('candidate',args.candidate,args.candidate_bin)]:
        provenance[label]=dict(source=str(source),binary=str(binary),binary_sha256=sha(binary),lock_sha256=sha(source/'Cargo.lock'))
        for fixture in ['live_10kx10k_inject3k','enroll_5k_inject1k']:
            root=work/(label+'-'+fixture); dest=root/'benchmarks/accuracy'/fixture
            shutil.copytree(ROOT/'benchmarks/accuracy'/fixture,dest,ignore=shutil.ignore_patterns('cache','wal','output','crossmap.csv','__pycache__'))
            run(label+'-'+fixture,['python3',dest/'run_test.py','--binary',binary],root)
        # File fixture uses actual 10k live input records; exact country/name scores avoid
        # ANN nondeterminism for baseline-vs-candidate row comparisons.
        for embed in [False,True]:
            for backend in ['memory','sqlite']:
                case=work/f'{label}-file-{embed}-{backend}';case.mkdir()
                source_data=ROOT/'benchmarks/accuracy/live_10kx10k_inject3k/data'
                for side,name in [('a','dataset_a_10k.csv'),('b','dataset_b_10k.csv')]:
                    with (source_data/name).open() as f, (case/(side+'.csv')).open('w') as g:
                        rows=csv.reader(f); writer=csv.writer(g); writer.writerow(next(rows))
                        import itertools
                        writer.writerows(itertools.islice(rows,1000 if embed else 10000))
                cfg=yaml.safe_load((ROOT/'benchmarks/accuracy/live_10kx10k_inject3k/config.yaml').read_text())
                cfg.pop('live',None);cfg['job']['name']='phase2_regression'
                cfg['datasets']['a']['path']=str(case/'a.csv'); cfg['datasets']['b']['path']=str(case/'b.csv')
                cfg['cross_map']['path']=str(case/'crossmap.csv')
                cfg['embeddings']['a_cache_dir']=str(case/'cache-a');cfg['embeddings']['b_cache_dir']=str(case/'cache-b')
                cfg['batch']={'assignment':{'strategy':'graph'}}
                if backend=='sqlite':cfg['batch']['db_path']=str(case/'scratch.sqlite')
                if not embed:
                    cfg['match_fields']=[{'field_a':'legal_name','field_b':'counterparty_name','method':'fuzzy','scorer':'ratio','weight':0.8},{'field_a':'country_code','field_b':'domicile','method':'exact','weight':0.2}]
                cfg['scoring_log']={'enabled':True,'compression':'none'}
                for temperature in ['cold','warm']:
                    # Warm means vector cache reuse only: outputs, crossmap, scratch all fresh.
                    (case/'crossmap.csv').unlink(missing_ok=True);(case/'scratch.sqlite').unlink(missing_ok=True)
                    dest=case/temperature
                    cfg['output']={'csv_dir_path':str(dest/'csv'),'parquet_dir_path':str(dest/'parquet'),'db_path':str(dest/'out.sqlite')}
                    config=case/'config.yaml';config.write_text(yaml.safe_dump(cfg))
                    key=f'{label}-file-{embed}-{backend}-{temperature}'
                    rc=run(key,[binary,'run','-c',config],case)
                    if rc==0:
                        snapshots={}
                        for p in (dest/'csv').glob('*.csv'):
                            with p.open() as f: snapshots[p.name]=sorted(list(csv.DictReader(f)),key=lambda r:json.dumps(r,sort_keys=True))
                        (HERE/(key+'.rows.json')).write_text(json.dumps(snapshots,sort_keys=True)+'\n')
                    # SQLite embedding rejection is intentional; a second rejection isn't warm coverage.
                    if rc and embed and backend=='sqlite':break
    (HERE/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    comparisons=[]
    for p in HERE.glob('baseline*.rows.json'):
        q=HERE/p.name.replace('baseline','candidate',1)
        comparisons.append(dict(baseline=p.name,candidate=q.name,equal=q.exists() and json.loads(p.read_text())==json.loads(q.read_text())))
    (HERE/'comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n')
if __name__=='__main__': main()

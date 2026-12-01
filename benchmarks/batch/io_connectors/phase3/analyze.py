#!/usr/bin/env python3
"""Evaluate exact normalized dataset digests, identities and observed batch bounds."""
import collections
import hashlib
import json
from pathlib import Path

here=Path(__file__).resolve().parent
results=json.loads((here/'results.json').read_text())
runs=[r for r in results if r['label']=='run']
groups=collections.defaultdict(list)
for r in runs:
    groups[r['case'].rsplit('-t',1)[0]].append(r)
differences=[]
for key, rows in groups.items():
    baseline=rows[0]['tables']
    for row in rows[1:]:
        if baseline!=row['tables']: differences.append(row['case'])
summary={'release_runs':len(runs),'successful':sum(r['exit']==0 for r in runs),
 'identity_passes':sum(r.get('identity_correct',False) for r in runs),
 'paired_cells':len(groups),'exact_table_differences':differences,
 'observed_batch_counts':{str(n):sorted(set((r['counts']['batches'],r['counts']['max_rows'],r['counts']['max_bytes']) for r in runs if r['case'].startswith('n'+str(n)+'-'))) for n in (256,2048)},
 'rss_bytes_ranges':{key:[min(r[key] for r in runs),max(r[key] for r in runs)] for key in ('parent_rss','children_aggregate_rss','simultaneous_tree_rss')},
 'followups':[{k:r[k] for k in ('label','exit','scratch','delivered_database_exists','counts') if k in r} for r in results if r['label'] in ('source-exit','sink-partial','native-fixture-rerun','packaged-smoke')]}
(here/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
(here/'sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(here.iterdir()) if p.is_file() and p.name!='sha256.json'},indent=2))

#!/usr/bin/env python3
"""Exact final/baseline and run/export discrepancy inventory (no normalization)."""
from collections import Counter
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
base = json.loads((root/'evidence/baseline/results.json').read_text())
ev = root/'evidence/final'
final = json.loads((ev/'results.json').read_text())

def differences(a, b):
    result = {}
    for key in sorted(a.keys() | b.keys()):
        old, new = a.get(key), b.get(key)
        if old != new:
            result[key] = {'expected': old, 'actual': new}
    return result

baseline_delta = {}
export_delta = {}
for case, data in final.items():
    for phase in ('run', 'current', 'historical'):
        old = base[case].get(phase, {})
        new = data.get(phase, {})
        if phase != 'run':
            old, new = old.get('snapshot', {}), new.get('snapshot', {})
        delta = differences(old, new)
        if delta:
            baseline_delta[case+':'+phase] = delta
    for phase in ('current', 'historical'):
        if phase in data:
            delta = differences(data['run'], data[phase]['snapshot'])
            if delta:
                export_delta[case+':'+phase] = delta
errors = Counter()
for case, data in final.items():
    if data['exit']:
        text = (ev/(case+'-run.stderr')).read_text()
        errors.update([text.split('Batch job failed: ')[-1].strip()])
snapshot = json.loads((ev/'source-snapshot.json').read_text())
drift = []
for name, digest in snapshot['files'].items():
    p = Path.cwd()/name
    if name.startswith('src/') and p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        drift.append(name)
summary = dict(changed_cases=sum(base[k] != {**v, 'logs': base[k].get('logs')} for k,v in final.items()), baseline_changed_case_phases=len(baseline_delta), baseline_table_differences=sum(map(len,baseline_delta.values())), baseline_tables=dict(Counter(t for d in baseline_delta.values() for t in d)), run_export_table_differences=sum(map(len,export_delta.values())), export_tables=dict(Counter(t for d in export_delta.values() for t in d)), errors=dict(errors), source_drift=drift)
(ev/'diagnosis.json').write_text(json.dumps(dict(summary=summary, baseline=baseline_delta, run_export=export_delta), indent=2, sort_keys=True)+'\n')
print(json.dumps(summary,indent=2))
for k in ('graph-memory-plain-sqlite-full:run', 'greedy-memory-plain-sqlite-full:run', 'greedy-memory-plain-csv-protected:current'):
    print(k, json.dumps(baseline_delta.get(k,{}),indent=2))

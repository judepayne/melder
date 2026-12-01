#!/usr/bin/env python3
"""Compare captured schemas/rows and semantic core across native sinks."""
import argparse
import collections
import json
from pathlib import Path


def canonical(rows, columns=None):
    def value(k, v):
        if v is None or v == '':
            return None
        if k in ('score', 'best_score', 'weight', 'rank'):
            return round(float(v), 4)
        return v
    return sorted((json.dumps({k: value(k, v) for k, v in r.items() if columns is None or k in columns}, sort_keys=True) for r in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('evidence', type=Path)
    a = p.parse_args()
    results = json.loads((a.evidence / 'results.json').read_text())
    checks, differences = collections.Counter(), []
    def check(label, left, right):
        checks[label.split(':')[0]] += 1
        if left != right:
            differences.append(label)
    for key, v in results.items():
        run = v['run']
        for kind in ('current', 'historical'):
            if kind in v:
                for table, data in run.items():
                    check('export:' + key + ':' + kind + ':' + table, data, v[kind]['snapshot'].get(table))
        for table, cols in (
            ('relationships', {'a_id', 'b_id', 'score', 'rank', 'relationship_type', 'reason'}),
            ('candidate_edges', None), ('field_scores', None),
        ):
            found = [(s, run[s + '/' + table]['rows']) for s in ('csv', 'parquet', 'sqlite') if s + '/' + table in run]
            for sink, rows in found[1:]:
                check('cross_sink:' + key + ':' + table + ':' + sink, canonical(found[0][1], cols), canonical(rows, cols))
        if '-combined-' in key:
            for sink in ('csv', 'parquet', 'sqlite'):
                other = results[key.replace('-combined-', '-' + sink + '-')]['run']
                for table, data in run.items():
                    if table.startswith(sink + '/'):
                        check('standalone:' + key + ':' + table, data, other.get(table))
    commands = json.loads((a.evidence / 'commands.json').read_text())
    timings = collections.defaultdict(list)
    for c in commands:
        if c['label'].endswith('-run'):
            timings[c['label'].split('-')[1]].append(c['seconds'])
    summary = dict(cases=len(results), failed_runs=[k for k,v in results.items() if v['exit']], exports={kind: sum(kind in v for v in results.values()) for kind in ('current','historical')}, missing_native_logs=[k for k,v in results.items() if 'export_limitation' in v], checks=dict(checks), differences=differences, serial_run_seconds={k: {'count':len(v), 'total':sum(v), 'min':min(v), 'max':max(v)} for k,v in timings.items()})
    (a.evidence / 'analysis.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

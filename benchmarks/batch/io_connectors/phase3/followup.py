#!/usr/bin/env python3
"""Fresh failure cases and restore native smoke fixture in private snapshot."""
import json
import shutil
import sys
from pathlib import Path
import capture

capture.RESULTS[:] = json.loads((capture.HERE/'results.json').read_text())
work = Path(json.loads((capture.HERE/'environment.json').read_text())['work'])
source = work/'source'
baseline = source/'benchmarks/batch/io_connectors'
for directory in ('fixtures','golden'):
    shutil.copytree(capture.REPO/'benchmarks/batch/io_connectors'/directory, baseline/directory, dirs_exist_ok=True)
capture.run([work/'target/release/melder-native-example'],work,'native-fixture-rerun')
for scratch in (0,1):
    original = work/f'n256-scratch{scratch}-e0-multi0-t0-python/job.json'
    for failure in ('source-exit','sink-partial'):
        case = work/f'fresh-{scratch}-{failure}'; case.mkdir(exist_ok=True)
        config = json.loads(original.read_text())
        config['cross_map']['path']=str(case/'crossmap.csv')
        if scratch: config['batch']['db_path']=str(case/'scratch.sqlite')
        for i,sink in enumerate(config['output']['sinks']):
            if i==0: sink['command'][-1]=str(case/'completed.sqlite')
            else:
                sink['command'][-3]=str(case/'counts.json')
                sink['command'][-1]='fail' if failure=='sink-partial' else 'ok'
        if failure=='source-exit':
            config['datasets']['b']['source']['command']=[sys.executable,'-c','import sys; sys.exit(9)']
        path=case/'job.json'; path.write_text(json.dumps(config))
        result=capture.run([work/'target/release/meld','run','--config',path],case,failure)
        result['scratch']=bool(scratch)
        result['delivered_database_exists']=(case/'completed.sqlite').exists()
        if (case/'counts.json').exists(): result['counts']=json.loads((case/'counts.json').read_text())
        capture.save()

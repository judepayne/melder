"""Repeat prior serial recipe in private scratch; never modify earlier evidence."""
import pathlib
import subprocess

H = pathlib.Path(__file__).resolve().parent
P = H.parent
prepare = (P / 'prepare.py').read_text().replace("H=R/'benchmarks/batch/io_connectors/phase2/scaling'", "H=R/'benchmarks/batch/io_connectors/phase2/scaling/corrected'")
(H / 'prepare.py').write_text(prepare)
run = (P / 'run.py').read_text().replace('R=H.parents[4]', 'R=H.parents[5]')
run = run.replace("entry=dict(sink_tables=", "entry=dict(foreign_key_check=fk_check,sink_tables=")
run = run.replace(' sink_tables={}',' sink_tables={};fk_check=[]')
run = run.replace("with sqlite3.connect(case/'output.sqlite') as db:", "with sqlite3.connect(case/'output.sqlite') as db:\n   fk_check=db.execute('PRAGMA foreign_key_check').fetchall();assert not fk_check,fk_check")
(H / 'run.py').write_text(run)
(H / 'summarize.py').write_text((P / 'summarize.py').read_text())
for script in ['prepare.py', 'run.py', 'summarize.py']:
    subprocess.run(['python3', str(H / script)], check=True)

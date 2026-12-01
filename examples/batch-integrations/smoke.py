#!/usr/bin/env python3
"""Run against a packaged meld, from an isolated directory; never fetch a model."""
import argparse
from contextlib import closing
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "python"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("meld", type=Path)
    parser.add_argument("--command", type=Path, help="also verify compiled Arrow source")
    args = parser.parse_args()
    meld = args.meld.resolve()
    import pyarrow as pa
    from melder_io_v1 import strict_batches
    with tempfile.TemporaryDirectory(prefix="melder-io-") as work:
        root = Path(work)
        database = root / "input.sqlite"
        with closing(sqlite3.connect(database)) as db, db:
            for side in ("a", "b"):
                db.execute(f"CREATE TABLE {side}(id TEXT, name TEXT)")
                db.execute(f"INSERT INTO {side} VALUES (?, ?)", (side + "1", "Acme Limited"))
        command = [sys.executable, str(HERE / "python/sqlite_connector.py"), str(database)]
        # JSON is a YAML subset; argv is a sequence on Windows too, not shlex.
        config = {
            "job": {"name": "connector_smoke"},
            "datasets": {s: {"id_field": "id", "source": {"command": command}} for s in ("a", "b")},
            "cross_map": {"backend": "local", "path": str(root / "crossmap.csv"), "a_id_field": "id", "b_id_field": "id"},
            # CLI schema requires a model identity even when SQLite never encodes.
            "embeddings": {"model": "all-MiniLM-L6-v2", "a_cache_dir": str(root / "unused-cache")},
            "vector_backend": "flat",
            "bm25_fields": [{"field_a": "name", "field_b": "name"}],
            "match_fields": [{"method": "bm25", "weight": 0.0}, {"field_a": "name", "field_b": "name", "method": "exact", "weight": 1.0}],
            "thresholds": {"auto_match": 0.9, "review_floor": 0.5},
            "batch": {"db_path": str(root / "scratch.sqlite")},
            "output": {"sinks": [{"dataset": "relationships", "command": [sys.executable, str(HERE / "python/sqlite_connector.py"), str(root / "output.sqlite")]}]},
        }
        path = root / "job.yaml"
        path.write_text(json.dumps(config), encoding="utf-8")
        subprocess.run([str(meld), "run", "--config", str(path)], cwd=root, check=True)
        with closing(sqlite3.connect(root / "output.sqlite")) as db:
            assert db.execute("SELECT a_id,b_id FROM relationships").fetchall() == [("a1", "b1")]
        print("PASS packaged meld SQLite A/B -> relationships")
        stream = io.BytesIO()
        with pa.ipc.new_stream(stream, pa.schema([("a_id", pa.string())])) as writer:
            writer.write_batch(pa.record_batch([pa.array(["a1"])], names=["a_id"]))
        raw = stream.getvalue()
        if args.command:
            source_file = root / "input.arrow"
            source_file.write_bytes(raw)
            source_env = dict(os.environ, MELDER_IO_VERSION="1", MELDER_IO_ROLE="source", MELDER_IO_DATASET="a", MELDER_IO_RUN_ID="compiled-test")
            result = subprocess.run([str(args.command.resolve()), str(source_file)], env=source_env, cwd=root, capture_output=True, check=True)
            assert list(strict_batches(io.BytesIO(result.stdout)))[0].column(0).to_pylist() == ["a1"]
            # Exercise config-relative executable lookup on Windows as well as Unix:
            # the parent cwd deliberately contains neither the executable nor the data.
            binary = args.command.resolve()
            shutil.copy2(binary, root / binary.name)
            with source_file.open('wb') as out:
                schema = pa.schema([('id', pa.string()), ('name', pa.string())])
                with pa.ipc.new_stream(out, schema) as writer:
                    writer.write_batch(pa.record_batch([['a1'], ['Acme Limited']], schema=schema))
            config['datasets']['a']['source']['command'] = ['./' + binary.name, 'input.arrow']
            config['cross_map']['path'] = str(root / 'compiled-crossmap.csv')
            config['output']['sinks'][0]['command'][-1] = str(root / 'compiled.sqlite')
            path.write_text(json.dumps(config), encoding='utf-8')
            caller = root / 'caller'
            caller.mkdir()
            subprocess.run([str(meld), 'run', '--config', str(path)], cwd=caller, check=True)
            with closing(sqlite3.connect(root / 'compiled.sqlite')) as db:
                assert db.execute('SELECT a_id,b_id FROM relationships').fetchall() == [('a1', 'b1')]
            print("PASS compiled Arrow command")
        assert len(list(strict_batches(io.BytesIO(raw)))) == 1
        for damaged in (raw[:-8], raw[:-1]):
            try:
                list(strict_batches(io.BytesIO(damaged)))
            except ValueError:
                pass
            else:
                raise AssertionError("truncated IPC accepted")
        abort_db = root / "abort.sqlite"
        env = dict(os.environ, MELDER_IO_VERSION="1", MELDER_IO_ROLE="sink", MELDER_IO_DATASET="relationships", MELDER_IO_RUN_ID="abort-test")
        failed = subprocess.run([sys.executable, str(HERE / "python/sqlite_connector.py"), str(abort_db)], input=raw[:-8], env=env, cwd=root, capture_output=True)
        assert failed.returncode != 0
        with closing(sqlite3.connect(abort_db)) as db:
            assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='relationships'").fetchone()[0] == 0
        print("PASS strict EOS and transactional abort")


if __name__ == "__main__":
    main()

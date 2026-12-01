"""Incremental SQLite example. stdout is exclusively Arrow IPC."""
import argparse
import sqlite3
import sys

import pyarrow as pa
from melder_io_v1 import environment, strict_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    args = parser.parse_args()
    import os
    role = os.environ.get("MELDER_IO_ROLE")
    if role == "source":
        side, _ = environment("source", {"a", "b"})
        with sqlite3.connect(args.database) as db:
            # Explicit string conversion and a fixed projection: no SELECT *, no
            # fetchall(), no whole-source list or pandas DataFrame.
            cursor = db.execute(f"SELECT CAST(id AS TEXT), COALESCE(name, '') FROM {side} ORDER BY id")
            schema = pa.schema([("id", pa.string()), ("name", pa.string())])
            with pa.ipc.new_stream(sys.stdout.buffer, schema) as writer:
                while True:
                    rows = cursor.fetchmany(256)
                    if not rows:
                        break
                    batch = pa.record_batch([pa.array([r[i] for r in rows], type=pa.string()) for i in range(2)], schema=schema)
                    if batch.nbytes > 16 * 1024 * 1024:
                        raise ValueError("source batch exceeds byte limit")
                    writer.write_batch(batch)
    elif role == "sink":
        dataset, run_id = environment("sink", {"relationships", "unmatched", "candidate_edges", "field_scores"})
        db = sqlite3.connect(args.database)
        try:
            db.execute("BEGIN IMMEDIATE")
            created = False
            for batch in strict_batches(sys.stdin.buffer):
                # Fixed logical dataset names; quoted Arrow column identifiers.
                columns = [f'"{name.replace(chr(34), chr(34)*2)}"' for name in batch.schema.names]
                if not created:
                    db.execute(f'CREATE TABLE IF NOT EXISTS "{dataset}" (run_id TEXT, ' + ', '.join(columns) + ')')
                    created = True
                values = [column.to_pylist() for column in batch.columns]
                sql = f'INSERT INTO "{dataset}" (run_id, ' + ', '.join(columns) + ') VALUES (' + ','.join('?' for _ in range(len(columns)+1)) + ')'
                db.executemany(sql, ((run_id, *row) for row in zip(*values)))
            # Only explicit EOS followed by EOF reaches COMMIT. Broken pipes,
            # malformed IPC and exceptions roll back all writes for this stream.
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()
    else:
        raise ValueError("expected source or sink role")


if __name__ == "__main__":
    main()

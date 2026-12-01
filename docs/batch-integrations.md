---
title: Batch Integrations
prose_tables: true
---

← [Back to Index](./) | [Batch Mode](batch-mode.md) | [Configuration](configuration.md)

# Batch Integrations

Suppose your customer list lives in a database and a supplier sends you a second list of companies. You want to match the supplier's companies against your customers and write the results into a table your team already uses. You could export both lists to CSV, run Melder, then import the results. A batch integration lets you leave out those intermediate files.

A **source** supplies records to Melder. As in any [batch job](batch-mode.md), **A** is your reference list and **B** is the incoming list you want to match. A **sink** receives a set of results. Changing where the records come from or where the results go doesn't change how Melder scores pairs or chooses matches.

| Starting point | How to run the job |
|---|---|
| You can read from files and write to files or SQLite | Use the [built-in batch inputs and outputs](batch-mode.md). No connector code needed. |
| You need a custom reader or writer | Run `meld` with a **connector**: a program you supply. |
| You want matching to run inside your Rust application | Call the [Melder library](#using-melder-inside-a-rust-application) directly. |

With `meld run`, you can write a **Python source** to read a database or a **Python sink** to write results to one. A command-line program in another language can do either job too. Choose each part independently: read A with Python, read B from a CSV file, and send matches to a command-line sink. Or supply programs for both sources and every sink. You don't have to replace the parts that already work.

How do the two programs exchange records? Melder starts the connector and opens a **pipe** — a connection through which one program writes and the other reads. For a source, records travel *into* Melder; for a sink, results travel *out*. Both directions use Apache Arrow as the data transport, whether the other program is Python or a compiled command.

> **What is [Apache Arrow](https://arrow.apache.org/)?** Think of a table sent a few hundred rows at a time. Arrow describes the columns once (for example, `id` is text and `score` is a number), then carries batches of their values in binary form. Its **IPC** format, short for *inter-process communication*, avoids the cost of formatting every row as CSV or JSON and parsing that text back into typed values on the other side. The batches still have to be encoded, transferred through the pipe and read; this isn't a zero-copy connection. **PyArrow** is the Python library that does this work. There is no Arrow server to install.

## Worked example: from two database tables to one matched pair

[Read the complete Python connector on GitHub][python-script]. It uses SQLite, so you can follow the example without a database server. In `input.sqlite`, table `a` contains customer `a1`, *Acme Limited*. Table `b` contains supplier record `b1`, also *Acme Limited*. By the end, a separate database, `results.sqlite`, should contain the pair `a1, b1` in its `relationships` table.

### Try the example first

From the root of a Melder checkout, run the commands below. You'll need Python 3 and a `meld` binary with connector support. If you're building Melder yourself, run `cargo build --locked --no-default-features --features connector-ipc` and use `target/debug/meld` for the binary path.

```bash
python3 -m pip install pyarrow
python3 examples/batch-integrations/smoke.py /absolute/path/to/meld
```

Replace `/absolute/path/to/meld` with your binary's path. On Windows, use `py -3` to run the commands and include the `.exe` extension on the binary. Use the [example files][examples] from the same checkout or release tag as your binary; PyArrow is installed with pip, but Melder's small Python helper comes with the example.

The [example driver][driver] creates both input tables in a temporary folder, writes a complete job configuration and runs `meld run`. It checks the destination for `a1, b1`, then tests that a deliberately interrupted transfer doesn't commit any rows. Look for these lines:

```text
PASS packaged meld SQLite A/B -> relationships
PASS strict EOS and transactional abort
```

**EOS** means *end of stream*: the sender explicitly says it has finished. The second check matters because a broken pipe and a successful transfer can both end in silence. The sink must distinguish them.

You don't need to create any files to run that test. The following steps explain the configuration and code it exercises, so you can replace one part at a time in your own job.

### 1. Read the command the way Python sees it

Here is the sources-and-sinks part of the job. For this layout, put `job.yaml`, `input.sqlite`, `sqlite_connector.py` and its [helper module][python-helper] in the same folder. This excerpt belongs in a complete batch configuration, in place of its existing inputs and outputs. In the walkthrough the destination is named `results.sqlite`; the driver calls its temporary destination `output.sqlite`.

```yaml
datasets:
  a:
    id_field: id
    source:
      command: [python3, ./sqlite_connector.py, ./input.sqlite]
  b:
    id_field: id
    source:
      command: [python3, ./sqlite_connector.py, ./input.sqlite]
output:
  sinks:
    - dataset: relationships
      command: [python3, ./sqlite_connector.py, ./results.sqlite]
```

Read the first command from left to right: **`python3`** is the program Melder starts; **`./sqlite_connector.py`** is the script Python runs; **`./input.sqlite`** is an argument *to that script*. It names the SQLite file to open, not the table to read. The `./` means “in the current folder”; for the connector, that's the folder containing `job.yaml`. The sink command passes `./results.sqlite` instead. SQLite can create this destination file if it doesn't exist.

The script registers that positional argument with Python's argument parser:

```python
parser = argparse.ArgumentParser()
parser.add_argument("database")
args = parser.parse_args()
```

`args.database` is therefore `./input.sqlite` in either source and `./results.sqlite` in the sink. Melder doesn’t interpret either filename: your script decides what to do with it. Each argument gets its own list item, even if it contains spaces. To keep one input as a built-in file instead, use `path` for that side rather than `source`.

### 2. Decide which job this invocation should do

Melder starts the same script **three separate times**: first to read A, next to read B, then, after matching, to write relationships. How does the script tell the first two calls apart if they have identical arguments? Melder sets **environment variables** — named values the child program can read in addition to its arguments.

```python
role = os.environ.get("MELDER_IO_ROLE")
```

If `role` is `source`, the script calls `side, _ = environment("source", {"a", "b"})`. This helper checks the protocol version and reads the dataset name Melder supplied. Only `a` or `b` is allowed; the script can safely use `side` as a table name in its SQL. For the sink, the same helper returns an output dataset name and a **run ID** identifying this particular batch job. You don't set these variables in the YAML. You could also use three separate scripts; this example shares one because the two queries are alike.

### 3. Turn the query into a source

The source opens `args.database` and selects just the columns Melder needs:

```python
cursor = db.execute(
    f"SELECT CAST(id AS TEXT), COALESCE(name, '') FROM {side} ORDER BY id"
)
schema = pa.schema([("id", pa.string()), ("name", pa.string())])
```

A **cursor** lets the script fetch the query results a few rows at a time. The **schema** tells Melder the column names and types, even if the query returns no records. `pa` is the script's short name for `pyarrow`. Melder expects named text fields on input: `CAST` sends the ID as text, and `COALESCE` turns a missing name into an empty string. IDs must be nonempty and unique within each side. If leading zeros matter, store the original ID as text: casting the integer `12` won't recover `0012`.

Next the script opens an Arrow writer on **standard output**, the outgoing pipe Melder is reading. Here is the read loop, with the column conversion written out:

```python
with pa.ipc.new_stream(sys.stdout.buffer, schema) as writer:
    while True:
        rows = cursor.fetchmany(256)
        if not rows:
            break
        ids = pa.array([row[0] for row in rows], type=pa.string())
        names = pa.array([row[1] for row in rows], type=pa.string())
        batch = pa.record_batch([ids, names], schema=schema)
        if batch.nbytes > 16 * 1024 * 1024:
            raise ValueError("source batch exceeds byte limit")
        writer.write_batch(batch)
```

For the first source, the first batch contains `a1, Acme Limited`. The second source uses exactly the same loop for `b1, Acme Limited`. Leaving the `with` block closes the writer and signals that the source is complete. Don't `print()` a progress message to standard output: Melder would try to read the text as part of the table. Use standard error for diagnostics.

**To write your own source**, replace the connection and query first. Give the returned columns names that agree with `id_field` and your match fields, and update the schema and column conversion together. Keep the read loop. If you switch to a database server, choose a driver or cursor that fetches incrementally; splitting a list *after* downloading the entire result doesn't reduce its memory use.

### 4. Turn Melder's output into database writes

Between the last source read and the first sink write, Melder applies the matching rules from your job. In this fixture it looks for candidate names and scores exact name agreement: the IDs differ, but the two *Acme Limited* names match. The sink does not query the customers again. The script now reads Arrow batches from **standard input**, the incoming pipe. These columns describe results, not companies: a relationship has `a_id`, `b_id`, a `relationship_type`, and details such as its score. `match` means an accepted link; `review` means a pair for someone to inspect.

The [sink half of the script][python-script] does four things:

1. **Open the destination and begin a transaction.** `sqlite3.connect(args.database)` now opens `results.sqlite`. `BEGIN IMMEDIATE` starts a group of writes that SQLite can commit or undo together.
2. **Read the result columns.** `for batch in strict_batches(sys.stdin.buffer)` uses the [helper][python-helper] to check the stream as it reads. On the first batch the script creates a table named for the requested dataset, quoting the column names from the schema. It adds `run_id` so you can tell which job wrote a row.
3. **Insert one batch.** The script builds an `INSERT` statement (`sql`) with one `?` placeholder for the run ID and one for each result column. Each Arrow column becomes a list of values for *this batch*. `zip(*values)` turns the columns back into rows; `executemany` binds those values to the placeholders. A company name containing a quote is still data, not SQL:

   ```python
   values = [column.to_pylist() for column in batch.columns]
   db.executemany(sql, ((run_id, *row) for row in zip(*values)))
   ```

4. **Commit only on success.** When the helper sees the explicit end-of-stream message and the pipe closes normally, the script calls `db.commit()`. If the pipe breaks first, the helper raises an error. The script calls `db.rollback()`, reports failure and closes the connection. A half-delivered result must not look like a finished table. If no rows arrive, the example has nothing to insert and doesn't create a new table. If your application needs an empty table in that case, create it before the run.

**To write your own sink**, keep the read loop and replace the destination writes. For example, if you want to update a customer system automatically, select only rows where `relationship_type` is `match`. Don't treat a `review` as an accepted pair. If the destination doesn't support transactions, decide how you'll recognise already-written rows when retrying a failed run.

### 5. Choose which results you need

| Dataset for the sink | What you receive |
|---|---|
| `relationships` | Final matches and review decisions. |
| `unmatched` | Incoming B records with neither a match nor a review. |
| `candidate_edges` | The ranked shortlist, including alternatives that lost. |
| `field_scores` | Individual field scores and weights for the shortlisted pairs. |

For the last two datasets there are **two separate choices**: set `scoring_log.enabled: true` to capture the evidence, then add an `output.sinks` entry naming the dataset to send it to your program. Capturing evidence does **not** turn a losing candidate into a match. Two command sinks mean two processes per run, not one process per row. If no sink requests `unmatched`, Melder skips that export.

## Using another command instead of Python

If your team already has a compiled tool for reading company records, keep using it. The contract is the same: a source writes an Arrow stream to standard output; a sink reads one from standard input. The language doesn't matter.

[Read the compiled source program on GitHub][command-code]. This example is written in Rust but runs **beside** Melder. It checks that Melder asked for source A or B, takes the first argument as an input filename, and opens that file as an Arrow IPC **stream** (not CSV or an Arrow file-format document). It sends the schema first, then copies the batches to standard output and finishes the stream. To use such a program for A, specify a command like `[./read-companies, ./customers.arrow]`: the first item is your executable, the second its input.

To try the supplied program instead of writing one, build it and pass its path to the same example driver:

```bash
cargo build --locked --manifest-path examples/batch-integrations/command/Cargo.toml
python3 examples/batch-integrations/smoke.py /absolute/path/to/meld --command examples/batch-integrations/command/target/debug/melder-arrow-command-example
```

Append `.exe` to executable paths on Windows. `PASS compiled Arrow command` means the driver also ran a match using the compiled program for A. Python ran the check; the compiled reader itself doesn't need Python.

## Using Melder inside a Rust application

In the previous example, `meld` launched a Rust program. Here the relationship is reversed: **your Rust application calls Melder**. Choose this approach if you already have records in your application and want to use the decisions there. There is no `meld` executable to launch, pipe to manage, or Arrow table to build.

[Read the complete Rust application on GitHub][native-code]. It has three parts you can adapt separately:

1. **A reader (`BatchSource`).** The example's `Source::open` opens its CSV file and returns the column names. `next_batch` pairs each column name with its string value to form a Melder record. It returns `Some(rows)` while it has data and `None` at the end; `close` releases the reader. It takes just two rows at a time to exercise batching even with a tiny input. Your reader could instead take the next records from an iterator you already own.
2. **A destination (`BatchSink`).** The example's `Collector` declares which datasets it wants. Melder calls `begin`, then `write_batch` with the requested rows. Inside `write_batch`, `BatchRows::Relationships(rows)` gives you typed relationship rows: you can read `row.a_id`, `row.b_id` and `row.relationship_type` directly. The example collects rows to compare with expected results; a real application might write them as they arrive. Use `finish` to complete delivery and `abort` to clean up an unfinished delivery.
3. **The call that connects them.** After reading the matching configuration, the example creates a validated job, two sources and a collector. For a relationships-only run, the core call looks like this (using the types defined in the example):

   ```rust
   let job = BatchJob::new(config)?;
   let mut a = Source::new(reference_path);
   let mut b = Source::new(incoming_path);
   let mut sink = Collector {
       requested: vec![Dataset::Relationships],
       ..Collector::default()
   };
   run_batch_with_io(&job, &mut a, &mut b, &mut [&mut sink])?;
   ```

Run the application from the repository root with:

```bash
cargo run --locked --manifest-path examples/batch-integrations/native/Cargo.toml --no-default-features
```

Expect six `PASS` lines. The example tries relationships only, unmatched only, and both, with each of Melder's two batch assignment strategies. See the [native batch API guide](native-batch.md) for the supported settings and the [example's Cargo manifest][native-manifest] for how it depends on `melder`.

## Before running a connector on your own data

- **Paths:** Programs run from the folder containing the YAML. A bare name such as `python3` uses your executable search path. Melder's own relative file paths, unlike arguments read by a connector, still start from the directory where you launched `meld`.
- **Saved state:** A command-only job can still save accepted pairs in the **CrossMap** (default `crossmap.csv`). Without a CSV output directory, memory-mode batch match logs default to the launch directory. Give independent jobs separate working directories and explicit state paths.
- **Retries:** A retry opens both sources afresh. Each sink finishes independently. If one destination committed before another failed, check what was published before running the job again.
- **Limits and diagnostics:** Only run commands you trust. The [connector specification][wire] lists the exact columns, environment variables, limits of 4,096 rows and 16 MiB per batch, and 30-second deadlines for pipe operations and process exit. Batching limits connector buffering, not the memory the matching engine uses for the whole job.

### If your first custom job doesn't work

- **The example works, but your source can't find a table.** Check the filename passed to the script before changing the query. SQLite can create an empty database when given a nonexistent path; a typo can therefore look like a missing table rather than a missing file. For a source that should never create a database, open it read-only.
- **Melder reports a truncated stream.** Check that the source closes its Arrow writer normally and sends only Arrow data on standard output. Don't remove the sink's end-of-stream check to make the error go away: that check protects against partial writes.
- **The job finishes but you see no accepted pairs.** First check whether your sink received any `review` rows. Then request `unmatched` if you need to see which B records had neither outcome. An empty list of matches is not by itself a connector failure.

[examples]: https://github.com/judepayne/melder/tree/main/examples/batch-integrations
[driver]: https://github.com/judepayne/melder/blob/main/examples/batch-integrations/smoke.py
[python-script]: https://github.com/judepayne/melder/blob/main/examples/batch-integrations/python/sqlite_connector.py
[python-helper]: https://github.com/judepayne/melder/blob/main/examples/batch-integrations/python/melder_io_v1.py
[command-code]: https://github.com/judepayne/melder/blob/main/examples/batch-integrations/command/src/main.rs
[native-code]: https://github.com/judepayne/melder/blob/main/examples/batch-integrations/native/src/main.rs
[native-manifest]: https://github.com/judepayne/melder/blob/main/examples/batch-integrations/native/Cargo.toml
[wire]: https://github.com/judepayne/melder/blob/main/src/batch/connector/WIRE.md

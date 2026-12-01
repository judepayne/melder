← [Back to Index](./) | [Batch Mode](batch-mode.md) | [Configuration](configuration.md)

# Batch Integrations

Suppose your customer list lives in a database and a supplier sends you a second list of companies. You want to match the supplier's companies against your customers and write the results into a table your team already uses. You could export both lists to CSV, run Melder, then import the results. A batch integration lets you leave out those intermediate files.

A **source** supplies records to Melder. As in any [batch job](batch-mode.md), **A** is the reference list and **B** is the incoming list you want to match. A **sink** is the destination for a set of results. You choose the two sources and the destinations; Melder still uses your usual scoring rules and decides which pairs to accept or send for review.

| If you want to… | Use |
|---|---|
| Match files and write CSV, Parquet or a SQLite results database | The [built-in batch inputs and outputs](batch-mode.md). No connector code is needed. |
| Run a database query, or send results somewhere the built-in outputs don't cover | `meld run` with a **connector**: a program Melder starts to read or write data. The Python example below does both. |
| Run matching inside your own Rust application without starting `meld` | The [Melder library](#using-melder-inside-a-rust-application). No Python or Arrow is required. |

> [!NOTE]
> **What is Apache Arrow?** Arrow is a standard for representing a table as columns with names and types. For example, `a_id` can be text while `score` is a number. A connector can send a few hundred rows in that format without writing a file or loading the whole table first. **Arrow IPC** (inter-process communication) is how those batches travel between the connector and `meld`. **PyArrow** is the Python library that reads and writes them. You don't need an Arrow server or an Arrow database.

## Worked example: read two SQL queries and write back the matches

The [Python example](../examples/batch-integrations/python/sqlite_connector.py) uses SQLite so you can try it without a database server. Its input database has two tables, `a` and `b`. Each contains a record for *Acme Limited*, but the records have different IDs: `a1` and `b1`. The goal is to write the pair `a1, b1` to a `relationships` table in a separate results database.

### 1. Tell Melder where the data lives

Here is the input and output part of the job. For this layout, put the connector script and its [Python helper](../examples/batch-integrations/python/melder_io_v1.py) beside `job.yaml`. The rest of the job — match fields, thresholds and assignment — is ordinary [batch configuration](configuration.md).

```yaml
datasets:
  a:  # Reference customers
    id_field: id
    source:
      command: [python3, ./sqlite_connector.py, ./input.sqlite]
  b:  # Incoming companies
    id_field: id
    source:
      command: [python3, ./sqlite_connector.py, ./input.sqlite]

output:
  sinks:
    - dataset: relationships
      command: [python3, ./sqlite_connector.py, ./results.sqlite]
```

The same script appears three times because it has three jobs. Melder first starts it as the source for A, then as the source for B. Once matching is complete, Melder starts it as the sink for `relationships`. Melder tells each invocation which job it has; the YAML doesn't need different scripts for identical tables.

You can replace just one part of an existing job. For example, keep `datasets.b.path` to read the supplier list from CSV and use the Python query only for A. On each side, choose either `path` or `source`, not both. On output, a command sink can run alongside the built-in file or SQLite outputs.

### 2. Read a little at a time

For a source, the script checks which table Melder requested and runs this query (`side` has already been checked to be `a` or `b`):

```python
cursor = db.execute(
    f"SELECT CAST(id AS TEXT), COALESCE(name, '') FROM {side} ORDER BY id"
)
```

The first column gives each record its ID. Keep IDs unique within each input and send them as text so identifiers such as `0012` retain their leading zeros when stored as text. The second column is the company name used for matching. If you adapt the query, the names you return must agree with the fields in your job.

The script declares its two column names and types (its **schema**) before reading any rows. Then it calls `cursor.fetchmany(256)`, packages those rows as an Arrow batch and sends it to Melder. It repeats until the query is exhausted. An empty query still sends a schema. When adapting this to another database, use a driver that fetches rows from the server incrementally; splitting a list *after* fetching the entire query doesn't save that memory. This limits the work the connector holds at once, not the memory Melder needs for matching.

### 3. Choose which results to write

The example asks only for `relationships`. That includes accepted pairs (`relationship_type = 'match'`) and pairs needing review (`'review'`). If your application needs **only confirmed matches**, filter on `'match'`; a review is not an accepted link.

| Output dataset | What it contains |
|---|---|
| `relationships` | The final matches and review decisions, after assignment. |
| `unmatched` | Incoming B records left without a match or review. |
| `candidate_edges` | The ranked shortlist considered before assignment, including alternatives that lost. Requires `scoring_log.enabled: true`. |
| `field_scores` | The individual field scores and weights behind those shortlisted pairs. Also requires `scoring_log.enabled: true`. |

If nobody requests `unmatched`, Melder doesn't build an unmatched export. If you want it as well, add a second `output.sinks` entry with `dataset: unmatched`. That starts a second program **once for the dataset**, not once per row.

In the example, the relationships sink opens a database transaction, reads the incoming batches and inserts the rows. It commits only when it receives a complete stream. If the program receives half a result and the connection breaks, it rolls back rather than publishing what looks like a complete table. The [full script](../examples/batch-integrations/python/sqlite_connector.py) shows the inserts and error handling; the helper handles reading the stream.

### Try it and check the result

Use a `meld` binary built with command connector support (`connector-ipc` if building from source). Use the [examples](../examples/batch-integrations/README.md) from the same checkout or release tag as the binary. The Python helper is included with the examples, not installed from PyPI. From the repository root:

```bash
python3 -m pip install pyarrow
python3 examples/batch-integrations/smoke.py /absolute/path/to/meld
```

On Windows, use `py -3` in place of `python3`. The example driver uses that interpreter, creates temporary databases, writes the complete configuration and runs `meld run`. It checks that the destination contains exactly `a1, b1`, then deliberately interrupts a stream to check that a partial result is **not** committed. No model download is needed. Look for:

```text
PASS packaged meld SQLite A/B -> relationships
PASS strict EOS and transactional abort
```

Here **EOS** means *end of stream*: an explicit message that the sender has finished. A pipe closing without that message is an error, not a successful empty result.

## Using another command instead of Python

Melder doesn't require a connector to be written in Python. If your team already maintains a tool for reading company records, it can supply A as long as it writes the same Arrow stream. Set `source.command` to the executable followed by its arguments, for example `[./read-companies, ./customers.arrow]`. The program writes data to standard output; a sink reads data from standard input. Keep diagnostic messages off the data stream.

The [compiled command example](../examples/batch-integrations/command/) reads an Arrow stream and supplies it as source A. It is written in Rust, but runs as a **separate program**: it does not link to Melder. To build it and check the result against the Python example:

```bash
cargo build --locked --manifest-path examples/batch-integrations/command/Cargo.toml
python3 examples/batch-integrations/smoke.py /absolute/path/to/meld --command examples/batch-integrations/command/target/debug/melder-arrow-command-example
```

Append `.exe` to executable paths on Windows. Look for `PASS compiled Arrow command`. Python runs the check here; the compiled connector itself doesn't need it.

## Using Melder inside a Rust application

If your Rust application already owns the records, there's no need to turn them into an Arrow stream and launch a command. Instead, use the `melder` crate. Your application supplies two readers implementing `BatchSource` and a destination implementing `BatchSink`, then calls `run_batch_with_io`. For example, a relationships sink can pass accepted IDs straight to another function in the same application.

The [standalone Rust example](../examples/batch-integrations/native/) does this without Python, Arrow, or the `meld` executable. It runs both graph and greedy assignment and checks three output choices for each: relationships only, unmatched only, and both together.

```bash
cargo run --locked --manifest-path examples/batch-integrations/native/Cargo.toml --no-default-features
```

Expect six `PASS` lines. See the [native batch API guide](native-batch.md) for supported configuration and how to implement the readers and destination.

## Before running a connector on your own data

- **Paths:** A command runs from the folder containing its YAML. `./read-companies` looks in that folder; `python3` looks on your executable search path. List the executable and each argument separately. Melder's own relative file paths still start from the directory where you launched `meld`.
- **Saved state:** A command-only job can still save accepted pairs in the **CrossMap** (the default is `crossmap.csv`). Without a CSV output directory, memory-mode batch match logs default to the launch directory. Give independent jobs separate working directories and explicit state paths.
- **Retries:** A retry opens both sources afresh; it doesn't resume a database cursor. Each sink finishes independently. If one destination committed before another failed, rerunning can duplicate the first destination's rows. Check what was published before retrying.
- **Writing your own connector:** Only run commands you trust. The [connector specification](../src/batch/connector/WIRE.md) lists the environment variables Melder sets, the exact output columns, the limits of 4,096 rows and 16 MiB per batch, and the 30-second deadlines for pipe operations and process exit.

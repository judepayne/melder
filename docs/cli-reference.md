← [Back to Index](./) | [Configuration](configuration.md) | [API Reference](api-reference.md)

# CLI Reference

`meld run --config job.yaml` also supports argv-based Arrow IPC sources/sinks
when built with `connector-ipc`; see [Batch integrations](batch-integrations.md)
for runnable Python and compiled-command examples.

On Windows, replace `meld` with `meld.exe` in all commands below.

## Installing the Binary on Your PATH

After building or downloading the binary, place it somewhere on your `PATH` so you can run `meld` from any directory.

**macOS / Linux:**

```bash
# From a release tarball
sudo cp target/release/meld /usr/local/bin/

# Or install via cargo (if you have Rust installed)
cargo install --path .
```

**Windows:**

```cmd
REM Add the build output directory to your PATH
set PATH=%PATH%;C:\path\to\melder\target\release\

REM Or copy meld.exe to a directory already on PATH, e.g.
copy target\release\meld.exe C:\Users\You\AppData\Local\Programs\
```

You can also download pre-built binaries from the [GitHub Releases](https://github.com/judepayne/melder/releases) page.

---

All commands accept `--log-format json` for structured log output.
Logs go to stderr; command output goes to stdout.

## `meld validate`

Parse and validate a config file without loading data or running
anything. Catches missing fields, invalid method names, bad threshold
values, and malformed blocking rules. Use this to check a config before
committing to a long batch run.

```bash
meld validate --config config.yaml
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to YAML config file (required) |

## `meld run`

Run batch matching: load both datasets, score every B record against the
A-side pool, and produce output files. During scoring, events are
written to a match log. At the end of the run, the build pipeline reads
the match log to produce `relationships.csv` (confirmed matches and
review-band pairs), `unmatched.csv`, an optional SQLite output database,
and `candidates.csv` (when the scoring log is enabled). Parquet
versions of the same three files are also produced when
`output.parquet_dir_path` is set (requires the `parquet-format`
feature). The cross-map is updated with auto-matched pairs so that
re-running skips already-resolved records.

```bash
meld run --config config.yaml
meld run --config config.yaml --dry-run
meld run --config config.yaml --limit 500 --verbose
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to YAML config file (required) |
| `--dry-run` | | Validate config, load data, print what would be processed, then exit. No matching or output files. |
| `--limit` | | Process only the first N B records. Useful for quick sanity checks on large datasets. |
| `--verbose` | `-v` | Print job metadata, dataset paths, and threshold values at startup. |

## `meld serve`

Start the live-mode HTTP server. Datasets are loaded (into memory or
SQLite, depending on whether `live.db_path` is set), embedding and
blocking indices are built, and the match log is replayed for crash
recovery. Once ready, the server accepts requests on the configured
port. Admin endpoints (`POST /admin/flush`, `POST /admin/shutdown`) are
available for on-demand output generation. See [API Reference](api-reference.md)
for endpoint details.

```bash
meld serve --config config.yaml --port 8090
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to YAML config file (required) |
| `--port` | `-p` | TCP port to listen on (default: 8080) |

## `meld enroll`

Start the enroll-mode HTTP server for single-pool entity resolution.
Records are enrolled into one growing pool and scored against everything
already there. Designed for graph-based ER workflows and deduplication.
Uses a simplified config format with `field:` instead of
`field_a:`/`field_b:`. Admin endpoints (`POST /admin/flush`,
`POST /admin/shutdown`) are available for on-demand output generation.
See [Enroll Mode](enroll-mode.md) for full details.

```bash
meld enroll --config enroll_config.yaml --port 8090
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to enroll-mode YAML config file (required) |
| `--port` | `-p` | TCP port to listen on (default: 8080) |

## `meld export`

Generate output files from an existing match log without re-running
scoring. Uses the same build pipeline as batch end-of-run,
`POST /admin/flush`, and `POST /admin/shutdown` — one implementation,
same output shape. Reads the match log (and optional scoring log) to
produce any combination of CSVs, Parquet files, and the SQLite output
database.

This is the primary way to generate outputs from a live or enroll
server's match log. It can also rebuild batch outputs with different
config options (e.g. adding `output.db_path`) without re-scoring.

```bash
meld export --config config.yaml --out-dir export/
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to YAML config file (required) |
| `--out-dir` | `-o` | Output directory for exported files (required) |

Produces `relationships.csv` and `unmatched.csv` in the output directory.
If `output.parquet_dir_path` is set, also produces
`relationships.parquet` and `unmatched.parquet` (requires the
`parquet-format` feature). If `output.db_path` is set in the config,
also produces the SQLite database. When a scoring log file exists
(from running with `scoring_log.enabled: true`), also produces
`candidates.csv` / `candidates.parquet` (rank 2+ candidates) and
populates the `field_scores` table in the SQLite database. For a completed graph batch with its run-associated scoring log, export also reproduces the all-ranks `candidate_edges` and per-field evidence in the configured formats. The final assignment remains in `relationships`.

For live matching, the store and its seed data supply the records; a score or rank is not a substitute for confirmed CrossMap membership. With SQLite live storage, configured Parquet output is built from the authoritative database. For enroll, the export lists the returned candidate edges (including rank one), not one-to-one confirmations. Use the original pool seed file if one was configured. Batch mode writes its requested outputs at end-of-run.

## `meld tune`

Run the full batch pipeline without writing any output files, then print
a diagnostic report: score distribution histogram, per-field statistics
(min/max/mean/median/stddev), threshold analysis showing how the current
thresholds split your records, and suggested threshold values based on
percentiles.

```bash
meld tune --config config.yaml
meld tune --config config.yaml --verbose
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to YAML config file (required) |
| `--verbose` | `-v` | Show current threshold values at startup. |

See [Accuracy & Tuning](accuracy-and-tuning.md) for a detailed guide on
interpreting the tune output, a worked example with the benchmark
dataset, and the recommended weight-tuning workflow.

## `meld cache build`

Pre-build embedding index caches for one or both sides. Encodes all
records through the ONNX model and writes the resulting vectors to disk
so that subsequent `meld run` or `meld serve` invocations start
instantly instead of re-encoding. This is especially useful when the
same dataset is matched repeatedly with different configs or thresholds.

```bash
meld cache build --config config.yaml
```

| Flag | Short | Description |
|------|-------|-------------|
| `--config` | `-c` | Path to YAML config file (required) |

## `meld cache status`

Show the status of each cache file: whether it exists, its size on
disk, and the number of records it contains (for index files).

```bash
meld cache status --config config.yaml
```

## `meld cache clear`

Delete stale cache files. The default behaviour is *smart*: it computes
the cache filename that the current config expects (derived from a hash
of the embedding field names, order, and weights) and deletes only files
that do **not** match — i.e. files left over from a previous config that
are now unreachable. The current valid cache is left untouched.

Use `--all` to delete everything regardless.

```bash
# Smart clear: delete stale files only (safe to run before any rebuild)
meld cache clear --config config.yaml

# Full wipe: delete all cache files including the current valid ones
meld cache clear --config config.yaml --all
```

| Flag | Description |
|------|-------------|
| `--all` | Delete all cache files, including the current valid cache. Forces a cold rebuild on the next run. |

**When to use `--all`**: after changing the embedding model, or when
you want to reclaim disk space and are happy to re-encode from scratch.

**When the smart default is enough**: after changing field weights,
adding a new match field, or renaming fields. These all change the spec
hash, so the old cache files become unreachable automatically — the
smart clear finds and removes them without touching anything current.

## `meld crossmap stats`

Show cross-map statistics: total matched pairs, and coverage as a
percentage of both A and B datasets. Loads the datasets to compute
totals.

```bash
meld crossmap stats --config config.yaml
```

## `meld crossmap export`

Export the cross-map to a csv file at a specified path. Useful for
backing up the current state or transferring matches to another system.

```bash
meld crossmap export --config config.yaml --out matches.csv
```

| Flag | Short | Description |
|------|-------|-------------|
| `--out` | `-o` | Output file path (required) |

## `meld crossmap import`

Import match pairs from a csv file into the cross-map. The csv must have
columns matching the configured `a_id_field` and `b_id_field`. Pairs are
merged with any existing cross-map entries — duplicates are ignored.

```bash
meld crossmap import --config config.yaml --file pairs.csv
```

| Flag | Short | Description |
|------|-------|-------------|
| `--file` | `-f` | Input csv file path (required) |

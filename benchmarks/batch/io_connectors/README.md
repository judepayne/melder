# Private native Phase 1 baseline evidence

Baseline: `412808363a84a6d2d9d7a94050fa5e1f65c7f76f` (HEAD), supplied source archive `/tmp/melder-io-baseline.r3Ce1t`. No connector or production code changes; no review requested or performed.

## Reproduce

From the repository root:

```sh
python3 benchmarks/batch/io_connectors/capture.py
```

The script builds `cargo build --locked --release --manifest-path /tmp/melder-io-baseline.r3Ce1t/Cargo.toml --target-dir /tmp/melder-io-baseline.r3Ce1t-private-target`, then exercises the release binary in fresh temporary directories. Override `BASELINE_SOURCE` / `BASELINE_TARGET` when relocating the archive. Only evidence beneath this directory is replaced. Templates use `${FIXTURES}` and `${RUN}` as path placeholders; the script renders absolute paths. `evidence/commands.json` contains exact commands, working directories and exit codes. `environment.json` records binary and lock hashes and host information; toolchain versions and command stdout/stderr are retained. `sha256.json` hashes the durable files (excluding itself).

## Observations

Both graph (default approximate mode) and explicit greedy:

- Validate, dry-run, limit=1, full run and explicitly selected completed-log export exit 0.
- Dry-run leaves only the config in the fresh run directory; it creates no output there.
- Full run yields b1/a1 exact-name match (1), b2/a2 fuzzy-name match (0.968), b3/a3 review (0.7333), and b4 unmatched. A4 is an unused reference.
- Scoring uses fuzzy ratio weight 0.8 and exact country weight 0.2. Country blocking and BM25 name retrieval supply candidates. The BM25 scoring entry has zero weight: without that method entry, this baseline produced no candidates even with top-level `bm25_fields`. No embedding scoring fields are present.
- A config without `live.match_log_path` cannot export batch results: exit 1, message says export is for live mode. Completed historical batch export succeeds when `live.match_log_path` explicitly selects the generated native batch log.
- Graph export with its completion marker removed fails (exit 1), rather than publishing an incomplete graph result. This is synthetic truncation, not an injected runtime crash.

`golden/{graph,greedy}/` contains file-based CSV goldens sorted by data rows, with original headers. Capture asserts end-of-run and completed export CSV headers and row multisets agree for every generated golden file. Raw outputs, limit outputs, immutable completed logs, scoring evidence and SQLite table extracts are under `evidence/`. Graph and greedy match reasons legitimately differ. The limit exercise uses separate paths from full run so persisted claims cannot hide records.

## Limitations

Small native CSV/memory-backend fixture only: no connector, authentication, network transport, streaming, Parquet, SQLite input backend, embedding scoring, adversarial graph contention, throughput benchmark or full test matrix. The baseline still initializes a CPU encoder despite no embedding fields; model/cache availability is an environmental dependency (this host had it available). These runs do not prove model-free startup. Runtime timestamps, paths, hash-map ordering and log names are not stable byte goldens; CSV row normalization is intentional. SQLite extracts are evidence, not a schema compatibility guarantee. The archive has no `.git`; supplied baseline provenance is taken from the task and current HEAD, not independently authenticated archive identity. Initial clean release build succeeded in approximately 91 seconds; retained script build log is the subsequent locked incremental check. Evidence is private baseline capture, not a public contract or performance claim.

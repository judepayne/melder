# Batch I/O connectors — initial design

Status: proposed for owner review, not implemented. Branch `feature/batch-io-connectors`, from `4128083`. All three phases, documentation and acceptance results belong on this branch. Merge only after owner acceptance. No changes to the live or enroll interfaces, scoring policy, assignment, or encoder protocol.

## Goal and boundary

A batch job consumes two sources (A reference, B queries) and delivers named result batches to one or more sinks. A connector describes how to read or deliver data, not which pairs match. Run existing file jobs unchanged, let a Rust application call the same orchestration directly, and allow the stock `meld` executable to call independently deployed Python or other executable connectors. No Python embedded in the engine; no Rust dynamic library ABI. The memory goal is bounded **additional I/O buffering**, not bounded graph assignment memory or immediate results for each incoming B.

Today `src/data/mod.rs::stream_dataset` is a path-dispatched chunk callback, not a trait. `src/cli/run.rs` uses it for SQLite scratch, but memory startup (`src/state/state.rs` and the B preparation in `run.rs`) loads complete maps. `src/batch/engine.rs::run_batch` already consumes populated stores and indexes; leave that algorithm below the new public runner. `src/output/build.rs::OutputBuilder` holds materialized result collections before choosing format-specific writers. SQLite greedy CSV also has a separate legacy writer; `src/output/shortlist.rs` streams optional evidence. Adding a callback after `OutputBuilder::write` would miss the main output memory opportunity. `RecordStore` remains the internal storage abstraction, not the external source contract.

## Phase 1 — contracts and library runner

One fallible pull trait, `BatchSource`, with one instance per side. Open supplies a schema even for zero rows; `next_batch` returns owned, bounded batches or EOF, not a whole dataset or a required row count. Reject missing ID columns, oversized/invalid connector batches and mismatched schemas with source/side context. Preserve existing file semantics for required fields, empty values, duplicate IDs, ordering, limits and validation. Specify those with baseline fixtures before translating file loaders. Start with UTF-8 named input fields mapping to Melder’s string records; connectors explicitly convert database types, using a documented null/empty policy. No need for A and B database cursors to be open simultaneously. Close/release even on early stop and errors. Do not assume repeatable reads: consume a connector once, then use the store. No fast unchanged-source cache hit based on script path or YAML. Preserve file cache identity; a versioned trustworthy snapshot identity is a possible later optimization.

One fallible push trait, `BatchSink`. Each instance declares datasets of interest. `begin(run metadata, schemas)` → zero or more `write_batch(dataset, borrowed rows)` → `finish`; best-effort `abort` on failure. Borrowing is synchronous: no unbounded mailbox, no ownership transfer by default. A sink that buffers internally is responsible for its own limit. Multiple sinks consume the same logical rows; a slow sink backpressures delivery. All interested sinks get the schema and completion even for an empty dataset. Typed batches must preserve identifier strings (including leading zeros), optional values, numeric precision and rank; never round-trip through CSV for native integration.

Result datasets: `relationships` (confirmed + review, not just newly accepted pairs) and `unmatched`; with `scoring_log.enabled`, also `candidate_edges` (all returned ranks) and `field_scores`. Reject requests for diagnostic datasets if capture is off; a subscription never silently enables logging. Legacy `candidates` is a compatibility projection, not a fifth independent evidence stream. The persistent SQLite sink additionally needs A/B record snapshots, metadata and indexes/views: give built-in sinks scoped, batched access to those auxiliary inputs without requiring every external sink to consume them. Preserve existing logging-off SQLite detail. Match/scoring WALs, vector caches, scratch DB and CrossMap persistence are engine responsibilities, not sinks.

Proposed Rust surface: `run_batch_with_io(job, source_a, source_b, sinks) -> Result<BatchReport, BatchError>`; names illustrative. Separate matching settings from file paths so native callers do not invent dummy files. Runner owns preparation, resources, gates, and cleanup; the caller supplies traits, not a pre-built index. Native row/batch types must not require Arrow, Python, or the Parquet feature. Keep existing public engine entry points compatible. First prove the API with a Rust in-memory test source and collecting/slow/failing test sinks.

## Phase 2 — migrate built-in batch paths

Route batch files through source adapters and hide storage choice behind ingestion. Stream into the selected collection without a second complete source copy; preserve memory index building, SQLite bulk insertion, source validation and failure propagation. Keep batch dry-run non-destructive: do not launch sinks; don't claim an exact size for a one-shot source without reading it. Document whether validation opens external sources; prefer static validation with no command execution.

After successful assignment/publication, produce schema-defined rows in chunks and dispatch them once. Use authoritative final membership and recorded decisions, including protected pairs, reviews and isolates; stream evidence from the completed run’s own log. Do not rerun scoring or infer final pairs from shortlisted edges. For memory graph WAL reconstruction and direct SQLite results, share row semantics, not a requirement to copy the entire store into output maps. Existing unavoidable solver/result state is not an excuse to create an extra full export table. Profile current materialization and identify any residual whole-run state in acceptance evidence. Keep file/DB outputs behind sink implementations, including existing formatting, empty-file, temp-file, legacy greedy CSV and SQLite schema behavior. Do not rewrite shared live/enroll replay as a prerequisite. Offline batch replay must still reject incomplete graph runs and use the correct run’s evidence.

Fail before opening sinks if scoring/assignment fails. If delivery fails, stop further writes, close sources and abort unfinished sinks; report the failing dataset/sink and which sinks already finished. Do not implicitly reverse completed assignment, retry non-idempotent writes or promise atomic commit across Kafka, files and databases. Preserve current guarantees for existing sinks. External consumers needing exactly-once semantics must design their own transactional/idempotent publication.

## Phase 3 — stock CLI connectors, examples and documentation

Keep current `datasets.{a,b}.path` and `output.*_path`. Proposed alternative: a dataset has either `path`/`format` or `source`, never both; `id_field` stays on the dataset. Add `output.sinks` alongside built-in outputs; custom-only output is valid. Validate this surface only for batch. Example **proposed** syntax:

```yaml
datasets:
  a:
    id_field: entity_id
    source: {command: [python3, ./customers.py]}
  b:
    id_field: counterparty_id
    source: {command: [python3, ./counterparties.py]}
output:
  sinks:
    - dataset: relationships
      command: [python3, ./write_relationships.py]
    - dataset: unmatched
      command: [./publish-unmatched]
```

Use argv (no shell interpolation); define the connector working directory as the YAML directory, without changing legacy file path resolution. Python and native executable connectors use one protocol. One command invocation per source or per sink subscription per run, not per row/batch. Use an Arrow IPC **stream** with a schema then bounded record batches, one dataset/schema per pipe. Source stdout → Melder; Melder → sink stdin. Diagnostics on stderr, drained concurrently; no ad-hoc prints on data channels. Specify a version and dataset/run identity out of band (e.g. documented environment fields). Enforce schema, frame/batch-size limits and orderly EOF plus successful child exit, including for empty streams. Design cancellation and child cleanup for broken pipes, early exit and stuck children; do not accept a truncated stream or hang waiting on a full stderr pipe. Streaming Arrow IPC avoids per-row JSON but is not zero-copy over pipes. Feature-gate connector dependencies separately from file Parquet support.

Provide a Python helper exposing a yielding source and `write_batch` sink lifecycle, and a raw command protocol usable without the helper. An embedded Rust application supplies traits directly; no IPC or serialization. Keep SDK/versioning minimal until an independent example builds against the public crate without internal imports.

New **Batch integrations** documentation page, linked from docs index, batch guide, CLI and config reference. Lead with a fully runnable Python example: two paged database queries as A/B, schema declarations, YAML and a transactional database sink; explain server-side fetching, abort/cleanup, trusted executables, credentials via environment, and how to verify row counts and matches. Use a locally reproducible fixture; distinguish client-side chunking from a driver that buffers an entire result set. Shorter second section: standalone command with schema/wire contract, argv, stderr, EOF and exit codes. Moderate third section: complete Rust application using the `melder` library (no `meld` binary), implementing a source and sink, invoking the runner and handling errors. Run all three examples as acceptance tests, not just snippets. Document memory limits, partial delivery and optional evidence subscriptions.

## Acceptance and handoff

Freeze goldens and locked release baseline at `4128083` before refactoring. In each phase test graph and greedy, both storage backends, logging on/off, each sink alone and combined. Compare logical rows, IDs, ranks, overall/field scores, protected links and losing rank-one candidates against baseline; verify legacy file schemas and SQLite auxiliary tables/views. Cover zero rows, duplicate IDs, late read error, schema drift, connector crash, slow consumer, early close, finish failure and multiple sinks with partial delivery. Test a cold/warm file-cache job and changed connector contents. Run default, flat-only and all-feature tests, formatting, Clippy, existing live/enroll/accuracy gates and feature combinations for IPC independent of Parquet. No contract changes to HTTP, WAL or scoring.

Measure baseline vs branch on the same fixed inputs, separating input, scoring/assignment, output, end-to-end wall and peak RSS. Compare built-in sinks and Rust/Python pass-through separately. Isolate I/O buffering with a fixed batch limit, progressively larger input and a deliberately slow sink; measure the connector processes too. Small-case parity alone is not a memory or throughput acceptance result. Report regressions and residual materialization explicitly for owner acceptance before merge.

Confirmed: each external sink subscription launches one process per run for its dataset, not one per batch. Requesting both `relationships` and `unmatched` launches two processes; requesting only `relationships` launches one. Do not assemble, serialize or write an export dataset that no sink requests. This does not change matching, internal accounting, or the datasets requested by existing built-in sinks. Separate command sinks do not share a transaction.

Confirmed: embedded Rust callers can implement both traits and run a complete batch job without Apache Arrow. No Arrow types in the required public contracts and no Arrow dependency in the library's default feature set. Acceptance: build and run the embedded Rust example with neither IPC nor Parquet enabled, and check its resolved dependency tree excludes Arrow. Users may opt into Arrow-backed adapters or Parquet separately.

Confirmed: the standard distributed `meld` binary supports Python and other command connectors out of the box. Release acceptance runs a connector against the packaged binary without a custom build. This does not change library defaults.

Confirmed: v1 has no connector checkpoints or mid-run resume. A retry is a fresh batch that reopens both sources; database contents may have changed. It does not undo or deduplicate a prior sink publication. This leaves existing completed-run export/replay behavior unchanged.

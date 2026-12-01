# Phase 2 final snapshot acceptance: NOT ACCEPTED

## Scope / provenance

Executed all **96 cases serially**, not a subset, against `/tmp/melder-io-final-7qe988on`: a private copy of tracked files plus all untracked `src/` production files. Exact per-file hashes and initial git status: `source-snapshot.json`. No production edits, review or commit performed.

Private build: `cargo build --locked --release --features parquet-format`, target `/tmp/melder-phase2-target-final`; successful, 206.06 seconds. Python `/Users/jude/.pyenv/versions/3.13.3/bin/python3`, PyArrow 23.0.1 (available baseline capture environment). Runtime fixtures, logs, outputs, scratch DBs and caches: `/tmp/melder-phase2-w53ajqu_`. Binary/lock hashes: `environment.json`.

**Source continued changing during capture.** `diagnosis.json` lists 16 archived production files whose current working-tree hashes differ. Results apply exactly to the captured start snapshot, NOT subsequent edits or the now-current tree. No mixed-source binary was used. A new stable-source capture is pending.

Matrix: graph/greedy × memory/SQLite scratch × scoring evidence off/on × CSV/Parquet/SQLite/all-three × full/limit=1/protected preloaded a4↔b1.

## Concrete results vs baseline

- Batch runs: **72/96 succeeded; 24 failed**, versus baseline 96/96 success.
- All 24 failures are evidence-enabled SQLite-output or combined-output cases, spanning both strategies, both backends and all three scenarios.
- Successful memory runs: 36/48; successful SQLite-scratch runs: 36/48.
- Current exports **36/36 passed**, copied-historical exports **36/36 passed**, versus 48+48 baseline. Missing coverage reflects failed memory batch cases, not successful export parity.
- 36 successful SQLite-scratch cases have no native segment and therefore no export attempt; baseline had this limitation for all 48 SQLite-scratch cases.
- Exact baseline comparison: **59/96 case records differ**, 117 changed case/phases and 590 changed table snapshots. These raw counts include missing outputs from failures and nondeterministic greedy limit selection; they are not 590 independent regressions. `differences.json` preserves original comparison, `diagnosis.json` preserves exact expected/actual schemas and rows.
- Analyzer: 360 run/export, 48 cross-sink, 264 standalone/combined checks; **93 differences** = 76 run/export + 12 cross-sink + 5 standalone. Baseline: 552/96/276 checks and 25 differences. Reduced candidate check coverage is not an improvement.
- Serial batch wall time: memory 490.67 s (8.219–14.087 s each); SQLite 1.042 s (.01234–.04569 s each). Baseline 504.10/.887 s. These startup-inclusive tiny-fixture numbers, including failures, are NOT speedup evidence.

## Diagnosed discrepancies / pending parity

1. **Blocking SQLite evidence regression.** Expected exit 0 and evidence tables, as baseline. Actual exit 1: `foreign key mismatch - "field_scores" referencing "candidate_edges"` (12 cases), or the same prefixed `Failed to export shortlist evidence:` (12). In the captured source `src/output/db/stream.rs:158` creates `candidate_edges` without a primary/unique key; `src/output/shortlist.rs:116–119` uses `CREATE TABLE IF NOT EXISTS` (cannot repair the existing table), then creates the `(a_id,b_id)` foreign key referencing it. SQLite rejects the nonunique parent key. This diagnosis is of archived code; the working tree has since changed.

2. **Scoring-disabled SQLite output differs from baseline and replay.** Representative `graph-memory-plain-sqlite-full`: expected zero field_scores and `scoring_log_enabled=false`; actual **9 field_scores** and `true`. Same full greedy case. Its export returns zero rows and `false`. Analyzer identifies field_scores/metadata mismatches across graph and greedy plain SQLite/combined cases. This is not four-decimal rounding.

3. **SQLite schema/table drift.** Representative plain full output: expected no `candidate_edges` or `unmatched` tables in baseline; actual empty candidate_edges and unmatched row `{side:B,id:b4,best_id:null,best_score:null}`. Greedy replay lacks these tables, so run/export schema parity fails. Treat as explicit compatibility decision/fix pending, not silently equivalent.

4. **Protected relationship reason differs on greedy memory run vs replay.** Expected replay parity with run: a4↔b1 has null score/rank and empty reason in run; actual replay has `reason=crossmap` (CSV empty string versus replay `crossmap`; typed sinks analogous). Selected protected pair is retained, but metadata is not identical. Baseline protected replay comparison passed. Observed across CSV, Parquet and SQLite output variants.

5. **12 greedy SQLite cross-sink representation differences persist from baseline.** CSV classification/field-score projection differs from Parquet/SQLite relationship_type/reason/rank projection. Do not mark these fixed. Failed combined evidence cases can leave partial non-SQLite outputs; do not interpret those as a successfully published combined run.

6. **5 standalone/combined differences involve greedy memory limit selection.** Baseline already had 13 such differences. Independent unordered limited-query runs do not supply a universal chosen-ID oracle; these are retained, not labeled deterministic sink regressions.

The additional broad inventory in `diagnosis.json` includes automatically requested export CSV tables absent from non-CSV runs; its 172 all-table run/export differences therefore intentionally exceed the analyzer's 76 selected-sink parity differences. Use analyzer counts for acceptance, and diagnosis for exact expected/actual details.

## Limits

Historical exports replay copied same-version completed segments with adjacent scoring sidecars, not old-format migrations or candidate replay of baseline-produced history. No SQLite-scratch historical exports, embeddings, remote connectors/authentication, large-input throughput, crash injection or Rust test-suite claim. All remaining fixes require a fresh private candidate build and serial matrix; no production changes were made here.

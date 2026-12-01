# Phase 2 native I/O acceptance

**Start here:** the [output-corrected capture](evidence/output-corrected/REPORT.md) supersedes `final` and `verified` for compatibility. All 96 runs succeeded and candidate replay of the 48 original historical logs matched exactly. Independent limited greedy-memory jobs can select different queries, including on the baseline. The [10k scratch follow-up](regression/settled/scratch-remediation.md) covers the later scratch-only file inventory correction and final index: CSV row multisets and CSV/Parquet filenames agree, but this all-sink workload still took about **20% longer** than baseline on warm runs. The [settled validation](regression/settled/README.md) separates retrieval variation from same-history export differences. These are workload-specific results, not a throughput guarantee. Earlier captures and limitations below are historical evidence, not the latest verdict. Owner acceptance is outstanding.

## Reproduce / final branch handoff

From repository root (Python 3 + `pyarrow`, Rust toolchain, cached model required):

```sh
python3 benchmarks/batch/io_connectors/phase2/acceptance.py \
  --source /tmp/melder-io-baseline.r3Ce1t --label baseline
python3 benchmarks/batch/io_connectors/phase2/analyze.py \
  benchmarks/batch/io_connectors/phase2/evidence/baseline

# Run only after candidate changes settle; preferably archive candidate source to /tmp first.
python3 benchmarks/batch/io_connectors/phase2/acceptance.py \
  --source /tmp/FINAL_CANDIDATE_SOURCE --label final \
  --compare benchmarks/batch/io_connectors/phase2/evidence/baseline
python3 benchmarks/batch/io_connectors/phase2/analyze.py \
  benchmarks/batch/io_connectors/phase2/evidence/final
```

Do not run captures concurrently. Builds use `--locked --release --features parquet-format` with private `/tmp` target directories. All binary executions, copied fixtures, caches, scratch databases, outputs, logs and exports are outside Dropbox; only durable evidence is copied/written here. Commands, return codes, elapsed wall time, stdout/stderr, binary/lock hashes, platform, exact typed rows and schemas are retained. `--skip-build --resume` resumes a label from its recorded private work directory after interruption. Use a fresh label for an independent capture. Results are saved after each case; scripts report differences rather than declaring every difference a regression.

The 96-case product is graph/greedy × memory/SQLite scratch × scoring evidence off/on × CSV/Parquet/SQLite standalone/all-three × full/limit=1/protected-preloaded-link. Protected fixture preloads a4↔b1 despite b1's exact a1 candidate. Outputs retain schemas and sorted row multisets, including SQLite record tables and PRAGMA column types/nullability/keys. Comparison excludes timestamped log filenames but does not suppress schema or row changes. Four-decimal numeric normalization is used **only** for cross-sink semantic checks, matching CSV relationship precision; baseline/final and standalone/combined comparisons remain exact.

## Captured baseline

`evidence/baseline`: archived source `/tmp/melder-io-baseline.r3Ce1t`; all 96 batch runs exited 0. All 48 memory cases supplied a native batch segment; 48 current and 48 copied-historical exports exited 0. SQLite scratch cases supplied no `.ndjson` segment under their private case directories, so those 48 cases have explicit export limitations, not invented successful exports.

Analysis performed 552 exact run/export table comparisons, 96 cross-sink semantic comparisons and 276 standalone/combined comparisons. All run/export comparisons passed. There are **25 reported baseline differences**, retained in `analysis.json`:

- 13 standalone/combined differences occur in greedy memory `--limit 1` cases. Observed selected query differs (one CSV-only run has no relationship, combined selects b2). These independent runs do not establish deterministic limited-query selection; do not mistake their raw row delta for a sink regression.
- 12 cross-sink differences are greedy SQLite relationships: CSV has `classification=auto/review` and per-field score columns, whereas Parquet/SQLite have `relationship_type=match/review`, reason/rank and a different projection. This is an observed baseline schema/semantic representation mismatch, not normalized away.

Native CSV relationships use four-decimal score strings, Parquet/SQLite preserve floating values, CSV empty nullable cells correspond to Parquet nulls, and typed evidence schemas retain numeric rank/score/weight. Full graph fixture gives a1↔b1 (1), a2↔b2 (.968), a3↔b3 review (.7333), b4 unmatched. Inspected protected graph output retains a4↔b1 with reason crossmap and null score/rank.

Serial batch-command wall times: memory 48 runs total 504.10 s (8.54–12.89 s each), SQLite 48 runs total .887 s (.0109–.0326 s each). These are tiny-fixture startup-inclusive observations, **not throughput claims or final speedups**. Build and export timings are separate in commands.json. The first capture hit its tool timeout and was resumed; an interrupted in-progress case was rebuilt from fresh case paths. Completed cases were not rerun.

## Final snapshot capture

`evidence/final/REPORT.md` records the completed 96-case serial candidate matrix: **72 successful batch runs, 24 failures**, versus baseline 96 successes. All failures involve evidence-enabled SQLite outputs (standalone or combined). Exact baseline deltas and diagnosed expected/actual rows/schemas are in `evidence/final/{differences,diagnosis}.json`. Acceptance is **not passed**. Production files continued changing after the private start snapshot; this capture does not certify those later edits. `capture_final.py` documents source archival and execution; use a fresh label before any new independent capture.

## Verified snapshot rerun

`evidence/verified/REPORT.md`: fresh private fixed-source capture, including untracked sources; **96/96 runs and 29/29 CLI tests passed**. All 48 original baseline-history segments were replayed with the candidate in addition to 48 current and 48 copied-candidate-history exports. Prior `final` evidence is preserved. Exact equivalence is **not declared**: CSV numeric spelling, protected-pair reason/zero-evidence representation, unordered greedy limit selection and empty-evidence metadata differences are isolated with exact examples. See `verified/{exact-diagnosis,baseline-replay,verified-summary,source-snapshot}.json` and the report for hashes and limitations.

## Limitations / outstanding final acceptance

- Candidate changed concurrently with the final snapshot capture. A new stable-source build/run remains required after fixes; inspect `differences.json`, `analysis.json` and the final report.
- “Historical” here means a copied completed segment plus adjacent scoring sidecars replayed from a different directory with its original basename. It does not test older-format migrations, a second intervening job run, poisoned current datasets, or candidate replay of baseline-generated history. No SQLite historical export coverage is claimed.
- No new adversarial graph fixture, embeddings, external connectors, network/authentication, large-input throughput, crash injection, or full Rust test suite. Model cache remains an environmental dependency for memory startup.
- Limit and protected cases are captured/compared; the harness does not impose a universal chosen-ID oracle for unordered greedy limit selection. Baseline differences must be classified, not silently accepted.
- Private raw configs/logs/output remain in the recorded `/tmp` workspace; durable snapshots cover the four public relationship/evidence tables plus all SQLite tables, not byte-level Parquet metadata or SQLite indexes/triggers. Hash manifest covers capture files at capture completion; analyzer writes analysis.json afterward.
- No production changes, commits or review were performed by this task.

# Phase 2 focused regression evidence (private)

## Reproduction / provenance

Run from repository root, with cached MiniLM model, Python 3/PyYAML and Rust:

```sh
python3 benchmarks/batch/io_connectors/phase2/regression/run.py
python3 benchmarks/batch/io_connectors/phase2/regression/followup.py
python3 benchmarks/batch/io_connectors/phase2/regression/scored.py
python3 benchmarks/batch/io_connectors/phase2/regression/scored.py --csv-parquet
python3 benchmarks/batch/io_connectors/phase2/regression/slow.py
python3 benchmarks/batch/io_connectors/phase2/regression/summarize.py
python3 benchmarks/batch/io_connectors/phase2/regression/pack.py
```

`run.py --help` exposes source/binary overrides. Defaults reuse the acceptance builds (no build races); candidate is its frozen working-tree archive `/tmp/melder-io-final-7qe988on`, baseline `/tmp/melder-io-baseline.r3Ce1t`, **not a claim about subsequent working-tree edits**. `slow.py` currently also hardcodes that candidate archive. Existing binaries and frozen sources must remain available to reproduce; build with acceptance.py if absent. Binary and Cargo.lock hashes: provenance.json; source/fixture/script/oracle hashes: input-source-hashes.json. Original fixture scripts/config/data/expected are copied from this checkout, unchanged, to private roots. No expected files were newly recorded.

The runner waited until both acceptance.py and capture_final.py exited before starting measurements. All subsequent commands were serial. No concurrent acceptance timing was taken. Private runtime workspace: `/tmp/melder-phase2-regression-ynz8imzu`; all datasets, caches, WAL, output, scratch DBs and the slow probe build stayed in `/tmp`. Only this regression directory was written in the repository. No source changes, reviews or commits.

Commands, return codes, wall time, stdout/stderr and macOS `/usr/bin/time -l` RSS are retained. RSS is bytes on this platform, not KiB; fixture-script RSS includes child-process accounting and is not a clean server-only measurement. Sorted CSV row snapshots are losslessly gzip compressed. No general speedup claim: one sample per case, fixed ordering, shared machine/model/OS caches, and failures/semantic differences retained.

## Real live/enroll fixtures: PASS on baseline and candidate

- Live 10k A + 10k B, 3k sequential B injections: initial 5,712 pairs and final 6,423 pairs exactly match the existing expected files in both builds. Review queue is nonempty in both (baseline 5,049 vs candidate 5,048); exact review equality is **not** asserted by the fixture.
- Enroll 5k pool + 1k enrollments: 2,019 expected directed edge pairs match in both builds. All 50 removals verified; post-removal 112 expected pairs match; no edges to removed records.
- Script wall seconds baseline/candidate: live 87.33/116.91; enroll 27.45/29.67. These are correctness fixtures, not a controlled live-performance comparison. Fixture oracle compares pairs, not complete score equality or WAL replay.

## File embedding/cache coverage and blocker

1,000 real records per side, original two embedding fields plus fuzzy/exact, scoring evidence enabled, all three output sinks:

| memory | cold wall s / RSS bytes | warm wall s / RSS bytes |
|---|---:|---:|
| baseline | 17.22 / 776912896 | 0.42 / 541425664 |
| candidate | **fails**, 14.33 / 762232832 | **fails**, 0.32 / 532545536 |

Cold means empty vector cache (model already globally cached); warm reuses vectors only, deleting CrossMap and scratch state. Candidate cold builds both embedding indexes, warm loads their caches, but both exit 1 at output with `foreign key mismatch - "field_scores" referencing "candidate_edges"`. Baseline exits 0. CSV+Parquet-only follow-up succeeds on both (baseline .697 s, candidate .441 s), each producing 362 relationships, 638 unmatched, 5,000 candidate edges and 25,000 field scores. Exact aggregate row equality is false: baseline additionally emits legacy candidates.csv; other differences have not been adjudicated as numeric vs semantic.

SQLite scratch/store-backed embedding configuration is rejected by **both** binaries, as required by current batch contract. No working SQLite-embedding cold/warm support is claimed. Memory is the supported embedding batch path; SQLite nonembedding file runs below cover store-backed operation.

## Nontrivial file job: 10k × 10k real records, BM25 retrieval + fuzzy/exact

`scored.py` explicitly enables BM25 retrieval (zero scoring weight), graph assignment, scoring evidence, CSV+Parquet and optionally SQLite output. Each successful job returns 42,858 candidate edges and 128,574 field-score rows.

With all three sinks, baseline succeeds on both backends; candidate fails on both with the same SQLite output foreign-key error above. Candidate partial output is **not** acceptance evidence. SQLite scratch and SQLite output are distinct concepts here.

CSV+Parquet-only follow-up, successful end-to-end wall/RSS observations:

| command | baseline wall s / RSS bytes | candidate wall s / RSS bytes |
|---|---:|---:|
| memory run | 1.595 / 620625920 | .870 / 587595776 |
| memory separate historical export | .372 / 105742336 | .296 / 100450304 |
| SQLite scratch run | .744 / 104693760 | 3.025 / 87326720 |

CLI-reported scoring time: memory .4/.2 s baseline/candidate; SQLite .3/.3 s. Reported total matching time .6/.3 s and .4/.4 s respectively. These exclude portions of startup/output and must not be substituted for process wall time. Input timings are only exposed at rounded 0.0-second resolution for 10k loads; a precise isolated input-stage measurement is unavailable. Export was a separate command consuming each run's own segment; no candidate export of baseline history is claimed.

SQLite scratch common CSV tables are **exactly equal** baseline/candidate: 8,660 relationships, 1,340 unmatched, all candidate and field scores. Memory CSV tables differ: baseline 8,656 relationships vs candidate 8,659, and evidence differs despite equal counts. Baseline also emits candidates.csv, candidate does not. Memory fixture uses usearch retrieval: differing retained graph edges mean this is not a fixed-graph determinism test; nondeterministic retrieval/order remains a possible confounder, **not a demonstrated explanation**. This delta remains unresolved, not marked PASS. Full comparison summaries and sorted row snapshots are retained.

The initial `file-False` runs omitted a retrieval method and yielded only 10k unmatched rows. They are retained as IO-only observations, not scored-job throughput evidence. The `scored` follow-ups correct that coverage gap.

## Slow sink / bounded delivery

`slow.py` copies exact candidate `src/batch/io.rs` unchanged to a tiny private Rust crate with minimal Record/Side definitions, then exercises its real Dispatcher. 131,072 rows, 256 batches, at most 512 rows in flight; sink sleeps 2 ms per write and verifies producer count does not advance while blocked. PASS: .775 s inside probe, 1.03 s process wall, 1,753,088 bytes peak RSS. No unbounded queue/read-ahead was observed.

This validates the synchronous dispatcher boundary, **not** whole-engine bounded memory, native file-sink internal buffering, SQLite auxiliary lookup, or production producer batch sizing. The harness chooses 512; it does not prove all callers do. Sink failures/crash injection and whole-process slow-disk backpressure remain uncovered. The probe is candidate-only because baseline has no equivalent connector contract.

## Acceptance disposition

Live/enroll existing pair oracles pass. SQLite scratch scored CSV semantics pass. Memory scored equality remains unresolved. SQLite output with nonempty scoring evidence is a reproducible candidate blocker on both memory and SQLite scratch, including embedding cold/warm. These results do not establish overall Phase 2 acceptance.

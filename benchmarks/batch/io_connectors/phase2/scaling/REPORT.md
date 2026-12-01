# Serial SQLite scratch scaling experiment

## Result

Current working-tree snapshot is slower but uses less peak resident memory on this recipe. This is not exact output equivalence: accepted/review pairs and all dedicated evidence tables agree exactly, but candidate SQLite additionally publishes losing shortlist rows as `relationship_type=candidate`.

Main measurements: three alternating paired warm runs per size, all three sinks and scoring evidence enabled; medians (seconds unless specified):

| A × B | Baseline wall | Candidate wall | Ratio | Excess | Excess/query | Excess/input row | Baseline/candidate RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10k × 10k | .9489 | 1.1417 | 1.2032 | .1928 | 19.28 µs | 9.64 µs | 90.98 / 80.67 |
| 100k × 100k | 18.1100 | 20.6080 | 1.1379 | 2.4980 | 24.98 µs | 12.49 µs | 643.97 / 497.00 |

Paired wall ratios: 10k **1.203, 1.245, 1.174**; 100k **.976, 1.154, 1.262**. Large-size variability is substantial; no significance or stable scaling law is claimed.

| Size | Input baseline/candidate | Matching baseline/candidate | Output baseline/candidate |
|---|---:|---:|---:|
| 10k | .1139 / .1446 | .3067 / .3351 | .5052 / .6308 |
| 100k | 1.1710 / 1.3333 | 11.4351 / 12.5088 | 5.6691 / 6.7206 |

CSV-only isolation, one pair each, evidence still on: 10k **.621 / .736 s** (1.186×); 100k **14.036 / 15.930 s** (1.135×). Output stage: .151/.238 and 1.390/2.164 s respectively. Not replicated enough for an independent performance conclusion. Isolation does not remove evidence creation, scratch writes, or crossmap saving.

## Exact parity and I/O rows

Inputs: first 10,000 and first 100,000 records of repository `benchmarks/data/dataset_{a,b}_100k.csv`, preserving source order and all columns. Therefore genuinely nested, deterministic inputs, not repetition of synthetic IDs. Input rows total 20,000 and 200,000. Files' SHA-256 hashes are in `provenance.json`.

| Size | Accepted match | Review | Unmatched B | Candidate evidence | Field evidence |
|---|---:|---:|---:|---:|---:|
| 10k | 1,020 | 6,817 | 2,163 | 41,279 | 123,837 |
| 100k | 56,512 | 28,975 | 14,513 | 428,561 | 1,285,683 |

For every run at each size, all four CSV schemas and complete row multisets match baseline exactly (including score spellings). All four Parquet schemas and typed row multisets agree exactly across baseline/candidate repetitions. SQLite record tables, metadata and dedicated candidate/field evidence tables also agree exactly. Hashes and per-table row counts are retained in `results.json`; these are canonical sorted-row SHA-256 hashes, not physical file-byte hashes.

**SQLite relationships table differs:** baseline has 7,837 / 85,487 rows; candidate has 41,279 / 428,561. A separate serial verification pair per size established the complete baseline row set is an exact subset of candidate, with zero missing/changed rows. Extra 33,442 / 343,074 rows are exclusively type `candidate`. See `sqlite-parity.json`. Thus accepted pairs/evidence parity passes, but whole SQLite output parity fails. This extra publication work is included in candidate timings; do not attribute all slowdown to connector overhead. CSV/Parquet relationships do not have this expansion.

## Method and stage definitions

- Baseline archive: `412808363a84a6d2d9d7a94050fa5e1f65c7f76f`. Candidate: complete current Rust working-tree sources, including untracked modules, copied privately before any runs. Source file manifests and binary SHA-256 hashes are in `provenance.json`.
- Private release builds: `cargo build --locked --release --features parquet-format`, sequential, from frozen private source copies. Both received **timing-only** patches (`baseline-timing.patch`, `candidate-timing.patch`). No production files edited; no commit.
- Same settled recipe from prior scratch follow-up: country blocking, BM25 retrieval (BM25 score weight zero), fuzzy ratio name weight .8, exact country weight .2; graph assignment, top_n 5, thresholds .85/.6; no embedding match fields. `logs/*/config.yaml` preserves exact recipes.
- Timers are real `Instant` boundaries inside each private SQLite runner: input begins at SQLite runner entry and ends immediately before `run_batch`; matching wraps the full `run_batch` call, including indexing, graph optimization/publication and evidence enqueue; output begins after that call and uses a drop guard to cover the rest of the runner. Candidate output includes evidence writer shutdown. These are operational boundaries, **not pure scorer-only measurements**. Output includes crossmap saving, summary printing, and locals destroyed after the timer was created; SQLite connections created before it close afterward. CLI startup/validation and remaining teardown are included only in external wall time.
- `/usr/bin/time -l` around each binary provides max RSS and OS resource counters; raw files in `logs/`, also embedded in `results.json`. Physical bytes read/written are not inferred from macOS filesystem-operation counters. Logical I/O row counts above are explicit; no claim of device-level I/O measurement.
- Fresh unique config/output/crossmap/scratch paths for every run. One warmup pair per size excluded, then B/C, C/B, B/C. Warm refers to warmed OS/code/data caches, not reuse of scratch or outputs. No explicit cache eviction. CSV-only pair follows main pairs.
- Source compilation finished before timing. No other benchmark/build process was observed at initial process inspection; this worker launched no concurrent timed work. Canonical output inspection/hashing is outside measured command intervals, serial between runs. Other host/Dropbox activity is uncontrolled.
- Preflight free space **82.29 GiB**; required at least 25 GiB. Large payloads, binaries, scratch databases and private source snapshots are under `/private/tmp/melder-scaling-yd95s_0n`, outside Dropbox. Main output payloads removed only after recording typed semantic hashes; verification SQLite databases retained privately. Only small evidence/logs/scripts in this directory.

## Evidence and reproduction

`prepare.py` archives/copies and builds private timing-instrumented binaries; `run.py` performs the serial matrix; `verify.py` adds the explicit SQLite subset check; `summarize.py` writes medians and durable logs. Python dependencies: PyYAML and pyarrow. Prepare uses cached target directories for build artifacts only, then copies binaries privately. Scripts target this macOS environment and an existing settled config path; rerunning `run.py` requires a new private root or fresh case names.

`pilot-results.json` is a separate earlier complete serial matrix, before extending capture to typed Parquet/SQLite hashes. It corroborated slower wall medians (10k .936→1.089 s; 100k 17.506→18.816 s), but is **not pooled** into the main three-pair summary. The main rerun had an anomalous 10k candidate warmup (2.875 s); excluded by design, not selectively trimmed. Verification runs likewise excluded from warm-run medians.

Limitations: one machine, small sample, no randomization beyond alternating order, no cold-cache study, no CPU pinning, no scorer microbenchmark, no no-output run, no production test suite (production unchanged), no physical-file byte equivalence, no full SQLite DDL/index equivalence, and no assertion that the snapshot covers subsequent working-tree edits. This report measures the frozen snapshot, not an indefinitely moving worktree.

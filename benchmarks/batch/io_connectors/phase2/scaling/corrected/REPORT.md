# Corrected current-source serial scaling

The SQLite relationship expansion is fixed: **exact all-table parity passes**, including relationships and both evidence tables, across every measured/warmup baseline/candidate run. CSV schemas/row multisets, typed Parquet schemas/row multisets and SQLite column names/row multisets match exactly. Every output SQLite `PRAGMA foreign_key_check` returned no rows. This does not assert physical bytes or full DDL/index equivalence.

Three alternating paired warm runs per size, all three sinks, evidence enabled (warmup excluded):

| A × B | Wall baseline/current s | Ratio | RSS baseline/current MiB | Wall ranges baseline/current s |
|---|---:|---:|---:|---|
| 10k × 10k | .9158 / .9976 | 1.0894 | 91.34 / 80.16 | .894–.924 / .989–1.003 |
| 100k × 100k | 19.2089 / 20.1469 | 1.0488 | 645.94 / 498.06 | 18.846–19.217 / 19.455–20.484 |

Medians, not paired-ratio medians. Paired wall ratios: 10k 1.122/1.071/1.089; 100k 1.087/1.048/1.013. Wall sample SD: .0156/.0069 s and .2120/.5244 s respectively. RSS ranges (bytes) and sample SD are in `checks.json`; 100k RSS SD baseline/current 4.51/6.06 MiB. No significance or scaling-law claim.

| Size | Input baseline/current s | Matching baseline/current s | Output baseline/current s |
|---|---:|---:|---:|
| 10k | .1137 / .1395 | .3064 / .3298 | .4761 / .5042 |
| 100k | 1.1853 / 1.3789 | 12.4427 / 12.8579 | 5.4928 / 5.6931 |

Excess wall/query: 8.19 µs at 10k, 9.38 µs at 100k (half these per input row). One unreplicated CSV-only evidence-on pair: .594/.725 s and 15.403/16.812 s; not an independent performance conclusion.

## Additional correctness checks

- Fresh 10k current-source evidence-OFF run: sampled live scratch schema 81 times before automatic cleanup; no `candidate_edges`, candidate tables or field-score tables. Only record/index/common-ID/unmatched/crossmap/review tables existed. No losing field evidence persisted. Detailed DDL/counts in `checks.json`; scratch automatically removed at exit. Sampling is not a proof about every instant.
- Replayed all **48 original baseline histories** using the newly built current binary, private copied history and fresh private destinations: **0 failures, 0 exact table differences** against original historical snapshots. Original history hashes and detailed results in `original-replay.json`.

## Provenance and method

`provenance.json` identifies baseline 4128083 and frozen current working-tree source manifests, release binary hashes, compiler/platform and nested input hashes. Private release builds used `--locked --release --features parquet-format`; only timing instrumentation was added in private copies. `*-timing.patch` records instrumentation. Same prior recipe and input prefixes, stage boundaries, `/usr/bin/time -l` RSS measurement, serial B/C, C/B, B/C ordering, fresh per-run paths and semantic hashing outside timers as the parent report. Stage boundaries are operational, not pure scoring; output includes cleanup/evidence shutdown. No cache eviction, CPU pinning, concurrent timed work, production edits, commits or review. Host/Dropbox activity uncontrolled. Release compilation completed before measurements.

Private scratch/source/binaries/data: `/private/tmp/melder-scaling-j1h3hqcu`; preflight free 81.20 GiB. Large payloads remain outside repository. `results.json`, `summary.json`, `checks.json`, raw logs/configs and build logs retain evidence; scripts reproduce the run. Prior scaling report and its measurements are unchanged.

Operational caveat: before the isolated replay script, the older `phase2/replay_original.py final` was inadvertently invoked. It rewrote `phase2/evidence/final/baseline-replay.json` and private final replay destinations using that label's older binary (48 runs, 12 failures, 24 differences). Those are **not** results for the corrected binary and were not used here; this report's isolated replay replaces neither that earlier report nor its conclusions. No production source was touched.

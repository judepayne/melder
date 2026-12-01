# Settled nontrivial validation

Verified candidate SHA256: `0ddc1d376eea10da9bebe71648d2117ce066723449a54bbf55e7d463c8dde53f` (`/tmp/melder-phase2-target-verified/release/meld`). Serial workloads started only after the 96-case verified matrix (192 current/historical commands) finished and no builds/tests/matrix remained active. Binary hash was checked against its matrix environment. No production edits, review or commit.

Reproduce from repository root:

```
python3 benchmarks/batch/io_connectors/phase2/regression/settled/validate.py --binary /tmp/melder-phase2-target-verified/release/meld
python3 benchmarks/batch/io_connectors/phase2/regression/settled/adjudicate.py
```

Compact results: `results.json`, `adjudication.json`, `prior-delta-analysis.json`. Raw rows, stdout/stderr, configs, scratch/output databases and captured history are private in `/tmp/melder-settled-7n5h39ux`. Original fixture/oracle files were not updated.

## Earlier 10k memory delta: preexisting process drift demonstrated

Prior baseline/candidate endpoint inspection: 9,375 endpoint pairs unique to each run; all shared aggregate and field scores identical; 4,423 shared ranks differed. These were shortlist differences, not changed scores on shared pairs.

New runs explicitly set `vector_backend: flat`. Independent **baseline vs baseline** still differs: 9,370 endpoint pairs change, 4,273 shared ranks change, and accepted/review relationship counts change from 8,655 to 8,649. Baseline vs candidate changes 9,472 endpoints and 4,236 shared ranks (8,658 relationships). **Zero shared aggregate or field scores change numerically in either comparison.** Thus replacing ANN retrieval does not eliminate the drift; the prior explanation attributing it specifically to usearch is not established. Likely shortlist ordering/tie selection remains a confounder. This is evidence of preexisting independent-process drift, not proof of equal behavior for every unseen endpoint or deterministic matching.

The decisive fixed-history test exports the **same captured baseline history** with both binaries: all five CSV tables, including legacy candidates, are equal after numeric text normalization. Candidate edges, relationships, unmatched and legacy candidates are also byte-value equal as parsed CSV; field scores differ only in numeric spelling (`0` vs `0.0`, etc.). SQLite shared relationship rows and accepted/review rows are exactly equal. Candidate adds 134 rank-one `candidate` rows absent from baseline (no baseline-only rows or changed shared rows), consistent with preserving losing-rank-one evidence; accepted links do not change. This is an observable evidence-output change, not complete SQLite byte/schema equivalence.

## 1k embedding cold/warm, all three sinks

Both binaries now succeed with SQLite output and nonempty field evidence; previous FK blocker is fixed. Empty vector cache for cold; globally cached model. Warm deletes CrossMap and reuses vectors. Both produce 362 relationships, 638 unmatched, 5,000 candidate edges, 25,000 field scores and 4,000 legacy CSV candidates. Candidate cold/warm CSV rows are exactly identical. Baseline/candidate rows match after numeric normalization except **one embedding field score differs by 1e-16** (`0.5241775512695312` / `0.5241775512695313`); no aggregate, candidate ranking or relationship difference.

| embedding | cold seconds / RSS bytes | warm seconds / RSS bytes |
|---|---:|---:|
| baseline | 3.932 / 759840768 | .404 / 541392896 |
| candidate | 3.936 / 754237440 | .387 / 535183360 |

SQLite integrity is `ok` and FK checks empty for all inspected output DBs. CSV/Parquet table counts and endpoint checks pass for emitted tables, but see legacy gap below. SQLite scratch embedding remains unsupported; no claim otherwise.

## 10k scratch performance: material regression remains

Same 42,858 candidates and 128,574 field rows. Common SQLite-scratch CSV tables are numerically equal; 8,660 relationships / 1,340 unmatched. Candidate additionally emits legacy CSV candidates where baseline scratch did not.

| scratch sinks | baseline seconds / RSS bytes | candidate seconds / RSS bytes |
|---|---:|---:|
| CSV + Parquet + SQLite | .999 / 106414080 | 3.113 / 91439104 |
| CSV + Parquet | .677 / 105136128 | 2.829 / 88981504 |

The ~3.1x/~4.2x wall slowdown remains despite lower RSS. It is not resolved by the SQLite output fix. Memory all-sink candidate takes 1.318s / 586432512 bytes vs warmed baseline repeat 1.372s / 617332736; initial baseline 12.107s is startup-contaminated and must not be used as a speedup claim. Single fixed-order samples, not robust throughput estimates.

Concrete N+1 risk: `src/output/producer.rs` calls `crossmap.get_a` once per B ID. CSV/Parquet legacy projections call `StoreProjection::record` -> `RecordStore::get` for individual records; SQLite `get` (`src/store/sqlite.rs:320`) acquires a reader and executes a per-ID `query_row` without explicit statement caching. Multiple sinks repeat projection lookups. Bounded delivery does not bound total auxiliary SQL query/preparation cost. This inspection is a plausible cost center, **not a measured causal profile** of the slowdown.

## Remaining correctness/compatibility risks

- **Legacy Parquet candidates missing:** baseline memory and same-history export emit `candidates.parquet`; candidate emits `candidates.csv` but no `candidates.parquet`. Combined-sink success does not imply legacy Parquet compatibility. This remains a concrete output regression/gap to adjudicate.
- New SQLite output retains extra losing rank-one candidates; accepted rows unchanged on same history. Consumers expecting old evidence row counts may observe changes.
- Field CSV numeric spelling changes, plus one 1e-16 embedding difference. No observed threshold crossing, but exact byte equality is not a valid claim.
- Memory shortlist membership still varies between independent baseline processes even with flat backend. Fixed-history output equality isolates this from projection, but does not prove retrieval determinism or global scoring equivalence.
- Cross-format runner checks are count/endpoint checks, not exhaustive typed schema/value comparison; for legacy columns without `a_id`/`b_id`, endpoint checks are weak. SQLite integrity alone is not semantic validation.
- Live/enroll are unchanged-scope: prior real pair-oracle fixtures passed; not rerun on this binary and not new evidence for review/score equality, restart or performance.

Disposition: previous FK correctness blocker resolved; fixed-history CSV semantics and accepted SQLite relationships validated. **Not unconditional acceptance:** legacy Parquet candidates gap and material scratch slowdown remain, alongside documented retrieval drift and compatibility risks.

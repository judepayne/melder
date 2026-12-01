# SQLite scratch remediation

Final check on the same 10k all-three-sink fixture: baseline warm repeats .937/.922/.943 s, corrected candidate 1.125/1.130/1.111 s (about 20% slower by median). Separate fresh scratch, outputs and CrossMap per run; release `--locked --features parquet-format`, no other project workloads launched during timing. Baseline and candidate CSV row multisets and CSV/Parquet file inventories matched exactly. The first candidate timing after rebuild was 2.119 s, excluded from the warm median. Do not generalize this small-job cost to matching throughput. The earlier extra rank-2+ files in scratch output noted below were removed; WAL-derived file bundles keep their legacy candidates files.

Profiled the verified pre-remediation candidate with macOS `sample` before editing. Private raw profile, workload configs, logs and timing driver: `/tmp/melder-scratch-profile`, `/tmp/profile_scratch.py`, `/tmp/time_scratch{,_all}.py`.

Of 1,548 main-thread samples, 802 were in `try_bulk_load`; 756 were SQLite execution under its insertion callback. The hot VM stack traversed/comparisons of blocking rows, not record projection lookup. Inspection found `DELETE ..._blocking_keys WHERE record_id=?` per input record, with only a `(field_index,value)` index. This scans a growing table, including for entirely new IDs. Added nonunique `record_id` indexes on both sides, preserving replacement/duplicate semantics and transactional rollback. No writer/data/schema-output changes; no speculative bulk lookup/cache introduced.

Paired serial historical baseline/current candidate runs (10k scratch, same settled fixtures, fresh scratch/CrossMap per invocation), seconds:

| sinks | baseline | candidate |
|---|---|---|
| CSV+Parquet, first | .718 | 1.761 |
| CSV+Parquet, repeats | .691 / .747 | .883 / .897 |
| all three, first | 1.933 | 2.633 |
| all three, repeats | 1.889 / 1.962 | 2.445 / 2.462 |

Warm CSV+Parquet ratios ~1.28x / 1.20x, substantially below settled 4.2x; all-sink ratios ~1.29x / 1.26x, below settled 3.1x. These are staged results, not final acceptance: concurrent-worker activity was not excluded globally (test build encountered artifact lock); all-sink absolute baseline itself drifted from settled .999s. Candidate build also includes concurrent writer work. Do not attribute all timing differences solely to these indexes. Residual ~20–30% requires isolated final-binary confirmation/profile rather than further speculative optimization.

All three all-sink pairs have exact common CSV row parity after numeric score/weight text normalization: 42,858 edges, 128,574 field scores, 8,660 relationships, 1,340 unmatched. Candidate retains its preexisting additional 34,124 legacy CSV candidates; baseline scratch has no such table. This is not complete baseline output equivalence. CSV+Parquet common edge/relationship/unmatched rows also equal; initial field comparison omitted weight normalization (the all-sink comparison corrects this).

Validation: release parquet-format build succeeds; all 19 SQLite store unit tests pass, including new EXPLAIN-plan regression test requiring indexed record deletion on both sides. Existing blocking lifecycle/replacement/rollback tests pass. Full all-features suite not run by this worker; no commit/review performed. The verified binary path was rebuilt for this staged experiment and must no longer be treated as the original settled hash.

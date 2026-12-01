# Verified fixed-source capture

## Result

96/96 batch commands succeeded. 48 current exports, 48 copied-candidate-history exports, and **48 original archived baseline-history replays with the candidate** succeeded. The private snapshot's 29 CLI tests passed (release + parquet-format). Prior `evidence/final` failed capture is untouched.

**Not an exact-equivalence acceptance pass.** All exact deltas remain in `differences.json`, `exact-diagnosis.json`, and `baseline-replay.json`; no numeric/metadata/rank suppression was applied to those comparisons.

## Identity / provenance

Private source: `/tmp/melder-io-verified-ixgcd3o9`; per-file SHA256 including untracked `src/` and tests in `source-snapshot.json`. Rehash after capture found zero private source mismatches. Initial broad copy timed out on unrelated untracked `target 2`/`target 3` directories; copied source files were preserved, missing tracked files completed before building. This is a fixed private build snapshot, not an atomic filesystem snapshot of a concurrently changing worktree.

Candidate binary SHA256, reconfirmed after matrix/history:
`0ddc1d376eea10da9bebe71648d2117ce066723449a54bbf55e7d463c8dde53f`

Baseline binary SHA256: `4e9412fb6606a23c42f12355876c21ab493c7c520a12cd1e63eda5f9ec93fea7`.
Source/lock/platform/build commands recorded separately. Baseline history inputs and scoring companions copied from `/tmp/melder-phase2-ykrt4f3z`, original basenames preserved, per-file hashes recorded in replay evidence. Runtime files and target directories are private `/tmp` paths.

## Exact discrepancies (isolated, not waived)

91 case-phases / 179 table deltas versus baseline:

- **62 table deltas are CSV numeric spelling only**, e.g. graph-memory-evidence-combined-full field_scores `(a1,b1,bm25)` score `1.0` → `1`, weight `0.0` → `0`. Exact row schema is unchanged. Additional field-score deltas overlap changed limited-query selection.
- **101 table deltas occur in independent greedy-memory limit runs.** Example evidence-combined-limit baseline selects a2/b2 score .968, rank 1; candidate selects a1/b1 score 1, rank 1. Record tables, evidence, relationships and unmatched rows follow that changed query. Baseline already demonstrated unordered selection; this does NOT establish equivalence for those independent executions. Original-history replay removes this confound: ranks/fields/metadata match baseline exactly except CSV numeric spelling.
- **12 graph SQLite protected relationship deltas** fill absent reason with `crossmap` for a4/b1. Rank and score remain null. This is visible metadata change, not hidden by normalization.
- **4 greedy SQLite protected CSV deltas** add previously omitted a4/b1 with classification `auto`, score `0.0000`, and all per-field score columns `0.0000`. Pair preservation improves, but fabricated-looking zero evidence is NOT accepted as an equivalent representation of a protected pair with unknown score. The cross-sink legacy projection disagreement remains.

**Metadata requiring explicit resolution:** greedy-memory-evidence-sqlite-limit reports SQLite `scoring_log_enabled=false` versus baseline `true` in run/current/history. Candidate's selected record is b4 (no candidates), baseline selected b1. This is correlated with empty evidence but not silently explained away as harmless: configured evidence is enabled. Original baseline-history replay preserves `true`; issue is isolated to new-run empty evidence/metadata semantics, not old-log migration. No source review/fix was performed.

## Same-input historical replay

After canonicalizing Python SQLite PRAGMA tuples to JSON arrays (a harness representation fix, not schema normalization), **22/48 original baseline replays differ, exclusively `csv/field_scores` numeric spelling**. Every other table, including SQLite metadata, record tables, fields and candidate ranks, exactly matches original baseline historical outputs. `baseline-replay.json` retains full expected/actual values and commands; schema array representation alone is not reported as a product difference.

## Internal consistency / limitations

Analyzer: 552 exact run/export comparisons pass; 96 cross-sink and 276 standalone/combined comparisons performed. 21 differences retained: 9 unordered greedy-memory limited-run standalone/combined deltas and 12 existing greedy-SQLite cross-sink relationship projection differences. All 96 runs succeeded, resolving prior capture's 24 command failures, but this does not waive the discrepancies above.

SQLite scratch cases still produce no native segment: no historical replay coverage claimed for those 48 cases. No full Rust suite, throughput claim, production edits, review, or commit. Only Phase 2 evidence/harness/report files outside regression/ were changed.

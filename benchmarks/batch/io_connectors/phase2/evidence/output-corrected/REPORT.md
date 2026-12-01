# Output compatibility correction

Corrected binary: `/tmp/melder-phase2-target-output-corrected/release/meld`; SHA256 in `environment.json`. Built release + parquet-format from the working tree. This is not a frozen-source performance capture; concurrent unrelated work was not reverted. Prior baseline and verified evidence/binaries remain untouched.

Changes grounded in frozen `/private/tmp/melder-io-baseline.r3Ce1t` and verified/settled evidence:

- Persisted field-evidence CSV uses CSV's f64 serializer, preserving `1.0` / `0.0` and scientific spelling rather than Display's integer spelling.
- Legacy Parquet now subscribes to candidate evidence and emits rank > 1 `candidates.parquet`; full field evidence remains exclusively owned by the evidence sink (no conflicting staging writers).
- Scratch protected pairs retain null reason (graph included). SQLite-greedy CSV omits unknown-score protected pairs instead of fabricating zeros, retaining the legacy format-specific disagreement. Other sinks retain those pairs with unknown scores.
- SQLite scoring metadata records enabled evidence even when no field rows are returned.
- Store and projection lookup interfaces unchanged.

Validation:

- 41 output unit tests pass with parquet-format, including exact numeric spelling, protected unknown-score CSV exclusion, empty-evidence metadata, legacy CSV bytes and typed rank > 1 Parquet parity.
- Release parquet-format build passes. Default Dropbox target failed with filesystem `Operation not permitted`; validation used private `/tmp` targets. Full all-features suite not run in this bounded task.
- 96/96 matrix runs succeed; 48 current and 48 copied-history exports succeed. Against frozen baseline run tables, only seven independently unordered greedy-memory **limit** cases differ. No other run table differs, including protected scratch cases. No numeric normalization or ignored tables.
- 48/48 original frozen-history replays succeed with **zero exact table differences**, including SQLite schema/metadata. `baseline-replay.json` records original input hashes, commands and exact differences. Reproduce: `python3 benchmarks/batch/io_connectors/phase2/replay_original.py output-corrected`.
- Settled 10k original baseline history exported with corrected binary: all five parsed CSV tables exactly equal, including field numeric text and 34,124 legacy candidate rows. Legacy `candidates.parquet` Arrow table exactly equals frozen baseline. Results: `settled-history.json`; runtime output `/tmp/melder-output-corrected-settled`.
- Analyzer retains preexisting format-specific SQLite-greedy cross-sink discrepancies and unordered standalone/combined limited-query differences; these are not waived into a global equivalence claim. No performance claim, review or commit.

Matrix reproduction:

```
python3 benchmarks/batch/io_connectors/phase2/acceptance.py --source . --label output-corrected --compare benchmarks/batch/io_connectors/phase2/evidence/baseline --skip-build --target /tmp/melder-phase2-target-output-corrected --resume
python3 benchmarks/batch/io_connectors/phase2/analyze.py benchmarks/batch/io_connectors/phase2/evidence/output-corrected
```

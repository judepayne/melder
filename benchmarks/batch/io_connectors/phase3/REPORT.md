# Phase 3: connector acceptance evidence

## Verdict and scope

**Observed snapshot passes identity and same-run delivery parity; boundedness and final-source acceptance remain qualified.** No builds, source edits, review, or commits were performed for this analysis. Existing private release executables were reused for three tiny deterministic controls. Raw artifacts remain at `/private/tmp/melder-phase3-ih42nn5g`; do not treat them as durable repository fixtures.

The original 144 successful release runs cover 2 sizes (256/2048 records per side) × memory/SQLite scratch × evidence off/on × relationships-only/multiple datasets × 3 trials × 3 input paths (CSV file, Python SQLite command, compiled Arrow command). All **144/144** delivered exactly the expected identity relationships, with no unmatched records. This is synthetic exact-name matching with weight-zero BM25 retrieval, not an accuracy or embedding benchmark. The compiled example is a **source**, not a compiled sink. Every path uses Python SQLite delivery plus the delayed relationship consumer.

## Resolving the 32 digest deltas

`summary.json` compared independent processes against the first run in each cell. Its 32 differences are real *independent shortlist differences*, not demonstrated transport loss.

- Audited **all 36** runs that delivered candidate/field datasets, including all 32 flagged cases and their four reference runs. Decompressed each run's own authoritative graph scoring log and reconstructed `(a_id,b_id,rank,score)` and per-field rows. After sorting and removing sink-generated `run_id`, **36/36 candidate tables and 36/36 field tables match exactly**: 207,360 candidate rows and 414,720 field rows in total. No rounding/tolerance was used.
- Every nonwinner has total score **0.0**, versus the identity winner's **1.0**. BM25 has weight zero; top_n is five. The tied zero-score tail can change membership/rank across independent retrieval processes. That change propagates correctly to candidate and field delivery.
- Repeated **file-only controls also differ**: each of four size/backend cells has three different full-evidence digests across three file trials, while each has one invariant rank-one digest. This rules out attributing the differences specifically to command transport. The evidence establishes upstream shortlist variability; it does not establish a specific RNG/hash implementation cause.
- A no-cutoff-tie **singleton deterministic subset** was run through all three actual input paths with the existing release binary. All three authoritative candidate/field digests and all four normalized delivered datasets are identical, and candidate/field delivery equals authoritative evidence. Thus three-path parity is demonstrated on identical fixed evidence. This is a deliberately small stable subset, not a large fixed-log replay or a claim that full independent tied shortlists are deterministic.

`acceptance.json` records per-run checks, repeated controls, fixed-evidence digests and timing aggregates; `acceptance.py` documents the audit. Empty transactional-helper streams may omit the SQLite table; these are normalized as zero rows in the singleton control. Original large-run counts/digests are retained unchanged.

## Slow delivery, RSS, and stage boundaries

The delayed consumer uses the strict Python IPC helper and sleeps **20 ms per relationship batch**. All runs drain successfully: size 256 delivers one 256-row batch (15,360 Arrow logical bytes); size 2048 delivers four batches of at most 512 rows (30,720 bytes). Total rows are preserved. These figures describe **relationships only**, not candidate/field batch maxima.

20 ms sampled RSS across the 144 runs:

| Measured peak | Range, bytes |
|---|---:|
| Parent process | 18,661,376–227,770,368 |
| Aggregate descendants | 83,279,872–251,346,944 |
| Simultaneous parent + descendants | 104,939,520–478,871,552 |

These are sampled process RSS, not allocator high-water marks; separate parent/child maxima must not be added. Children include Python/PyArrow startup. Four small batches and 20–80 ms deliberate delay are **not a sustained saturation experiment** and do not prove constant total-memory scaling. Synchronous producer/dispatcher writes and pipe writes provide backpressure by construction; observed batch sizes are consistent with this, not proof against all buffering.

Relevant stage limits from implementation: native output producer pages relationships/unmatched at 512 rows; command IPC restricts batches to 4096 rows and 16 MiB, metadata to 1 MiB, and rejects compression. These are per-stage limits, not a whole-job RSS ceiling. In-memory records/indexes, graph candidates/components and optional scoring evidence are still retained; SQLite scratch is not disk-backed graph optimization. Source Arrow inputs here use 256-row batches. No oversized-frame, prolonged-stall, or large-scale RSS stress was newly run.

## Timings

Wall clock includes process/encoder startup, loading, matching, output, child startup and delayed delivery. Each median below pools 12 runs (evidence/output combinations × three trials); therefore these are descriptive, not isolated connector overhead estimates.

| Records/side | Backend | File median s | Python median s | Compiled median s |
|---|---|---:|---:|---:|
| 256 | memory | 12.732 | 12.268 | 11.331 |
| 256 | SQLite | 0.145 | 0.715 | 0.175 |
| 2048 | memory | 12.973 | 12.762 | 10.972 |
| 2048 | SQLite | 0.371 | 0.943 | 0.446 |

Memory runs initialize an otherwise unused encoder (logs commonly show ~9–10 s); SQLite avoids it. Memory wall times span 8.44–37.42 s; SQLite 0.142–1.005 s. Do not infer matching throughput or a compiled-source speedup from these startup-dominated totals. Packaged smoke passed (1.032 s); native fixture rerun passed (0.036 s). Historical builds took 378.229 s and 20.095 s; none were repeated.

## Failure, cleanup, and publication evidence

Fresh source-exit cases fail on both backends at source **Open** (truncated stream), with no delivered database. Fresh delayed-consumer exit-7 cases fail at sink **Finish** on both backends after consuming 256 relationship rows. A separate SQLite sink has already published its database: **multi-sink delivery is not atomic**. Do not interpret overall failure as rollback of every destination.

Two earlier `sink-failure` attempts are invalid fault-injection evidence: reusing output crossmap files failed constraint validation before reaching the sink. Fresh directories corrected this. The initial native smoke compiled successfully but failed because snapshot fixtures were missing; copying fixtures/goldens into the private snapshot and rerunning the existing executable passed.

Historical CLI errors do **not** display finished/potentially-partial destinations or secondary cleanup failures. No secondary cleanup error is visible in the retained logs, but that is not proof none occurred; no explicit cleanup-failure injection was captured. No private build/artifact deletion was attempted in this analysis. An initial singleton audit attempt hit an analysis-side empty-table SQL error after its file control passed; normalization was corrected and all three controls were completed in `acceptance-singleton-v2`.

## Observed versus final source

`environment.json` hashes the private build snapshot. Nine captured files differ from the current checkout (listed in `acceptance.json`). Material differences include:

- Current SQLite command ingestion uses bounded chunks and transactional unique-ID bulk loading instead of the observed ingestion route. **Observed SQLite RSS/timings do not validate this final path.**
- Current errors expose finished/potentially-partial sinks and cleanup-error counts; current command sinks have output-index/dataset labels. Historical errors cannot validate those diagnostics.
- Additional current child-cleanup tests, CLI binding labels, formatting and wire documentation also differ.

Final-source acceptance requires separate validation of these changes; this report deliberately does not rebuild or claim those gates passed. The historical connector/identity/parity evidence remains valid for the hashed observed snapshot.

## Sources and reproducibility

Sources used: `capture.py`, `followup.py`, `analyze.py`, `results.json`, `summary.json`, `environment.json`; private per-run `job.json`, SQLite delivered datasets, graph scoring logs and stdout/stderr; current output producer, I/O contracts, connector wire/process code; direct snapshot/current diffs (not a source review). `acceptance.py` reads historical tables read-only and creates only tiny private controls and benchmark analysis artifacts. `sha256.json` is refreshed for report/analysis files; it does not replace the historical source hashes. The private directory must remain available to repeat the full same-run audit.

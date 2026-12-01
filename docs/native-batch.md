# Native batch API

For subprocess Arrow IPC sources/sinks and runnable SQL examples, see
[Batch integrations](batch-integrations.md). The standalone native consumer is
`examples/batch-integrations/native/`.

`melder::batch::{BatchJob, run_batch_with_io}` runs the existing shared batch
engine with caller-owned synchronous `batch::io::{BatchSource, BatchSink}`
implementations. No CLI, Arrow, Python, fake dataset paths, CrossMap file or
output directory is required. Deserialize `config::Config`, then pass it to
`BatchJob::new` for defaults, semantic validation and field derivation.
`embeddings` may be omitted for these non-embedding jobs.

Supported scope:

- Ephemeral in-memory store, initially empty CrossMap and exclusions.
- Graph (default approximate, or exact) and explicit greedy assignment.
- Existing BM25, fuzzy, exact, numeric and generated synonym scoring and common
  ID/exact-prefilter behavior. Candidate generation is unchanged: fuzzy/exact
  fields alone do not generate candidates; configure BM25 or synonyms, or an
  exact prefilter/common-ID fast path.
- Relationships (`relationship_type: match` or `review`) and unmatched B rows.
  Unmatched best scores are preserved; best candidate IDs are unavailable in
  this engine result and are null. No unmatched A export in this slice.
- Only subscribed export datasets are projected, in chunks of at most 512 rows;
  the store, engine results and assignment graph still occupy whole-run memory.
- A then B, once; duplicate IDs are rejected. Input resource closure and output
  lifecycle/error details follow `batch::io` contracts.

Embedding fields use the shared store-backed index builder and matching pipeline.
Set exactly one of `embeddings.model` (local) or `embeddings.remote_encoder_cmd`
(remote); remote encoding also requires explicit `performance.encoder_pool_size`.
For example:

```yaml
embeddings:
  remote_encoder_cmd: "python3 tests/fixtures/stub_encoder.py --vector-dim 16"
performance:
  encoder_pool_size: 1
```

Local vector caching is opt-in via nonempty `embeddings.a_cache_dir` and optional
`b_cache_dir`. Native runs always compare the ingested records' text hashes;
dataset paths, connector commands, scripts and configuration files are **never**
source fingerprints. Changed contents invalidate vectors even at the same record
count. Remote native runs deliberately build cold (without reading or writing
vector caches), because a command does not provide trustworthy model identity.
No-embedding jobs remain pathless and do not initialize an encoder or cache.

SQLite storage, file exclusions, dictionary files, hooks and scoring evidence
are rejected by `BatchJob::new`, not silently approximated. Existing dataset paths, output bindings and CrossMap bindings in
`Config` are ignored, not loaded or persisted by the native runner. To bind a file
explicitly, supply `melder::data::FileBatchSource` on either side. Existing file-based
`meld run` jobs continue to use their configured storage and persistence. External
source and sink commands are configured through the CLI adapter rather than
this caller-owned native API; see [Batch integrations](batch-integrations.md).

Assignment completes before any sink begins. There is no durable match/scoring
log in this initial slice. Delivery errors are returned with dispatcher partial
completion and cleanup details; matching is not reversed, writes are not retried,
and successfully finished sinks are not aborted. Retrying creates a fresh run,
not a duplicate-free publication guarantee. Sink implementations control their
own buffering and publication transactions.

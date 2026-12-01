# Native batch API (Phase 1)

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

Embedding fields/index preparation, SQLite storage, file exclusions, dictionary
files, hooks and scoring evidence are rejected by `BatchJob::new`, not silently
approximated. Existing dataset paths, output bindings and CrossMap bindings in
`Config` are ignored, not loaded or persisted. This runner does not change CLI
routing or implement file/command adapters.

Assignment completes before any sink begins. There is no durable match/scoring
log in this initial slice. Delivery errors are returned with dispatcher partial
completion and cleanup details; matching is not reversed, writes are not retried,
and successfully finished sinks are not aborted. Retrying creates a fresh run,
not a duplicate-free publication guarantee. Sink implementations control their
own buffering and publication transactions.

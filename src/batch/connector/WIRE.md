# Executable I/O protocol v1

Build with `connector-ipc` (independent of Parquet). Commands are argv vectors,
never shell-expanded. The supplied working directory is used literally.

Environment: `MELDER_IO_VERSION=1`, `MELDER_IO_ROLE=source|sink`,
`MELDER_IO_DATASET=a|b|relationships|unmatched|candidate_edges|field_scores`,
`MELDER_IO_RUN_ID=<runner identifier>`.

Source stdout and sink stdin carry modern Arrow IPC streams, with the four-byte
continuation prefix and explicit eight-byte EOS. Sources must then close stdout
and exit successfully. Sinks must consume through EOS and exit successfully.
An exit failure after complete data is still a failure. Abort closes stdin
without EOS and kills/reaps the immediate child. Applications must not interpret
EOF without EOS as commit. Processes are trusted code, not sandboxed.

Source schemas contain uniquely named Utf8 columns. Null becomes an empty record
value; the native ingestion layer rejects empty IDs. Empty streams include schema
and EOS. Output schemas, in order (`?` means nullable):

* relationships: a_id Utf8, b_id Utf8, score Float64?, rank UInt8?, relationship_type Utf8, reason Utf8?
* unmatched: side Utf8 (`a`/`b`), id Utf8, best_id Utf8?, best_score Float64?
* candidate_edges: a_id Utf8, b_id Utf8, rank Int64, score Float64
* field_scores: a_id Utf8, b_id Utf8, field_a Utf8, field_b Utf8, method Utf8, score Float64, weight Float64

Dictionary and compressed messages are rejected. Metadata is limited to 1 MiB,
bodies and expanded native batches to 16 MiB, rows to 4096. Declared metadata and
body sizes are checked before allocation. No read-ahead queue is used. Stderr
and unused sink stdout are concurrently drained with fixed 8 KiB read buffers.
Only the most recent 8 KiB of stderr is retained in memory; unused stdout is
discarded. Transport failures report exit status (when available) and the number
of retained stderr bytes, never their contents, argv, or environment, to avoid
leaking credentials. The tail is best-effort and is not a durable diagnostic log.

Each pipe operation and exit/EOF wait has a 30-second deadline. Cleanup waits
at most two seconds for the immediate child. Transport failures close the pipes
and kill/reap the immediate child immediately, not only when the owner is dropped.
Inherited descendant pipes cannot
extend these deadlines; descendants themselves are not managed as a process tree.
This is not checkpoint/resume or distributed atomic delivery. Retry opens fresh
sources and may duplicate sink effects.

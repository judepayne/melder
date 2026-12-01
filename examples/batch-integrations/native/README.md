# Native Rust consumer — Phase 1 gate

This is a standalone Cargo application using only public `melder` APIs. It does
not launch `meld`, use Arrow, or create output/state files. Local fixture CSV
sources illustrate adapting external records: each opens once, pulls at most two
records at a time, and releases its reader on `close`. A synchronous collecting
sink consumes borrowed typed rows. Real database/network adapters can implement
the same traits without CSV.

From any working directory (use an absolute script path if elsewhere):

```sh
python3 examples/batch-integrations/native/check.py
```

Python is only the optional gate driver, not an application dependency. Direct run:

```sh
cargo run --locked --manifest-path examples/batch-integrations/native/Cargo.toml \
  --target-dir /tmp/melder-native-example-private-target
cargo run --locked --no-default-features \
  --manifest-path examples/batch-integrations/native/Cargo.toml \
  --target-dir /tmp/melder-native-example-private-target
```

The checked-in independent lockfile pins the external consumer. Default features
forward the library defaults; `--no-default-features` selects its minimal flat
build. `check.py` runs both from a temporary external cwd, rejects Arrow, Parquet
and PyO3 dependencies in each resolved Cargo tree, and checks formatting. Its
private target defaults to `/tmp/melder-native-example-private-target`; override
with `NATIVE_TARGET_DIR` for another private scratch location.

## What is asserted

The existing `benchmarks/batch/io_connectors/fixtures` and immutable baseline
`golden/{graph,greedy}` files are read directly, not copied/regenerated. Baseline
YAML is deserialized into `Config`, with evidence capture disabled for Phase 1,
then validated by `BatchJob`. No fake paths are synthesized or opened by the
native runner. Both strategies run three independent fresh jobs:
relationships-only, unmatched-only, and both subscriptions.

The gate compares IDs, accepted/review classification, score (baseline four
decimal precision), rank and reason; unmatched IDs and optional best candidate
fields also agree. It asserts one source open/close per side, begin/finish with no
abort, and no delivery of unsubscribed datasets. Expected fixture outcomes:
`b1/a1` and `b2/a2` match, `b3/a3` review, `b4` unmatched.

## Scope and validation

The full `check.py` gate passed: locked default and minimal builds/runs passed
all six strategy/subset cases each from an external cwd; both dependency trees
passed the Arrow/Parquet/PyO3 exclusion check, and formatting passed. This is a small semantic smoke gate, not a throughput
benchmark. Evidence datasets, persistence, seeded links, embeddings and CLI
routing are outside Phase 1. Projection of source columns is intentionally not
part of the native typed relationship schema. The dependency tree still includes
the library's normal inference/runtime dependencies: no Arrow does not mean a
small dependency graph. This consumer observes zero *delivery* of unsubscribed
rows; it cannot prove zero internal export allocations. Dispatcher fault/slow
sink/cleanup tests belong to the library, not this parity app.

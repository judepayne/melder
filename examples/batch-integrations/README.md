# Batch integration examples

See the [complete guide](../../docs/batch-integrations.md) for protocol,
configuration, limits and transaction caveats.

From the repository root, with PyArrow installed:

```sh
cargo build --no-default-features --features connector-ipc
cargo build --manifest-path examples/batch-integrations/command/Cargo.toml
python3 examples/batch-integrations/smoke.py target/debug/meld --command examples/batch-integrations/command/target/debug/melder-arrow-command-example
cargo run --manifest-path examples/batch-integrations/native/Cargo.toml --no-default-features
```

The smoke driver accepts any packaged `meld` path, runs with an isolated temporary
cwd, and never downloads a model. On Windows launch with `py -3` and append `.exe`
to executable paths. Connector argv uses the current `sys.executable` automatically.

Expected smoke assertions:

```text
PASS packaged meld SQLite A/B -> relationships
PASS compiled Arrow command
PASS strict EOS and transactional abort
```

The separately compiled native consumer prints six `PASS` lines for graph/greedy
subscription parity. It does not use subprocesses or Arrow.

- `python/melder_io_v1.py`: local versioned PyArrow helper, not a released SDK.
- `python/sqlite_connector.py`: one-pass A/B source and transactional output sink.
- `command/`: generic compiled IPC source with no Python runtime dependency.
- `native/`: external Rust consumer of Melder's native traits.

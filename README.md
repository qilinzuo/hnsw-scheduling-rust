# HNSW Query Execution in Rust

This repository contains the code for *Recall–Latency Trade-offs and Query Execution in Rust HNSW*. It compares single-threaded HNSW with exact vector search and explores how packed graph storage and batched neighbor processing affect query latency.

## Quick start

Use Rust 1.85 or later with Cargo. Run these commands from this directory:

```sh
cargo run --example basic
cargo test
```

The example indexes 128 two-dimensional points and prints the three nearest neighbors of (42.1, 42.1). The closest point has ID 42.

## Folder guide

| Folder | Purpose | Required for |
| --- | --- | --- |
| `src/` | HNSW, exact search, and unit tests | All builds |
| `benches/` | Rust benchmarks for search, scaling, and memory use | Cargo builds with the current `Cargo.toml` |
| `research/` | Scaling protocol, protocol tests, and thread counters | Running Rust tests and benchmarks |
| `tests/` | Integration tests for baseline search behavior | Running the full Rust test suite |
| `fixtures/` | CSV points and queries embedded by the integration tests | Integration tests in `tests/` |
| `examples/` | Minimal indexing and search example | Running the quick-start example |
| `scripts/` | Python tools to run experiments and analyze results | Running the experiments described in the paper |
| `docs/` | Experiment metadata, including search budgets | Running the experiment scripts in `scripts/` |

# LIFT CPU hybrid classifier and IR integration fixtures

This repository-only package contains a runnable synthetic classifier and older
IR integration fixtures. Neither uses patient data or establishes clinical
performance, quantum advantage, GPU/QPU execution or production latency.

## Runnable CPU example

Run from the repository root:

```bash
cargo run --locked -p lift-demo --bin lift-hybrid-classifier -- --samples 240 --epochs 45 --json /tmp/lift-classifier.json
```

A classical linear encoder maps four synthetic features to two angles. An ideal
two-qubit state-vector circuit produces Z expectations, then a classical
logistic head predicts a binary class. Training uses deterministic full-batch
gradient descent with central finite differences. `--seed` controls data and
initialization; `--help` lists training parameters. The JSON report contains
loss, held-out accuracy and the synthetic-data caveat.

This application calls the CPU state-vector API directly. It is not an execution
engine for arbitrary hybrid IR, a medical classifier or a noisy QPU simulator.

## Historical integration fixtures

The `cnn_encoder.lif` and `quantum_vqc.lif` examples and the `lift-demo` binary
illustrate IR construction, static analyses and library APIs. Their full CNN/VQC
pipeline includes operations outside the checked LLVM/ONNX subset. Treat export
refusals as support boundaries; do not use this legacy harness to qualify a
production deployment.

For checked executable tensor programs, use the root
[README](../../README.md), [backend contract](../../docs/PRODUCTION-SUBSET.md)
and independent backend tests. For current qualification evidence and blockers,
see the [release record](../../docs/RELEASE-0.5.0.md).

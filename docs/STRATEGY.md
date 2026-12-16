# LIFT — Evaluation and Integration Guide

LIFT is experimental compiler infrastructure for representing, verifying,
transforming and analyzing tensor and quantum IR. A restricted CPU tensor subset
has executable LLVM/ONNX validation. It is not a complete GPU/QPU deployment
platform or a validated application for healthcare, finance or other industries.

## Who can evaluate LIFT

Compiler engineers can evaluate the Rust IR APIs, verification and managed passes.
AI infrastructure engineers can integrate the documented CPU tensor subset.
Quantum researchers can inspect gate/resource representations and small ideal
state-vector simulations. Hybrid algorithms are represented in IR; a working
VQE/QAOA optimization runtime is not included.

## Establish an acceptance workload

Choose a real model and list its operators, shapes, dtypes and required outputs.
Compare it with [PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md). Unsupported operations
must be implemented and qualified before that workload can execute through LIFT.
Do not infer model execution from a successful parse, static prediction or pass.

For quantum evaluation, record the supported simulation gates, initial state,
expected amplitudes and required target basis. Unsupported native lowering fails
explicitly. Hardware profiles and noise/QEC formulas are analytical assumptions,
not device calibration or execution results.

## Reproduce correctness before measuring performance

From a source checkout, follow the README build and validation instructions:

```bash
cargo build --workspace --locked
cargo test --workspace --locked
bash examples/validate_all.sh
```

The independent backend suite compares the qualified CPU subset with NumPy and
ONNX Runtime. Documentation verification runs in CI. The current support map is
[CAPABILITIES.md](CAPABILITIES.md); follow-up evidence is in
[QUANTUM-STABILIZATION.md](QUANTUM-STABILIZATION.md).

## Measure costs on your workload

Use identical inputs, hardware, precision and output tolerances for baseline and
candidate. Measure latency distributions, throughput, actual peak resident and
device memory, energy if instrumented, and integration effort. Include warmup,
compiler/runtime versions and repeated runs. A static roofline or energy estimate
is not a measured improvement or a compliance report.

An economic estimate can use measured compute charges and engineering hours:
`estimated net benefit = measured cost reduction - integration and maintenance
cost`. State the observation period and uncertainty. There is no established
30–60% cost saving, delivery-time multiplier, staffing reduction or guaranteed
return on investment for LIFT. Earlier numerical industry scenarios were not
validated customer outcomes and have been removed.

## Integration boundaries

The LLVM ABI trusts correctly sized caller buffers and requires the shipped C
runtime. Use the exact operator/type/layout contract and handle errors. ONNX
models must pass the official checker and run with the intended runtime kernels.
Quantization and FlashAttention transformations currently express IR intent;
current executable exporters reject these unsupported semantics.

`optimise --config` enforces configured static budgets before replacing output,
rejecting incomplete estimates. A100/H100 time limits use static profiles.
Backend/precision metadata, shots and mitigation settings do not start hardware
execution. Full QPU integration, GPU kernels, automatic differentiation, general
model import and representative long-duration service qualification remain
future work. Production decisions require workload-specific evidence.

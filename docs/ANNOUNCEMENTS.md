# LIFT — Accurate Project Description

These templates describe the source checkout. Before publishing an announcement,
verify the referenced revision, release contents and CI. No announcement is sent
by maintaining this file.

## Short description

LIFT is an experimental Rust compiler framework with a shared SSA intermediate
representation for tensor, quantum and hybrid programs. It provides parsing,
verification, managed optimization passes and static cost analysis. A documented
CPU tensor subset exports executable LLVM IR and standard ONNX models, tested
against independent numerical references.

## Technical description

The catalogs contain 110 tensor, 48 quantum and 21 hybrid operation names. These
are representable operations, not executable kernel counts. The 13 named passes
have different support boundaries. Quantization adds metadata; FlashAttention
rewrites IR; neither supplies an executable optimized kernel in the current
backends.

The ideal CPU quantum reference simulator supports up to 20 qubits and a limited
IR gate subset (H, X, Z, RZ and CX). Quantum/hybrid contracts check supported
operand/result conventions. Kraus channels are validated and their fidelity is
computed from operators. Static noise/device/QEC models do not replace a noisy
circuit simulator or measured hardware behavior. Native lowering returns an
error when it cannot satisfy the selected provider basis.

CLI optimization checks configured static budgets before writing output and
refuses incomplete estimates. This does not establish runtime resource usage.
PyTorch FX/OpenQASM import, general binary ONNX import, GPU/QPU execution and
full hybrid training are not implemented execution paths.

## Evidence to link

- [Capability boundaries](CAPABILITIES.md)
- [Executable CPU subset and ABI](PRODUCTION-SUBSET.md)
- [Quantum/documentation stabilization](QUANTUM-STABILIZATION.md)
- The repository CI and numerical backend validation suite

Avoid quantified speedup/cost-saving promises, claims of production-ready quantum
execution, or claims that all catalog operations are implemented kernels. Publish
measurements only with a reproducible workload and the precise revision tested.

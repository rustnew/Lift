> Current implementation boundaries: [CAPABILITIES.md](CAPABILITIES.md),
> [PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md) and
> [QUANTUM-STABILIZATION.md](QUANTUM-STABILIZATION.md). This architecture
> document describes both implemented IR facilities and future execution goals.

<div align="center">

<img width="1262" height="602" alt="LIFT Framework" src="https://github.com/user-attachments/assets/3880ecec-ff3f-4b44-b256-c3a9f07ee813" />

# LIFT

**Language for Intelligent Frameworks and Technologies**

A shared intermediate representation for tensor and quantum programs.

*Simulate before you run. Compile once. Optimise everywhere.*

[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](../LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.80+-orange.svg)](https://rustlang.org)
[![CI](https://github.com/rustnew/Lift/actions/workflows/ci.yml/badge.svg)](https://github.com/rustnew/Lift/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/Version-0.5.0-blue.svg)](CAPABILITIES.md)
[![Status](https://img.shields.io/badge/Status-Research%20Alpha-gold.svg)](CAPABILITIES.md)

</div>

---

## Overview

LIFT is a **unified compiler infrastructure** that treats AI computation (tensors, gradients, attention) and quantum computation (qubits, gates, noise models) as first-class citizens in the same SSA-based intermediate representation. One `.lif` source file, one `.lith` config, one target pipeline: **simulate, predict, optimise, compile**.

That target is a work in progress, not today's state — see
[docs/CAPABILITIES.md](CAPABILITIES.md) for an honest, source-verified
breakdown of what's real versus planned for each of the four stages.
Analysis and prediction use static models. The ideal quantum simulator executes
a limited gate subset on CPU. LLVM and ONNX have documented executable CPU
tensor subsets; GPU/QPU execution and the remaining catalog are experimental or
unimplemented. A successful parse or export is not general execution support.

```
 .lif source ──► LIFT-CORE (SSA IR) ──► SIMULATE ──► PREDICT ──► OPTIMISE ──► COMPILE
                      │                    (static)                              │
          ┌───────────┼───────────┐                                 ┌────────────┼────────────┐
     LIFT-TENSOR  LIFT-QUANTUM  LIFT-HYBRID                   OpenQASM 3   LLVM IR text   ONNX
     110 tensor   48 gates     21 hybrid                     (subset)       (CPU)       (subset)
     operations   Kraus/QEC     VQC/VQE ops                                              CUDA PTX (planned)
```

---

## Why LIFT?

LIFT explores a shared representation for tensor and quantum programs. Evaluate
it against an actual workload and the supported execution boundaries; this
project does not establish superiority over other compiler frameworks.

### Design goals and current scope

1. **One IR for AI + Quantum** -- Both are equal citizens in the same SSA graph. Joint optimisation across classical and quantum operations.
2. **Noise in the type system** -- Physical qubit types can carry T1/T2 and fidelity metadata. Analysis uses explicit static noise assumptions; it is not a device-calibrated noisy simulator.
3. **Linear qubit types** -- Resource checks reject duplicate consumption and leaked qubits in supported function graphs; general branch-sensitive quantum control flow is not supported.
4. **Simulation-first compilation** -- FLOP count, peak memory, circuit depth, expected fidelity, energy cost -- all computed *before* hardware runs. The CLI optimization path checks configured static budgets before writing output; incomplete estimates fail closed. These limits do not measure runtime hardware usage.
5. **One config language** -- The `.lith` file selects passes and static budgets. Hardware-related metadata does not supply an execution runtime.

---

## Architecture

```
  USER        .lif source  |  .lith config  |  lift(1) CLI
  FRONTEND    Lexer > Parser > AST > SSA Builder  |  ONNX JSON subset (FX/QASM planned)
  DIALECTS    LIFT-CORE  |  LIFT-TENSOR  |  LIFT-QUANTUM  |  LIFT-HYBRID
  ANALYSIS    Shape inference  |  FLOP count  |  Noise sim  |  Energy model  |  Roofline
  PASSES      TensorFusion  FlashAttention  GateCancellation  RotationMerge  LayoutMapping  CSE ...
  BACKENDS    OpenQASM 3 (experimental subset) | LLVM IR (CPU subset) | ONNX (checked subset)  |  CUDA PTX, XLA (planned)
  MODELS      Static GPU/QPU profiles; these do not provide hardware execution
```

### Crate Map

| Crate | Purpose | Key contents |
|-------|---------|-------------|
| `lift-core` | SSA IR foundation | Types, values, operations, blocks, regions, verifier, printer, pass manager |
| `lift-ast` | Frontend | Lexer, parser, AST, IR builder for `.lif` files |
| `lift-tensor` | AI dialect | 110 ops (attention, conv, pooling, MoE, quantisation, GNN, fused), shape inference |
| `lift-quantum` | Quantum dialect | 48 gates (IBM/Rigetti/IonQ native), noise models, Kraus channels, QEC, topology |
| `lift-hybrid` | Fusion dialect | 21 ops (VQC, VQE, QAOA), gradient methods, encoding strategies, GPU-QPU transfer |
| `lift-sim` | Analysis engine | Cost models (A100/H100), quantum cost (superconducting/trapped-ion/neutral-atom), energy, carbon |
| `lift-predict` | Prediction | Roofline model, budget enforcement |
| `lift-opt` | Optimisation | 13 passes: DCE, constant fold, tensor fusion, flash attention, gate cancel, rotation merge, CSE, quantisation, noise-aware schedule, layout mapping, canonicalise, gate decomposition, real routing |
| `lift-import` | Importers | Static FP32 ONNX JSON subset; FX/OpenQASM return explicit errors |
| `lift-export` | Backends | LLVM IR, ONNX (opset 21), OpenQASM 3 |
| `lift-config` | Configuration | `.lith` parser and validator |
| `lift-cli` | CLI | `lift verify`, `lift analyse`, `lift print`, `lift optimise`, `lift predict`, `lift export` |
| `lift-codegen` | Codegen | Programmatic model generation, multi-format export |

---

## Quick Start

```bash
# Install Rust 1.80+
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Clone and build
git clone https://github.com/rustnew/Lift.git
cd Lift
cargo build --workspace --release --locked

# Run tests (workspace tests)
cargo test --workspace --locked

# Install the `lift` CLI on your PATH (or use `cargo run -p lift-cli --` instead)
cargo install --path crates/lift-cli --locked
```

### Example: Tensor Program

```bash
cat > hello.lif << 'EOF'
#dialect tensor
module @test {
    func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
        %out = "tensor.relu"(%x) : (tensor<4xf32>) -> tensor<4xf32>
        return %out
    }
}
EOF

lift verify  hello.lif    # Check IR well-formedness
lift analyse hello.lif    # FLOPs, shapes, memory estimate
lift print   hello.lif    # Pretty-print the IR
```

### Example: Quantum Circuit

```lif
#dialect quantum
module @bell {
    func @bell_state(%q0: qubit, %q1: qubit) -> (bit, bit) {
        %q2 = "quantum.h"(%q0) : (qubit) -> qubit
        %q3, %q4 = "quantum.cx"(%q2, %q1) : (qubit, qubit) -> (qubit, qubit)
        %b0 = "quantum.measure"(%q3) : (qubit) -> bit
        %b1 = "quantum.measure"(%q4) : (qubit) -> bit
        return %b0, %b1
    }
}
```

(Every `%name` is assigned exactly once — SSA requires this. Reusing `%q0` as
both the block argument and a gate result, as an earlier version of this
example did, fails `lift verify` with `MultipleDefinition`.)

---

## The `.lith` Configuration

One file controls the entire compilation pipeline:

```lith
[target]
backend = "llvm"
device = "h100"
precision = "fp16"

[quantum]
provider = "ibm_kyoto"
topology = "heavy_hex"
num_qubits = 27

[optimisation]
level = O3
passes = canonicalize, tensor-fusion, gate-cancellation, gate-decomposition, real-routing

[budget]
max_memory_bytes = 80000000000
max_time_ms = 200.0
min_fidelity = 0.92
```

---

## Optimisation Passes

All 13 passes are reachable from the CLI and from `.lith`'s `[optimisation] passes = ...`.

| Pass | Domain | Description |
|------|--------|-------------|
| Canonicalise | All | Normalise IR to canonical form |
| Constant Folding | All | Evaluate compile-time constants |
| Dead Code Elimination | All | Remove unused operations |
| Common Subexpression Elimination | All | Deduplicate identical computations |
| Tensor Fusion | AI | Fuse MatMul+Bias+ReLU, Linear+GELU/SiLU, Conv+BN+ReLU chains |
| Flash Attention | AI | Replace standard attention with FlashAttention above a sequence-length threshold |
| Quantisation | AI | Annotate compute-heavy ops for INT8/INT4/FP8 quantisation |
| Gate Cancellation | Quantum | Cancel H·H=I, X·X=I, S·Sdg=I, T·Tdg=I, including non-consecutive pairs |
| Rotation Merge | Quantum | Merge Rz(a)·Rz(b) → Rz(a+b), including non-consecutive pairs |
| Noise-Aware Schedule | Quantum | Reorder gates to minimise decoherence |
| Layout Mapping | Quantum | Legacy pass: annotates non-adjacent 2-qubit gates with `needs_swap = true` — does not insert SWAPs itself |
| Gate Decomposition | Quantum | Replace H/T/Tdg/S/Sdg/Y/RX with the target provider's native gate set |
| Real Routing | Quantum | Insert real `quantum.swap` ops (BFS shortest path) so 2-qubit gates land on connected physical qubits |

---

## Current Status

| Component | Status | Coverage |
|-----------|--------|----------|
| `lift-core` | Experimental; see capability boundaries | SSA IR, types, verifier, printer, pass manager |
| `lift-ast` | Experimental; see capability boundaries | Full lexer, parser, AST, IR builder |
| `lift-tensor` | Experimental; see capability boundaries | 110 operations, shape inference, FLOP counting |
| `lift-quantum` | Experimental; see capability boundaries | 48 gates, noise models, Kraus channels, QEC codes, topology |
| `lift-hybrid` | Experimental; see capability boundaries | 21 operations, gradient methods, encoding strategies |
| `lift-sim` | Experimental; see capability boundaries | Cost models, energy model, quantum simulation, budget tracking |
| `lift-predict` | Experimental; see capability boundaries | Roofline model, budget enforcement |
| `lift-opt` | Experimental; see capability boundaries | 13 optimisation passes |
| `lift-import` | Restricted | Static FP32 ONNX protobuf-JSON MatMul/Add/Relu translates into IR; binary ONNX, PyTorch FX and OpenQASM import are unavailable |
| `lift-export` | Active | CPU LLVM and ONNX have checked executable subsets; OpenQASM exports supported standard instructions and rejects unsupported semantics |
| `lift-config` | Experimental; see capability boundaries | `.lith` parser and types |
| `lift-cli` | Experimental; see capability boundaries | verify, analyse, print, optimise, predict, export |
| `lift-codegen` | Experimental; see capability boundaries | programmatic model generation, multi-format export |

**Local verification (2026-12-16):** 618 Rust tests pass across 15 workspace members on stable and Rust 1.80.1. The final release revision still needs remote platform checks; see [the release record](RELEASE-0.5.0.md).

---

## Roadmap

| Phase | Target | Milestone |
|-------|--------|-----------|
| Core IR + Dialects | Done | SSA IR and declared tensor/quantum/hybrid catalogs; semantic coverage varies |
| Optimisation Passes | Done | 13 passes implemented and tested |
| Analysis Engine | Done | Cost models, energy, noise simulation |
| Broader Import/Export | Planned | Binary ONNX/PyTorch FX/OpenQASM import and expanded checked export coverage |
| Hardware Backends | Planned | CUDA PTX, native OpenQASM execution |
| Python Bindings | Planned | PyO3-based Python API |
| v1.0 Release | No committed date | Requires broader semantics, workload qualification and documented compatibility |

---

## Contributing

| Area | Difficulty | Description |
|------|-----------|-------------|
| CUDA PTX backend | Hard | GPU code generation for tensor ops |
| State vector simulator | Medium | Extend the existing ideal CPU gate subset; measurement/noise and GPU execution remain future work |
| Qiskit importer | Medium | Import Qiskit circuits into LIFT IR |
| API documentation | Easy | Rustdoc for all public items |
| Tutorials | Easy | Getting started guides and examples |

See [CONTRIBUTING.md](../CONTRIBUTING.md) for code style and PR process.

---

## Citation

```bibtex
@software{lift2025,
  title  = {LIFT: Language for Intelligent Frameworks and Technologies},
  author = {LIFT Framework Contributors},
  year   = {2025},
  url    = {https://github.com/rustnew/Lift},
  note   = {Unified IR for AI and Quantum Computing}
}
```

## License

MIT -- see [LICENSE](../LICENSE).

---

<div align="center">

*LIFT -- Because the future of computation is both intelligent and quantum, and it deserves a unified foundation.*

</div>
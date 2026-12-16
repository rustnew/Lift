# LIFT — A Unified Intermediate Representation for AI and Quantum Computing

> A Rust compiler framework for representing, verifying and transforming tensor and quantum programs.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.80%2B-orange.svg)](https://www.rust-lang.org/)
[![Workspace version](https://img.shields.io/badge/workspace-0.5.0-green.svg)](Cargo.toml)
[![crates.io](https://img.shields.io/crates/v/lift-core.svg)](https://crates.io/crates/lift-core)
[![Documentation](https://img.shields.io/docsrs/lift-core)](https://docs.rs/lift-core)
[![CI](https://github.com/rustnew/Lift/actions/workflows/ci.yml/badge.svg)](https://github.com/rustnew/Lift/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/rustnew/Lift)](https://github.com/rustnew/Lift/releases)
[![Docs Book](https://img.shields.io/badge/docs-book-blue)](https://rustnew.github.io/Lift/)

LIFT is a Rust compiler framework built around a single SSA-based
intermediate representation that treats **tensor operations** (AI/ML),
**quantum gates**, and **classical–quantum hybrid computation** as equal
citizens in the same graph. One pipeline handles all three: **define →
verify → optimise → analyse → predict → export**.

**Status:** experimental compiler infrastructure for research and controlled
prototypes. Operation names and successful exports do not establish executable
backend support. A checked CPU LLVM/ONNX subset now has numerical execution
tests; general control flow, GPU/QPU execution and the remaining operation
catalog are outside that qualified subset. See the [supported production boundaries](docs/PRODUCTION-SUBSET.md)
and the [initial stability audit](docs/STABILITY-AUDIT.md).

## Why LIFT?

AI models run on GPUs, quantum circuits run on QPUs, and hybrid
classical-quantum workloads (VQE, QAOA, quantum machine learning) need both —
but today they live in separate IRs and separate toolchains with no shared
way to reason about them.

1. **One IR, two worlds** — tensors and qubits share one SSA graph, so
   classical and quantum data dependencies can be represented together.
2. **Quantum metadata and noise models** — physical qubit types can carry
   coherence and fidelity information; library models estimate circuit noise
   and device costs. These are models, not hardware measurements.
3. **Qubit resource checks** — verification detects repeated consumption
   and leaked qubits in supported function graphs. General branch-sensitive
   quantum control flow remains outside the verified subset.
4. **Analysis before execution** — estimate FLOPs, memory traffic, live
   tensor storage and circuit costs. Warnings identify incomplete estimates;
   the optimizer enforces configured static budgets before writing output.
5. **Configurable pipelines** — `.lith` files select optimisation passes and
   device settings. Configured budgets are checked by `optimise`; target precision, shots and other metadata are not hardware execution controls.

## Key Features

- **179 declared operations** — 110 tensor, 48 quantum and 21 hybrid names. This catalog describes representable operations; it is not a count of executable kernels or complete semantic contracts.
- **13 optimisation passes** with preset `O0`–`O3` pipelines, explicit-pass override, and per-pass enable/disable
- **Verification and rollback** — SSA and function boundaries, interner handles, qubit resources, dialect arities and selected tensor shape/type contracts; managed passes restore the context after a failure
- **Reference quantum transformations** — restricted native gate decomposition (unsupported targets fail) and BFS-based SWAP routing over declared wires; no QPU execution is implied
- **Non-adjacent gate cancellation, rotation merging, and generic tensor fusion**
- **Checked CPU LLVM and binary ONNX exports** for a documented tensor subset; experimental OpenQASM formatting
- **Cost modelling and performance prediction** — roofline analysis, GPU/QPU device profiles, energy/carbon estimation
- **Programmatic model generation** — a `ModelBuilder` Rust API and a `lift-codegen` binary for defining models in code
- **Ideal CPU quantum simulation** — a state-vector reference API for up to 20 qubits; IR execution currently supports H, X, Z, RZ and CX gates
- **Restricted ONNX import** — static FP32 protobuf-JSON graphs containing MatMul, Add and Relu; unsupported graphs fail explicitly

## Architecture

The pipeline reads left to right: **Frontend → Core (with semantic
verification) → Dialects → Optimise → Analyse → Export**.

```mermaid
flowchart LR
    subgraph Frontend["Frontend"]
        LIF[".lif source"]
        LITH[".lith config"]
        CODGEN["lift-codegen / ModelBuilder"]
    end

    subgraph Core["Core + Verify"]
        AST["lift-ast (lexer / parser)"]
        IR["lift-core — SSA IR, verifier"]
    end

    subgraph Dialects["Dialects"]
        TEN["lift-tensor (AI ops)"]
        QUA["lift-quantum (gates, noise)"]
        HYB["lift-hybrid (hybrid operations)"]
    end

    subgraph Optimise["Optimise"]
        CFG["lift-config (O0-O3)"]
        OPT["lift-opt (13 passes)"]
    end

    subgraph Analyse["Analyse"]
        SIM["lift-sim (FLOPs, memory)"]
        PRED["lift-predict (roofline)"]
    end

    subgraph Export["Export"]
        LLVM["LLVM IR"]
        ONNX["ONNX"]
        QASM["OpenQASM 3.0"]
    end

    LIF --> AST
    LITH --> CFG
    CODGEN --> AST
    CODGEN --> IR
    AST --> IR
    IR --> TEN & QUA & HYB
    IR --> OPT
    CFG --> OPT
    OPT --> SIM
    SIM --> PRED
    IR --> SIM
    IR --> LLVM & ONNX & QASM
    OPT --> LLVM & ONNX & QASM

    classDef stage fill:#e8f0fe,stroke:#1a73e8,color:#174ea6;
    class Frontend,Core,Dialects,Optimise,Analyse,Export stage;
```

Full architecture and the crate dependency graph: [docs/LIFT_design.md](docs/LIFT_design.md).

### Crates

The workspace contains 15 crates: the 13 library/tool packages below, plus the
repository-only `lift-tests` and `lift-demo` packages. Published crates and
documentation may lag the implementation on `main`; use the source checkout
for the behavior described here.

| Crate | Description |
|-------|-------------|
| [`lift-core`](https://crates.io/crates/lift-core) | SSA IR, type system, verifier, printer, pass manager, `ModelBuilder` |
| [`lift-ast`](https://crates.io/crates/lift-ast) | Lexer, parser, IR builder for `.lif` source files |
| [`lift-tensor`](https://crates.io/crates/lift-tensor) | Tensor operation catalog, selected shape/type contracts and static cost formulas |
| [`lift-quantum`](https://crates.io/crates/lift-quantum) | 48 quantum gates, hardware providers, topology, noise, QEC |
| [`lift-hybrid`](https://crates.io/crates/lift-hybrid) | 21 hybrid ops — encoding, gradients, variational algorithms |
| [`lift-opt`](https://crates.io/crates/lift-opt) | 13 optimisation passes (classical, quantum, AI-specific) |
| [`lift-sim`](https://crates.io/crates/lift-sim) | Cost models, energy estimation, reactive budgets |
| [`lift-predict`](https://crates.io/crates/lift-predict) | Roofline-based performance prediction |
| [`lift-import`](https://crates.io/crates/lift-import) | Restricted ONNX protobuf-JSON importer; PyTorch FX and OpenQASM import are unimplemented |
| [`lift-export`](https://crates.io/crates/lift-export) | LLVM IR, ONNX, OpenQASM 3.0 exporters |
| [`lift-config`](https://crates.io/crates/lift-config) | `.lith` configuration file parser |
| [`lift-cli`](https://crates.io/crates/lift-cli) | Command-line interface (installs as `lift`) |
| [`lift-codegen`](https://crates.io/crates/lift-codegen) | Programmatic model generation binary |

Docs for any crate: `https://docs.rs/<crate-name>`.

## Quick Start

**Requires Rust 1.80+** ([rustup](https://rustup.rs/)). Rust 1.80.1 and stable
are checked in CI. Run the commands below from the repository root; they use
the tracked lockfile and the current source implementation.

```bash
git clone https://github.com/rustnew/Lift.git
cd Lift
cargo build --release --locked -p lift-cli
```

```bash
cargo run --release --locked -p lift-cli -- verify examples/tensor_mlp.lif
cargo run --release --locked -p lift-cli -- analyse examples/tensor_mlp.lif --format json
cargo run --release --locked -p lift-cli -- optimise examples/tensor_mlp.lif --output optimized.lif
cargo run --release --locked -p lift-cli -- export optimized.lif --backend onnx --output model.onnx
cargo run --release --locked -p lift-cli -- predict examples/phi3_mini.lif --device h100 --energy --allow-incomplete
cargo run --release --locked -p lift-cli -- predict examples/quantum_bell.lif --quantum superconducting
```

The executable is `target/release/lift` (`target/release/lift.exe` on Windows).
`cargo install lift-cli --locked` installs a published release; it may not contain
the changes described for this checkout. `--allow-incomplete` acknowledges that a static
prediction is partial; it does not make the estimate hardware-validated.

### As a library

To use the implementation described here from another Rust project, pin the
audited source revision. PR #6 contains this implementation and is still
awaiting merge; version 0.5.0 remains a local release candidate. Update the pin
deliberately when upgrading.

```toml
[dependencies]
lift-core   = { git = "https://github.com/rustnew/Lift.git", rev = "46f89ad7d1ae13bb555755d477db82a96bd93f54" }
lift-ast    = { git = "https://github.com/rustnew/Lift.git", rev = "46f89ad7d1ae13bb555755d477db82a96bd93f54" }
lift-tensor = { git = "https://github.com/rustnew/Lift.git", rev = "46f89ad7d1ae13bb555755d477db82a96bd93f54" }
lift-opt    = { git = "https://github.com/rustnew/Lift.git", rev = "46f89ad7d1ae13bb555755d477db82a96bd93f54" }
lift-export = { git = "https://github.com/rustnew/Lift.git", rev = "46f89ad7d1ae13bb555755d477db82a96bd93f54" }
```

```rust
use lift_ast::{parse_source, IrBuilder};
use lift_core::{Context, DialectRegistry, PassManager, PassResult, verifier};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = r#"module @demo {
        func @forward(%x: tensor<4xf32>) -> tensor<4xf32> {
            %y = "tensor.relu"(%x) : (tensor<4xf32>) -> tensor<4xf32>
            return %y
        }
    }"#;
    let program = parse_source(source).map_err(|e| format!("{e:?}"))?;
    let mut ctx = Context::new();
    IrBuilder::new().build_program(&mut ctx, &program)?;

    let mut registry = DialectRegistry::new();
    lift_core::dialect::register_builtin_dialects(&mut registry);
    lift_tensor::dialect::register_tensor_dialect(&mut registry);
    verifier::verify_with_dialects(&ctx, &registry).map_err(|e| format!("{e:?}"))?;

    let mut pm = PassManager::new();
    pm.add_pass(Box::new(lift_opt::Canonicalize));
    for (name, result) in pm.run_all_with_dialects(&mut ctx, &registry) {
        match result {
            PassResult::Error(message) => return Err(format!("{name}: {message}").into()),
            PassResult::RolledBack => return Err(format!("{name} rolled back").into()),
            _ => {}
        }
    }

    let model = lift_export::OnnxExporter::new().export_binary(&ctx)?;
    std::fs::write("model.onnx", model)?;
    Ok(())
}
```

Defining models programmatically instead of writing `.lif` by hand: see
`ModelBuilder` in [docs/LIFT_Guide.md](docs/LIFT_Guide.md) or run `cargo run
--locked --bin lift-codegen` for a model-generation example. This command writes
generated files in `examples/` and reports unsupported backend exports explicitly.

## Export Backends

- **LLVM IR** — `--backend llvm`. Executable CPU code for static contiguous
  `f32`/`f64` primitives. Link the shipped C runtime. Unsupported types,
  layouts, attributes and operations return errors.
- **ONNX** — `--backend onnx`. Standard binary ModelProto when writing a
  file; `--format text` and `--format json` expose the same model in text.
  Opset 21, exact element types and checked operations/attributes. Models
  are tested with the official checker and ONNX Runtime.
- **OpenQASM 3.0** — `--backend qasm`. Experimental circuit formatting;
  generic gates and control-flow wrappers are explicitly rejected.

The exact subset, C ABI and qualification limits are in
[PRODUCTION-SUBSET.md](docs/PRODUCTION-SUBSET.md).

| Extension | Description |
|-----------|-------------|
| `.lif` | LIFT IR source code |
| `.lith` | Compilation configuration |
| `.ll` | LLVM IR export |
| `.onnx` | ONNX binary ModelProto |
| `.qasm` | OpenQASM 3.0 export |

## Examples

See [`examples/`](examples/) — hand-written models (`phi3_mini.lif`,
`llama2_7b.lif`, `mistral_7b.lif`, `bert_base.lif`, `quantum_bell.lif`) and
programmatically generated ones (`cargo run --bin lift-codegen`). Validate
the full pipeline end-to-end:

```bash
cargo build --workspace --locked
cargo test --workspace --locked       # 618 Rust tests
bash examples/validate_all.sh         # 85 smoke/capability checks
```

For numerical backend checks, use Linux with Clang, the GNU linker and Python
3.12. The tests compile the shipped CPU runtime and compare results with NumPy;
ONNX models also pass through the official checker and ONNX Runtime.

```bash
python3.12 -m venv /tmp/lift-backend-venv
/tmp/lift-backend-venv/bin/python -m pip install -r tests/backend-requirements.txt
/tmp/lift-backend-venv/bin/python scripts/validate_backends.py   # 14 methods, 40 primitive/dtype subcases
```

Rust CI covers Linux, Windows and macOS, plus Rust 1.80.1 on Linux. Backend
execution checks run on Linux. These checks do not qualify every operation,
provider or production workload; see [the verification boundaries](docs/PRODUCTION-SUBSET.md).

## Documentation

- **📖 [Online book](https://rustnew.github.io/Lift/)** — the full documentation set, searchable
- [LIFT_Guide.md](docs/LIFT_Guide.md) — feature guide with code examples for every crate
- [LIFT_Manual.md](docs/LIFT_Manual.md) — user manual with real-world use cases
- [LIFT_design.md](docs/LIFT_design.md) — architecture and design
- [DIALECTS.md](docs/DIALECTS.md) — full dialect reference (tensor, quantum, hybrid)
- [CAPABILITIES.md](docs/CAPABILITIES.md) — honest capabilities, limits, and roadmap
- [PRODUCTION-SUBSET.md](docs/PRODUCTION-SUBSET.md) — executable subset, C ABI and verification evidence
- [STABILITY-AUDIT.md](docs/STABILITY-AUDIT.md) — initial premortem and failure scenarios
- [STRATEGY.md](docs/STRATEGY.md) — who uses LIFT and why
- [CHANGELOG.md](CHANGELOG.md) — version history

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for the
development workflow and PR process. This project follows a
[Code of Conduct](CODE_OF_CONDUCT.md); see [SECURITY.md](SECURITY.md) to
report a vulnerability.

## Roadmap

```mermaid
flowchart LR
    V3["v0.3 — IR, dialects, export"]
    V4["v0.4 — O0-O3 pipeline, 13 passes, crates.io"]
    V5["Next — broader execution and interoperability"]
    V6["v0.6 — autodiff, Python bindings, v1.0"]
    V3 --> V4 --> V5 --> V6
```

**Implemented in the 0.5.0 release candidate** — `O0`–`O3` pipelines,
managed-pass rollback, selected semantic contracts, limited CPU quantum
simulation, checked CPU LLVM/binary ONNX exports, and restricted ONNX JSON import.

**Next** — broader tensor execution and operator contracts, tuned CPU/GPU
lowering, binary ONNX/PyTorch FX/OpenQASM import, general control-flow analysis,
SABRE-style placement and representative production workload qualification.

**v0.6** — automatic differentiation, PyO3 Python bindings, multi-file
support, v1.0 release.

The [original v0.5 plan](docs/ROADMAP-v0.5.md) provides background;
[CAPABILITIES.md](docs/CAPABILITIES.md) records the current implementation status.

## License

[MIT](LICENSE)

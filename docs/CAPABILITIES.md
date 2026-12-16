# LIFT capability boundaries

This is the current capability map. The initial investigation is preserved in
[STABILITY-AUDIT.md](STABILITY-AUDIT.md); follow-up implementation, evidence and
ABI details are in [PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md).

## Supported and tested paths

| Area | Current implementation | Boundary |
| --- | --- | --- |
| IR construction | Rust model builder, lexer/parser and transactional text frontend | Attribute depth 64, CLI source limit 64 MiB; no multi-file linker |
| Structural verification | SSA definition/order, lexical capture dominance, function signatures, terminators, ownership back-references and interner validity | General CFG successor/dominator analysis is not implemented; unsafe cross-block captures are rejected |
| Tensor semantics | Input arities; shape/dtype/result checks for matmul, arithmetic, selected activations and convolutions | Catalog entries without complete contracts remain experimental |
| Quantum resources | Gate operand/result contracts, finite rotation parameters, duplicate-consumption and function-owned qubit leakage checks | General branch-sensitive quantum control flow remains unsupported |
| Managed transformations | Full-context rollback, semantic/structural boundary checks, cache invalidation and failure propagation | Unwinding only; cannot undo external effects or recover from abort/OOM |
| LLVM | Real SSA/return lowering, static contiguous f32/f64 CPU kernels, shipped C runtime, explicit unsupported errors | Qualified subset only; raw 64-bit pointer ABI trusts caller allocations; no GPU runtime |
| ONNX | Standard binary ModelProto, equivalent protobuf text and JSON, exact dtypes, supported attributes and standard fused-node expansion | One function/block; checked operator subset; no custom/vendor fallback or implicit type conversion |
| OpenQASM | Experimental gate formatting and SSA wire tracking | Generic/control-flow wrappers fail; no QPU execution or full external qualification |
| ONNX import | Static FP32 protobuf-JSON subset: MatMul/Add/Relu | No binary importer, initializers or arbitrary graphs |
| PyTorch/QASM import | Explicit errors | Not implemented |
| Quantum simulation | Ideal CPU state-vector reference simulator, at most 20 qubits; H/X/Z/RZ/CX IR gates | No noisy-state evolution, measurement sampling or QPU execution |
| Analysis | Checked arithmetic, unknown-estimate warnings, total storage and last-use live-value memory model | Static formulas; not measured hardware/allocator peaks |
| Prediction | Partial-estimate opt-in via --allow-incomplete | Accuracy on hardware is not qualified |
| Noise channels | Trace-preserving Kraus validation and operator-derived fidelity; depolarizing rho -> (1-p)rho + pI/d for 1..=4 qubits | Explicit matrices scale exponentially; other noise/composed scalar estimates are heuristic |
| Native lowering | Supported sequences must use the selected provider basis; otherwise the pass fails before mutation | IBM subset tested; no universal IonQ/Rigetti/Quantinuum lowering |
| Hybrid contracts | Documented tensor/qubit arities and result types | IR representation only; no VQE/QAOA/gradient or transfer runtime |
| CLI budgets | `optimise` checks static FLOP/memory/time/fidelity/depth limits before writing output | Incomplete estimates and opaque hybrid execution fail; time profiles are A100/H100 models |
| Documentation | Complete IR/configuration fixtures and selected Rust API examples run in CI; rendered book links checked | Fragments and future APIs are not universal execution coverage |
| Rebuilds | Tracked Cargo.lock, locked MSRV/stable tests, distributable archive checks and CI-gated publication | Registry upload and final platform CI must succeed for each release |

## Verification entry points

```sh
cargo build --workspace --locked
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo +1.80.1 test --workspace --locked
bash examples/validate_all.sh
python -m pip install -r tests/backend-requirements.txt
python scripts/validate_backends.py
cargo build --locked -p lift-cli -p lift-codegen
python3 scripts/validate_documentation.py
cargo package --workspace --exclude lift-tests --exclude lift-demo --locked
python3 scripts/validate_release.py --check-archives
```

The workspace contains 618 tests. The example script performs 85 smoke and
capability-boundary checks. Independent LLVM/ONNX execution tests compare
unoptimized and optimized MLPs, primitives and supported convolutions against
NumPy, and run the official ONNX checker on binary/text/JSON encodings.

The operation catalog (110 tensor, 48 quantum and 21 hybrid names) describes
representable operations. It is not a count of executable kernels or fully
verified operator implementations. The 13 optimization passes likewise have
different coverage; a structural success alone cannot prove semantic equivalence.

## Industrial status

The checked subset is suitable for controlled integration and further workload
qualification. The complete framework remains experimental. General control
flow, every catalog operation/pass, tuned GPU execution, QPU integrations,
coverage-guided fuzzing, multi-tenant isolation and sustained production SLOs
are not qualified. Use the explicit subset and its calling contract; validate
real workloads before relying on latency, memory or hardware-cost estimates.

Quantum and documentation follow-up evidence: [QUANTUM-STABILIZATION.md](QUANTUM-STABILIZATION.md).

The current candidate and deployment qualification gaps are tracked in
[RELEASE-0.5.0.md](RELEASE-0.5.0.md). Successful tests alone do not establish
production support for workloads outside the execution contract.

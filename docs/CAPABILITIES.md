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
| Quantum resources | Duplicate-consumption and function-owned qubit leakage checks | General branch-sensitive quantum control flow remains unsupported |
| Managed transformations | Full-context rollback, semantic/structural boundary checks, cache invalidation and failure propagation | Unwinding only; cannot undo external effects or recover from abort/OOM |
| LLVM | Real SSA/return lowering, static contiguous f32/f64 CPU kernels, shipped C runtime, explicit unsupported errors | Qualified subset only; raw 64-bit pointer ABI trusts caller allocations; no GPU runtime |
| ONNX | Standard binary ModelProto, equivalent protobuf text and JSON, exact dtypes, supported attributes and standard fused-node expansion | One function/block; checked operator subset; no custom/vendor fallback or implicit type conversion |
| OpenQASM | Experimental gate formatting and SSA wire tracking | Generic/control-flow wrappers fail; no QPU execution or full external qualification |
| ONNX import | Static FP32 protobuf-JSON subset: MatMul/Add/Relu | No binary importer, initializers or arbitrary graphs |
| PyTorch/QASM import | Explicit errors | Not implemented |
| Quantum simulation | Ideal CPU state-vector reference simulator, at most 20 qubits | Limited supported gates/functions; no claim of quantum hardware advantage |
| Analysis | Checked arithmetic, unknown-estimate warnings, total storage and last-use live-value memory model | Static formulas; not measured hardware/allocator peaks |
| Prediction | Partial-estimate opt-in via --allow-incomplete | Accuracy on hardware is not qualified |
| Rebuilds | Tracked Cargo.lock and --locked CI, Rust 1.80.1 and stable tests | A new release still requires versioned packaging and release checks |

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
```

The workspace contains 601 tests. The example script performs 84 smoke and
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

# Premortem follow-up: supported execution boundaries

The initial findings are in [STABILITY-AUDIT.md](STABILITY-AUDIT.md). This follow-up
fixes demonstrated safety/correctness failures and qualifies a deliberately
limited tensor export subset. It does not certify the entire operation catalog,
an untrusted multi-tenant compilation service or arbitrary hardware workloads.

## What is fixed

| Initial finding | Current behavior |
| --- | --- |
| LLVM uses function arguments instead of actual SSA producers and returns a generic call | Each operand is mapped to its real argument/result buffer; return copies the actual returned SSA value, including an argument or an earlier result. The supplied C runtime links and executes. |
| ONNX export changes element types, drops attributes and emits text as `.onnx` | A single checked model generates standard binary ModelProto, protobuf text and JSON. Exact UINT8/FP8/INT4 types, convolution stride/pad/dilation and softmax axis are preserved. Unsupported semantics cause an error before writing output. |
| Vendor fused mappings lose activation semantics | Supported fused matmul/bias/ReLU operations expand into ordinary MatMul/Add/Relu primitives. Other fused contracts remain explicit errors. |
| Incomplete graph validation | Invalid interner handles fail before dereferencing; sibling-block captures fail; nested captures must come from a lexically dominating definition. Function-owned qubits must be consumed or returned. More arithmetic, activation and convolution result contracts are checked. |
| Malformed input can recurse without bounds | Attribute nesting is limited to 64 levels; CLI source input is capped at 64 MiB. A deterministic 2,048-input malformed-source corpus runs in the Rust suite. |
| IR text/generation loses semantics | Unsigned dtype tokenization, explicit tensor types, code-generator operation attributes, round-trip float precision and string escaping are corrected. ResNet generation now supplies its required padding. |
| Report calls total storage “peak” and silently omits estimates | `total_tensor_storage_bytes` is separate from a last-use live-tensor model; `estimates_complete` and warnings expose unknown/overflowing estimates. `predict` refuses partial analysis unless `--allow-incomplete` is supplied. |
| Dependency and platform qualification absent | Cargo.lock is tracked, in Cargo v3 format, with Rust 1.80-compatible dependencies; CI uses `--locked` and tests stable Linux/Windows/macOS and Rust 1.80.1 on Linux. |

## Executable LLVM CPU contract

- One module, one or more functions, one block and one tensor return per function.
- Static positive dimensions; contiguous f32/f64 tensors; 64-bit host ABI.
- Rank-two MatMul; Add/Sub/Mul/Div with equal shapes or a last-axis RHS vector;
  Neg/ReLU/Sigmoid/Tanh/SiLU and last-axis Softmax; supported fused
  matmul/bias/ReLU expands to those primitives.
- Attributes without implemented lowering are errors. GPU kernels, unknown
  operations, integer/low-precision kernels, general broadcasting, multi-block
  control flow and multiple return values are not silently approximated.
- ABI: `int32_t forward(const void *arg0, ..., void *output)`. Return 0 means
  success; 1 means allocation failure. Caller supplies correctly sized, aligned,
  contiguous inputs/output; output must not overlap inputs. Buffer lengths are
  static in the IR; this raw C ABI cannot validate actual caller allocations.
- An arena holds intermediate buffers and is released before return. The caller
  owns inputs and output. The arena currently reserves all produced tensor
  buffers, so its actual allocation can exceed the analytical live-tensor model.

```sh
cargo build --locked -p lift-cli
target/debug/lift export examples/tensor_mlp.lif --backend llvm --output /tmp/model.ll
clang /tmp/model.ll crates/lift-export/runtime/cpu_runtime.c caller.c -lm -o /tmp/model
```

The C caller must declare the exported function with one pointer per IR input
followed by the output pointer and check the return status. This is a reference
CPU implementation, not a tuned BLAS/GPU backend.

## ONNX contract

- Exactly one module, function and block, with tensor inputs and at least one
  output. Multiple functions, nested regions and detached graph contents fail.
- Opset 21 and IR version 10. Binary, JSON and text represent the same model.
- MatMul, Add/Sub/Mul/Div, Neg/ReLU/Sigmoid/Tanh, SiLU (Sigmoid + Mul), Softmax,
  and Conv2D with scalar symmetric stride/padding/dilation and groups=1.
- Computational operators are qualified for static-shape f32/f64. Identity graphs preserve
  exact representable dtypes, including UINT8, FP8 and INT4. INT2 has no supported
  ONNX type and is rejected. FP8 preservation does not imply runtime kernel support.
- Noncontiguous/NHWC/strided layouts, product dimensions, unknown attributes,
  custom/vendor operators, initializers/constants and other operations are errors.

```sh
target/debug/lift export examples/tensor_mlp.lif --backend onnx --output /tmp/model.onnx
target/debug/lift export examples/tensor_mlp.lif --backend onnx --format text --output /tmp/model.pbtxt
target/debug/lift export examples/tensor_mlp.lif --backend onnx --format json --output /tmp/model.json
```

## Verification evidence

Local Linux checks use stable Rust 1.99.1 and Rust 1.80.1, with the tracked lock:

```sh
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo +1.80.1 test --workspace --locked
bash examples/validate_all.sh
python -m pip install -r tests/backend-requirements.txt
LIFT_BIN=target/debug/lift python scripts/validate_backends.py
```

The Rust suite has 618 passing tests. The updated example script has 85 checks,
including explicit rejection of unsupported exports and partial predictions.
This replaces the previous script's assumption that every model is exportable
to every backend.

The independent backend suite has 14 test methods, including 40 primitive/dtype
subcases. It uses ONNX 1.23.2, ONNX Runtime 1.32.0, NumPy 2.5.5 and Clang. It
checks all three ONNX encodings with the official checker, runs models in ONNX
Runtime, compiles/links LLVM with the shipped runtime, and compares to NumPy.
Coverage includes two-layer SSA dependencies, an unused final operation, an
actually returned input, convolution attributes, exact dtype metadata, and
optimized/unoptimized MLPs. Each compiled LLVM case is invoked 100 times.
An injected allocation failure returns status 1 while preserving caller output.
Additional generated randomized inputs exercise all qualified elementwise
operations in f32/f64. This is targeted differential coverage, not a proof for
every model or every experimental pass.

The [nine follow-up stress runs](benchmarks/ir-stress-followup-2026-12-14.csv)
use the initial workload and machine. At 100k operations, elapsed process time
was 2.66–3.00 s, about 796 MiB peak RSS. Median parse/verify/three-pass/round-trip
times were 895.291/168.540/611.707/1192.234 ms. Background load makes comparisons
noisy; no throughput improvement is claimed.

A single process repeated 10k-operation parse/verify/optimize/round-trip work
30 times in 6.20 seconds. [Retained RSS samples](benchmarks/ir-soak-followup-2026-12-14.csv)
rose from 83,832 KiB on the first iteration to 105,192 KiB after warmup and
105,352 KiB on the last iteration (160 KiB additional retained memory after
iteration 2). This short observation does not establish absence of leaks or
replace an hours-long representative production soak test.

## Remaining qualification limits

General CFG dominance requires an explicit successor/branch model; unsupported
cross-block uses are currently refused. The generic library's structural check
does not establish all dialect semantics; register dialects and use managed
semantic checks. Only part of the tensor catalog has full type/shape contracts.
The raw C runtime ABI trusts caller buffers. LLVM scratch allocation is not
liveness-reusing or tuned for large production models. Predictions are static
models, not measured hardware latency or actual allocator peaks.

The full optimization catalog, provider-specific quantum exports, generic
OpenQASM definitions, PyTorch/QASM import, GPU/QPU execution, binary ONNX import,
multi-tenant isolation, coverage-guided fuzzing and long-duration concurrency
qualification remain outside this tested subset. QASM wrappers and provider gates without supported definitions fail explicitly.
The standard-gate subset includes stdgates.inc and selected outputs are parsed
with openqasm3 1.0.2; this is syntax qualification, not provider execution.
The next production decision needs actual workloads, caller integration, resource
budgets and service SLOs. No release or unrestricted industrial-readiness claim
is made by these fixes.

Further quantum contracts, channels, budget and documentation corrections are
recorded in [QUANTUM-STABILIZATION.md](QUANTUM-STABILIZATION.md).

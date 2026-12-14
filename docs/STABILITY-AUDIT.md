# Stability audit and industrial readiness

This document records the **initial premortem** and its initial stabilization.
Subsequent fixes, executable backend tests and the current supported boundaries
are tracked in [PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md). The remaining-blocker
table below is the historical finding list, not an assertion that every defect
is still present in the current tree.

Assessment date: 2026-12-14. Baseline: local `lift-fixes` commit `65f9415`
(workspace version 0.4.8), plus the stabilization changes accompanying this
document. The baseline includes twelve commits beyond the common ancestor
`ed293db23a4308694622410d15802b16d9f06ef9`. The pull request also preserves
the README change from `main` at `17d3fe8c1f7e823b432e0b9994b1e6b2bc100e8e`.
This assessment is not a qualification of a published release.

## Decision

**Not qualified for unrestricted industrial or intensive production use.**
The project is usable as experimental IR infrastructure for controlled,
single-block workloads with known dialects. The fixes below improve failure
isolation and correctness for tested paths. They do not establish correctness
for every declared operation, every optimization, or every backend.

Acceptance criteria for this stabilization were: build the full workspace;
preserve the context when construction/transformation fails; reject malformed
IR at CLI boundaries; retain unknown side effects; preserve routed quantum
states and return placement; avoid demonstrated arithmetic panics; run the
existing checks; and compare the same large-graph workload before and after.

## Reproduced defects and changes

| Failure scenario | Consequence before stabilization | Change and evidence |
| --- | --- | --- |
| Load the workspace | Duplicate `lift-quantum` dependency prevents Cargo from reading manifests; after removing it, the demo lacks `serde` | Manifest repaired, missing dependency added; full workspace builds and tests |
| Frontend encounters an undefined SSA name after starting a module | A failed build leaves partial IR in the supplied context | Complete context restored on builder errors; regression compares existing IR and verifies it |
| Result names or operand type annotations disagree with the operation signature | Names can be silently dropped and annotations ignored | Builder rejects count/type mismatches |
| Function lacks a terminator, or API inserts an operation after return | Structural verification accepts an invalid function boundary | Entry arguments, terminators, return types and SSA back-references checked |
| A pass deletes/rewrites IR and reports failure, panics, or leaves invalid SSA | Count-only snapshots cannot undo mutations; the pipeline can continue | Managed passes retain a full context, verify before/after, restore on failure and stop; regression covers destructive failures and panic |
| DCE sees an unused result of an unknown custom operation | Side effects may be deleted | Only an explicit pure-operation whitelist is removable |
| Fold `i64::MAX + 1` | Debug panic or release wrap | Checked, type-aware folding; unsupported folds remain unchanged |
| Route a distant two-qubit gate | Inserted swaps can violate SSA/linearity and placement contracts | Use declared current SSA wires; reverse routing swaps; structural and numerical regression on a four-wire, multi-gate circuit |
| Fuse attributed convolution/normalization/activation | Producer attributes and optional running statistics can be lost | Skip chains whose semantics cannot be represented by the fused operation |
| Analyze huge dimensions or malformed convolution ranks | Integer overflow or out-of-bounds panic; unknown sizes can be omitted silently | Checked products/sums, guarded indexing and spatial formulas; unknown estimates emit warnings, aggregate overflow saturates with a warning |
| Feed NaN/infinity into a reference-simulator rotation | State amplitudes become non-finite | Reject before modifying the state |
| Analyze/print/export an invalid function through the CLI | Some commands bypass verification; failed optimization can still report success | Common validation, nonzero failure status and no output write after failure; diagnostics go to stderr so JSON stdout remains usable |

Pass rollback catches unwinding panics. It cannot recover from process abort,
stack exhaustion, out-of-memory termination or side effects performed outside
the context by a pass. Registered dialect objects are shared by context clones
and must not use interior mutations as transactional IR state.

## Verification

Run from the repository root with Rust 1.99.1 on Linux x86_64:

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test --workspace
bash examples/validate_all.sh
cargo run --bin lift-hybrid-classifier -- --samples 40 --epochs 2
```

The final checked tree passes formatting, Clippy with warnings denied, the
workspace suite, and all 105 existing example-script checks. The workspace
contains 592 passing tests including 22 added regression tests. The example
script mostly checks exit status: its export successes do **not** prove model
execution or semantic interoperability. The classifier smoke run uses synthetic
data and is not a real-world ML or hardware benchmark.

Numerical routing validation evaluates all 16 computational-basis preparations
after Hadamard and distinct phase rotations. It compares complex amplitudes
before/after a two-CX circuit with a spectator gate at tolerance `1e-12`, checks
physical adjacency and checks returned wire order. This is focused coverage,
not a proof for every supported gate or topology.

## Large-graph measurements

Workload: sequential `tensor.relu` chain, each tensor `1x16xf32`; parse/build,
structural verification, canonicalize/CSE/DCE through the pass manager, then
print/reparse/verify. Assert operation count and structural correctness.
No tensor values are executed. Three fresh processes per size and version,
45-second timeout each. Release builds, same Rust toolchain and Intel
Core i7-9850H machine. Baseline only receives the manifest/dependency repairs
needed to compile and the identical workload harness. Local results are noisy;
these are capacity observations, not throughput guarantees.

The [raw measurements](benchmarks/ir-stress-2026-12-14.csv) contain all 18
process runs, including the slower third stabilized run at 100,000 operations.

Median phase durations, milliseconds:

| Version | Operations | Parse/build | Verify | Three passes | Print/reparse/verify |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1,000 | 8.675 | 0.674 | 0.634 | 7.995 |
| Stabilized | 1,000 | 7.892 | 0.780 | 2.630 | 8.349 |
| Baseline | 10,000 | 80.817 | 10.607 | 6.624 | 89.690 |
| Stabilized | 10,000 | 81.137 | 11.944 | 27.418 | 91.678 |
| Baseline | 100,000 | 798.976 | 120.753 | 136.088 | 989.122 |
| Stabilized | 100,000 | 828.412 | 131.560 | 470.883 | 1,046.924 |

At 100,000 operations, complete process time ranged from 2.06–2.10 s before
and 2.50–3.52 s after stabilization. Peak resident memory was about 815,140 KiB
(796 MiB) for both versions in this workload. Complete snapshots and repeated
verification increase pass time, about 3.46x for the median three-pass phase
at 100,000 operations. Correctness protection has an explicit cost; faster
transactional mutation would need separate design and benchmarks.

Reproduce:

```sh
cargo build --release -p lift-tests --example ir_stress
/usr/bin/time -f 'elapsed_s=%e peak_rss_kib=%M' \
  timeout 45 target/release/examples/ir_stress 100000
```

The harness permits up to one million operations, but this audit only ran up
to 100,000. It does not qualify parallel compilation, long-running services,
branch-heavy graphs, GPU execution, or QPU jobs.

## Premortem: remaining production blockers

| Priority | Plausible production failure | Evidence or limitation | Required release gate |
| --- | --- | --- | --- |
| P0 | Exported LLVM computes a different graph or cannot execute | `lift-export/src/llvm.rs` gathers `%arg0`/`%arg1` rather than actual SSA producers, treats return as a generic runtime call, and has no supplied tensor runtime | Implement real SSA lowering, return handling and runtime; compile/link/execute representative models against an independent reference |
| P0 | ONNX consumer rejects output or silently computes different semantics | Export is protobuf text/JSON, not binary `.onnx`; dtype mappings include UINT8→INT8 and FP8→FP16; fused mappings and producer attributes are incomplete | Exact dtype/attribute lowering, explicit unsupported-operation errors, ONNX checker and ONNX Runtime numerical comparisons. Python `onnx` was unavailable here, so external checker/runtime validation was not performed |
| P0 | An invalid graph passes verification | Complete cross-block dominance is explicitly unsupported; quantum lifetime/leak checking is incomplete; tensor type/shape checks cover only part of the operation catalog | Define the supported IR subset, validate each operation's type/shape/effect contract, and add adversarial CFG/lifetime tests before accepting general graphs |
| P1 | A pass changes valid program meaning while structural checks still pass | Arity/SSA checks cannot prove numerical equivalence; only selected optimizations have focused semantic tests | Differential execution for every enabled pass, randomized supported inputs, provider/topology coverage and regression corpus |
| P1 | Malformed input exhausts the service | No completed fuzz campaign, parser nesting/input limits or long-duration resource qualification | Bound input size/depth, fuzz parsers/verifiers/exporters, isolate compilation workers, enforce resource/time limits and run a soak test |
| P1 | Capacity or hardware decisions rely on inaccurate predictions | FLOP/traffic formulas are estimates; `peak_memory_bytes` sums tensor storage rather than modeling live allocation; unsupported/dynamic estimates remain partial | Define model accuracy bounds, expose completeness to consumers, validate against real traces and implement liveness-aware memory estimates |
| P1 | Rebuild/release behaves differently on another machine | Root Cargo.lock is ignored; declared Rust 1.80 support and non-Linux targets were not verified in this audit; published and local histories differ | Pin release dependency resolution, test MSRV/target matrix and publish a clearly identified candidate only after qualification |
| P1 | Intensive workloads exceed latency or memory budgets | 100k-operation synthetic workload uses ~796 MiB; transactional safety adds latency; no production SLO was supplied | Establish graph distributions, concurrency and SLOs; benchmark representative workloads and repeated jobs with leak monitoring |

CLI diagnostics identify LLVM and ONNX exports as experimental. The generic
library verifier deliberately permits unknown dialects structurally; consumers
must register and enforce their dialect semantics. The CLI rejects unregistered
dialects. Direct `Pass::run` callers do not receive the pass manager's general
rollback guarantees (routing additionally protects its own failure path).

Recommended next milestone: qualify a narrow, explicitly documented tensor and
quantum subset with executable reference semantics and one externally validated
backend. Treat successful completion of these gates as the condition for an
industrial release, rather than increasing the version number alone.

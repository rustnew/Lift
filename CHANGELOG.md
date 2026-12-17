# Changelog

All notable changes to LIFT are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- Use a light presentation with vivid blue, coral and green accents; keep the
  documentation light even when the device prefers a dark theme.
- Version presentation asset URLs by their content so new styles and scripts
  replace previously cached versions after a deployment.
- Keep the entire public site in English and redirect retired language URLs.
- Preserve the root-level documentation URLs used by older search results.
- Replace the README-only Pages entry point with an English project
  presentation, an illustrated IR model, checked examples and a sourced design
  rationale explaining the motivation, alternatives and implementation tradeoffs.
- Keep the documentation chapters and old README section links accessible;
  verify responsive layout and interactions in Chromium before Pages publication.
- Repair documentation edit links to point to repository sources and remove the
  obsolete release-candidate label from the book navigation.
- Verify the live GitHub Pages home page, chapters and assets against the
  deployed build after every deployment; reject missing or stale content.
- Create the GitHub Release after confirming all 13 registry versions, including
  when uploads already completed, so the repository release badge stays current.
- Update installation instructions and release records to reflect the verified
  0.5.0 publication and successful documentation deployment.

## [0.5.0] — 2026-12-16

This release integrates the IR/backend and quantum/documentation stabilization
work since 0.4.8. LIFT remains experimental within the documented execution
subset; it does not qualify the complete operation catalog or GPU/QPU execution.

### Compatibility and migration
- New public analysis fields and stricter verifier/export contracts warrant a
  minor version bump before 1.0. Use `AnalysisReport::default()` with field
  updates when constructing reports; review `estimates_complete` and warnings.
- ONNX file output is binary ModelProto; select `--format text` or `--format json`
  explicitly for readable output. Unsupported semantics now return errors.
- LLVM exports use the documented status-returning C ABI and require the shipped
  `lift-export/runtime/cpu_runtime.c` runtime.
- Partial CLI predictions require `--allow-incomplete`; optimization with a
  configured budget rejects unsupported/incomplete estimates before writing.

### Fixed — quantum contracts and release preparation
- Validate quantum/hybrid operand and result contracts, preserve multiwire model
  results, normalize depolarizing channels, and compute channel fidelity/depth.
- Enforce configuration values and static optimization budgets; reject
  unsupported provider lowering and QASM semantics explicitly.
- Add RZ to ideal IR simulation and independently parse the standard QASM subset.
- Repair and execute complete documentation examples, compare documented CLI output, build rustdoc without warnings and check rendered book links.
- Correct executable names, binary ONNX examples and obsolete demo/security claims; document the production qualification gate.
- Validate all 13 packaged crates and their bundled runtime/license before
  publication; require the complete CI suite before Trusted Publishing.

### Fixed — premortem follow-up
- Replace placeholder LLVM emission with SSA-correct CPU lowering, real return handling, bounded-size arena allocation and a shipped f32/f64 runtime.
- Emit checked binary ONNX ModelProto, text and JSON from one model; preserve unsigned/FP8/INT4 types, SiLU expansion, convolution attributes and softmax axis. Reject unsupported semantics explicitly.
- Lower supported fused matmul/bias/ReLU nodes to standard primitives for both backends.
- Reject forged interner handles, non-dominating cross-block captures, excessive attribute nesting, negative/missing tensor dimensions/types and leaked qubits in function IR.
- Preserve unsigned types, operation attributes and full floating-point precision through IR generation and text round trips.
- Separate total tensor storage from last-use live-memory estimates and expose incomplete analysis. Require explicit CLI opt-in for partial predictions.
- Track Cargo.lock with Rust 1.80-compatible dependency resolution; add MSRV and Linux/Windows/macOS CI plus independent backend execution checks.
- Add numerical reference comparisons, deterministic malformed-source coverage, repeated-load measurements and explicit exporter refusal tests.

### Fixed — stabilization audit
- Repair the demo workspace manifest, missing serialization dependency, formatting and lint failures.
- Make frontend construction transactional and reject mismatched SSA result counts and operand type annotations.
- Validate function entry/return boundaries, terminator placement and SSA ownership back-references.
- Restore the complete IR and clear analyses on failed or panicking managed passes; stop the pipeline and reject invalid pass results.
- Verify CLI inputs before analysis, optimization and export; return a failure status without writing output after a failed pass. Keep diagnostics on stderr.
- Preserve operations with unknown effects during DCE and skip constant folds that overflow or require unsupported rounding semantics.
- Route quantum gates using declared SSA wires and restore logical output placement. Reject missing routing resources without modifying the context.
- Preserve parameterized tensor chains and batch-normalization statistics when a fused representation cannot carry them.
- Check shape/FLOP/memory arithmetic, reject invalid spatial parameters, and warn about incomplete or overflowing estimates.
- Reject non-finite quantum rotations without changing the state.

### Added
- Adversarial IR and CLI regression tests, a reproducible large-graph workload,
  and an [industrial readiness audit](docs/STABILITY-AUDIT.md).

### Remaining work after v0.5.0
- Broader state-vector IR gate coverage and measurement sampling (current CPU limit: 20 qubits)
- Tensor interpreter (numpy-like execution of tensor ops)
- GPU LLVM lowering with cuBLAS/cuDNN runtime calls
- Binary ONNX, PyTorch FX and OpenQASM 3 import (static FP32 ONNX JSON subset exists)
- SABRE-style dynamic qubit re-placement

### Planned (v0.6)
- True automatic differentiation (backward graph construction)
- PyO3 Python bindings
- Multi-file support (`include` / linking)
- v1.0 release — full pipeline, benchmarks, arXiv paper

## [0.4.8] — 2026-08-26

### Fixed
- **`gate-cancellation`** falsely cancelled a 2-qubit gate pair sharing only
  one wire (e.g. `CX(q0,q1)` then `CX(q0,q2)`), and rewired only wire 0 on
  cancellation, leaving a dangling reference to a deleted value on any other
  wire. Cancellation now requires every wire to match and rewires all of them.
- **`noise-aware-schedule`** unconditionally hoisted every non-quantum op
  (including `core.return`) before all quantum ops when reordering, discarding
  program order — dormant today since nothing yet writes differing
  `gate_time_us`, but would corrupt any circuit ending in a return the moment
  it does. Now preserves every non-quantum op's original position.
- **`dce`** did not protect `core.call` (a recognised, side-effecting core op)
  from removal when its result was unused.
- **`gate-decomposition`**: `ibm_kyoto` provider metadata folded into
  `IbmEagle` instead of `IbmKyoto`.
- **Tensor shape/FLOP inference** (`infer_output_shape`/`compute_flops`/
  `compute_memory_bytes`, now taking an optional attrs argument):
  - Conv1D/2D/3D and `DilatedConv2D` ignored stride/padding/dilation entirely
    (always `in - kernel + 1`), so `DilatedConv2D` behaved exactly like a
    plain Conv2D. Now read `stride`/`padding`/`dilation` attrs, with
    `DilatedConv2D` defaulting dilation to 2 so it differs from Conv2D even
    unconfigured.
  - `MaxPool2D`/`AvgPool2D` returned the input shape unchanged instead of
    reducing spatial dimensions when given a kernel-shaped second input.
  - `compute_memory_bytes` only counted the output's bytes for
    `MatMul`/`SparseMatMul`; every other op (Conv*, activations, norms, ...)
    silently omitted the output from the memory-traffic total (understating
    real traffic by ~46% for a typical Conv2D).
- **ONNX export**: `tensor.silu` exported as a bare `Sigmoid` node — computing
  `sigmoid(x)` instead of `SiLU(x) = x*sigmoid(x)`, wrong at every input, not
  an approximation. Now expands to `Sigmoid` + `Mul`.
- **QASM export**: `MCX`/`MCZ` hardcoded exactly 3 qubits, silently dropping
  every control qubit past the third. Now emits every input qubit.
- **Importers** (QASM/ONNX/PyTorch FX): validated only top-level structure,
  then returned `Ok(())` with an empty module — silently discarding every
  gate/node, so a caller checking only the `Result` would believe the
  import succeeded. Now return an explicit error, since none of the three
  perform real translation yet (tracked under Planned v0.5 above).
- **Verifier**: `verify_ssa` only checked that a used value was defined
  *somewhere* in the context, with no ordering, so a use-before-def within a
  block passed verification. Added a dominance check scoped to each block's
  own program order.
- Also independently re-verified that the #1 and #2 GitHub issue fixes
  (round-trip parsing, QASM qubit-index-from-operands) still hold, with no
  further changes needed there.

## [0.4.7] — 2026-08-26

### Changed
- Rewrote README.md for length and clarity (507 → 261 lines): merged two
  redundant intro paragraphs and two overlapping crate tables into one each,
  dropped a full ONNX op-mapping table that already lives in
  docs/LIFT_Guide.md and docs/LIFT_Manual.md, and cut a 12-line wall of
  near-identical CLI invocations down to the essentials. Every command and
  code sample that survived was re-tested against the current release, not
  just reviewed.

## [0.4.6] — 2026-08-25

### Fixed
- **`cargo install lift-cli` now installs a binary named `lift`**, not
  `lift-cli`. Every piece of documentation (README, the book, this
  changelog) has always shown `lift verify ...` — but the package had no
  `[[bin]] name` override, so Cargo defaulted the binary to the package
  name. Added `[[bin]] name = "lift"` to `crates/lift-cli/Cargo.toml`.
  `examples/validate_all.sh` hardcoded `cargo run --bin lift-cli --`, which
  broke under the rename; fixed to `--bin lift`.

## [0.4.5] — 2026-08-25

### Fixed
- **Printer/parser round trip** — `optimise --output out.lif` produced a
  `.lif` file the parser could not read back (the printer emitted disconnected
  signature names plus a `^bb0(...):` block label with no grammar rule for
  it). The signature now prints the entry block's real argument names, and
  the redundant block header is no longer emitted.
- **QASM export qubit indexing** — gates were numbered from a running counter
  instead of their actual operand, so any two gates in a row could land on
  different qubits and `CX`'s control/target could come out swapped. Qubit
  indices are now resolved by walking each operand's SSA def chain back to
  its owning qubit. Also fixed gate export order (was iterating the ops
  slotmap, which drifts once a pass frees a slot and a later pass reuses it;
  now walks `block.ops` in program order) and per-function qubit counting
  (was summing qubit-typed block args across every function in the module).
- **`gate-decomposition` no longer doubles the transformation** — the pass
  built a native decomposition chain but left the original gate in the block,
  still wired to produce its own result, so e.g. decomposing `T` silently
  produced `Rz(pi/4)` *followed by* the still-present `T` (i.e. `S`, not
  `T`'s actual decomposition). The original gate's results are now redirected
  to the decomposition chain's output and the original op is removed.
- **RX decomposition sign error** — the first `Rz` in the native `RX(theta)`
  sequence had the wrong sign, so `RX(0)` compiled to `Z` instead of the
  identity, for every angle. Contributed by @cleitonaugusto (#4), verified
  independently against the closed-form `RX(theta)` matrix at 8 angles.
- CLI `--version` was hardcoded to `"0.3.0"` from an earlier release; now
  reads the real crate version via `CARGO_PKG_VERSION`.

### Added
- `predict --energy [--num-gpus N]` — energy (J/kWh) and CO2 estimates,
  wiring the existing `EnergyModel` into the CLI.
- `predict --quantum <hardware> [--precision P]` — quantum fidelity, shot
  count, and execution-time prediction (`superconducting`, `trapped_ion`,
  `neutral_atom`), wiring the existing `predict_quantum` into the CLI.
- `CODE_OF_CONDUCT.md`, `SECURITY.md`, and an issue-template chooser
  (`.github/ISSUE_TEMPLATE/config.yml`). Private vulnerability reporting is
  now enabled on the repository so `SECURITY.md`'s instructions work.

### Changed
- Removed 25 declared-but-unused dependencies across the workspace (found
  with `cargo-machete`, each verified by hand before removal).
- Eliminated needless `Vec` collects and redundant clones on `lift-opt`'s
  hot paths (flash-attention, quantisation-pass, real-routing).
- `lift-test/` (root) moved to `crates/lift-demo/` — it was the only
  workspace member outside `crates/`, and its name was one character from
  the unrelated `crates/lift-tests` integration-test crate.
- Consolidated secondary docs (`CAPABILITIES.md`, `DIALECTS.md`,
  `LIFT_design.md`, `LIFT_Guide.md`, `LIFT_Manual.md`, `PUBLISHING.md`,
  `STRATEGY.md`) into `docs/`; `README.md`, `LICENSE`, `CHANGELOG.md`, and
  `CONTRIBUTING.md` stay at the root.
- Translated `docs/CAPABILITIES.md` from French to English (it was the last
  fully-French document in the project) and corrected several claims that had
  gone stale since it was written, including two caught by this release's own
  fixes (QASM qubit indexing, gate-decomposition).

## [0.4.4] — 2026-08-05

### Changed
- **Automated releases via crates.io Trusted Publishing (OIDC)** — no API
  token needed. All 13 crates configured with `rustnew/Lift` workflow
  `publish.yml`; pushing a `v*` tag publishes every crate in dependency order
  from CI (`.github/workflows/publish.yml`).
- Version bump 0.4.3 → 0.4.4 across workspace and docs.

## [0.4.3] — 2026-08-05

### Changed
- Optimised crate descriptions for discoverability: every description now
  leads with "LIFT compiler", so the crates surface in crates.io searches for
  "compiler", "compiler framework", "quantum compiler", and "AI compiler".
- All 13 crates republished to crates.io at v0.4.3.

## [0.4.2] — 2026-08-05

### Fixed
- **LICENSE now ships in every published crate package** (was missing from
  crates.io tarballs because Cargo only auto-includes LICENSE files located in
  each package directory, not the workspace root).
- **Repository field corrected to `rustnew/Lift`** in all published manifests
  (the GitHub rename from `Litf-IR` had not been propagated to crates.io).
- Docs version references bumped to 0.4.2.

### Changed
- All 13 crates republished to crates.io at v0.4.2.

## [0.4.1] — 2026-08-05

### Fixed
- Corrected op/gate counts in docs (110 tensor ops, 48 quantum gates, 21 hybrid ops).
- README examples now compile against the real API (`GateDecomposition::new(Provider::IbmKyoto)`, `DataType` re-export from `model_builder`).
- Repository references updated to `rustnew/Lift` (renamed from `Litf-IR`).

### Changed
- Architecture diagrams moved to Mermaid (pipeline, dependency layers, roadmap).
- All 13 crates republished to crates.io at v0.4.1.

## [0.4.0] — 2026-08-05

### Added
- **Optimisation levels `O0`–`O3`** with explicit-pass override and per-pass enable/disable.
- **Semantic verification** (op arity vs dialect signatures).
- **13 optimisation passes** including generic tensor fusion, hardware-native gate
  decomposition, real qubit routing (SWAP + BFS), non-adjacent gate cancellation &
  rotation merging.
- All 13 crates published to crates.io (first full workspace release).

## [0.3.0] — 2026-04-30

### Added
- Tensor / quantum / hybrid dialects.
- Cost modelling (FLOPs, memory, energy/carbon).
- Performance prediction (roofline analysis).
- Export backends (LLVM IR, ONNX, OpenQASM 3.0).

## [0.2.1] — 2026-04-30

### Changed
- Stability tuning.

## [0.2.0] — 2026-03-31

### Added
- Initial public release of the LIFT compiler framework.
- SSA-based intermediate representation.
- Tensor, quantum, and hybrid dialects.
- Core compiler infrastructure (types, values, operations, blocks, regions, verifier).

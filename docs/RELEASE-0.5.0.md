# LIFT 0.5.0 release candidate

Prepared on 2026-12-16 from the stabilization implementation at
`46f89ad7d1ae13bb555755d477db82a96bd93f54` (PR #6), following merged PR #5.
Version 0.5.0 accounts for changed public analysis structures and stricter
export/verification contracts. See [CHANGELOG.md](../CHANGELOG.md) for migration.

## Acceptance criteria

- Workspace builds and tests pass on stable and Rust 1.80.1; rustfmt and Clippy pass.
- Example, independent backend and runnable documentation checks pass.
- Documentation book builds and rendered local links/anchors pass.
- All 13 distributable archives build with registry dependencies staged by Cargo;
  metadata, dependency order, README, license and the LLVM C runtime are checked.
- The final release revision passes CI on Linux, Windows and macOS before publishing.
- Registry publication succeeds for all 13 crates via Trusted Publishing.

## Publishing procedure

The existing CI at PR #6 passed all nine jobs on revision `46f89ad`. Main's last
CI failure was a cancelled macOS job; its LLVM/ONNX, Linux, Windows and MSRV jobs
passed. Pages failed at artifact lookup during deployment, separately from book rendering.

This candidate adds package verification to CI and makes the publishing job wait
for the entire CI suite. Pushes changing the workspace manifest or publication workflow on `main` can
start publication after CI. Manual dispatch supports `main` and the exact
version tag. The publishing job creates the matching tag with its own scoped
GitHub token, refuses to move existing tags, skips already present versions
and verifies all 13 registry versions before reporting success.

After merging the reviewed release candidate, the publication workflow checks
the final revision and creates `v0.5.0` for it. The `publish.yml` workflow uses the existing
per-crate Trusted Publishing configuration and publishes in dependency order.
Inspect its result and confirm each crate version before announcing the release.
Do not claim publication from successful local package checks alone.

## Scope

The framework remains experimental. CPU LLVM/ONNX execution is qualified only
for [the documented subset](PRODUCTION-SUBSET.md). Ideal quantum simulation and
static estimates do not qualify GPU/QPU execution or general hybrid training.

## Current verification and blockers

Local results on Linux x86_64, using the tracked lockfile:

| Check | Observed result |
| --- | --- |
| Workspace tests, Rust 1.99.1 stable | 618 passed |
| Workspace tests, Rust 1.80.1 | 618 passed |
| Build, rustfmt, Clippy with warnings denied | Passed |
| CLI installation | Installed `lift 0.5.0` from source into an isolated prefix; all 14 independent backend methods passed with that installed release binary |
| Example validation | 85 passed |
| Independent backend validation | 14 methods passed, including 40 primitive/dtype subcases |
| Documentation fixtures | 26 complete IR programs, 10 configurations, 32 CLI commands, 6 Rust examples and 5 output snapshots passed |
| API documentation | All workspace packages built with rustdoc warnings denied |
| mdBook 0.4.40 | Build and local file/anchor checks passed across 20 HTML pages |
| Distributable packages | All 13 compiled; metadata, dependency order, README, license and C runtime checked |
| Dependency advisory scan | No findings against the locally cached RustSec database dated 2026-12-04; live update and yanked-version checks unavailable |
| Synthetic CPU classifier | Documented 240-sample/45-epoch command completed and wrote JSON; held-out accuracy was 58.3%, not a production-quality model result |

Documentation corrections include the real `lift` executable name, binary ONNX
serialization, restricted native/QASM support, truthful generated model output,
current analysis values and the C runtime's security obligations. The legacy
medical/GPU/QPU claims in the demo README were replaced with its actual scope.
New checks compile the model-builder/export examples and compare documented CLI
and code-generator output with real isolated executions. Book staging now maps
README links to the rendered introduction page.

Publication blockers:

- The local shell cannot resolve `github.com` or `crates.io`. Registry upload
  cannot be attempted. The supplied registry credential was not tested or saved.
- The GitHub connector rejects merge/blob writes with HTTP 403. The owner
  merged PR #6 as `bd609fd`. Its exact signed commit is preserved in local
  history, and prepared `main` was successfully pushed as `3c94edb`. The
  release workflow update still needs its own remote checks and publication result.
- The connector exposes neither tag creation nor workflow dispatch.
- The last inspected Pages run uploaded its artifact successfully, then failed
  to find it during deployment. Local book rendering is verified; a successful
  live deployment still needs confirmation.

## Production qualification gate

Production readiness is a requested acceptance criterion, not an established
result of the current suite. Publication remains pending this qualification.
The deployment owner still needs to specify a representative model/circuit,
platform, concurrency and memory/latency/throughput limits. Run that workload
through the packaged normal entry point and its real caller/runtime, compare
numerical outputs with an independent reference, and qualify sustained load,
resource limits and failure recovery for that deployment.

Full-framework GPU/QPU execution, arbitrary hybrid training, general control
flow, every catalog operation and hostile multi-tenant isolation are absent or
unqualified. They require implementation and validation before being included
in a production support claim. The cached dependency advisory scan does not
replace an up-to-date scan before release.

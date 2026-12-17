# LIFT 0.5.0 release

Published on 2026-12-16 from
`14d487963c033087302a5579200096af2d266037`, tagged `v0.5.0`, after merging
the stabilization implementation in PR #6 and the release preparation.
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

The publishing job waits for the entire CI suite, including package verification.
Pushes changing the workspace manifest or publication workflow on `main` can
start publication after CI. Manual dispatch supports `main` and the exact
version tag. The publishing job creates the matching tag with its own scoped
GitHub token, refuses to move existing tags, skips already present versions
and verifies all 13 registry versions before creating the matching GitHub Release.

The `publish.yml` workflow uses per-crate Trusted Publishing and publishes in
dependency order. The GitHub Release step also runs when all packages already
exist, so an interrupted or previously omitted release step can be resumed.
It requires the existing tag and successful registry verification, preserves
existing releases and fails on GitHub authorization/network errors.

## Remote verification

Rechecked on 2026-12-17 through the GitHub API:

| Check | Observed result |
| --- | --- |
| [Publication run](https://github.com/rustnew/Lift/actions/runs/49776926084) | Passed all 10 validation jobs, then published all 13 crates and confirmed all registry versions at 0.5.0 |
| [Main CI](https://github.com/rustnew/Lift/actions/runs/49776926233) | Passed, including Linux/Windows/macOS, Rust 1.80.1, packages, LLVM/ONNX execution and documentation |
| [GitHub Pages](https://github.com/rustnew/Lift/actions/runs/49776926083) | Book build, rendered link checks, artifact upload and deployment all passed |
| Version tag | Remote `v0.5.0` points to the published revision `14d4879` |

The original publication workflow stopped after registry verification and did
not create a GitHub Release. GitHub's latest release therefore remained v0.4.7,
even though crates.io publication and Pages deployment had succeeded. Release
creation is now part of the final publication step.

## Scope

The framework remains experimental. CPU LLVM/ONNX execution is qualified only
for [the documented subset](PRODUCTION-SUBSET.md). Ideal quantum simulation and
static estimates do not qualify GPU/QPU execution or general hybrid training.

## Local preparation checks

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

The earlier local network and connector limitations did not prevent the
GitHub-hosted workflow from completing publication and Pages deployment.
The remote verification above supersedes those preparation-time blockers.

## Production qualification gate

Production readiness is a requested acceptance criterion, not an established
result of the current suite. The experimental release is published; production
qualification remains pending.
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

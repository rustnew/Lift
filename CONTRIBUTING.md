# Contributing to LIFT

Thanks for your interest in contributing to LIFT — a unified intermediate
representation for AI and quantum computing.

This guide covers the development workflow, project layout, and how to get
your changes reviewed and merged.

## Table of contents

- [Development setup](#development-setup)
- [Project layout](#project-layout)
- [Building and testing](#building-and-testing)
- [Code style](#code-style)
- [Validation](#validation)
- [Publishing](#publishing)
- [Commit conventions](#commit-conventions)
- [Opening a pull request](#opening-a-pull-request)

## Development setup

Requirements:

- **Rust** 1.80 or newer (see `rust-version` in `Cargo.toml`)
- **Cargo** (comes with Rust)

Clone and build:

```bash
git clone git@github.com:rustnew/Lift.git
cd Lift
cargo build --workspace --locked
```

## Project layout

LIFT is a Cargo workspace of 13 published crates, organised by dependency layer:

| Layer | Crates | Purpose |
|-------|--------|---------|
| L0 — Foundation | `lift-core`, `lift-config` | SSA IR, verifier; O0–O3 pipeline config |
| L1 — Dialects & Frontend | `lift-ast`, `lift-tensor`, `lift-quantum` | lexer/parser; AI ops; quantum gates & noise |
| L2 — Analysis & I/O | `lift-opt`, `lift-sim`, `lift-export`, `lift-import`, `lift-hybrid` | passes; cost model; backends; importers; fusion |
| L3 — Prediction | `lift-predict` | roofline / performance prediction |
| L4 — Tools | `lift-cli`, `lift-codegen` | CLI; programmatic model generation |

`lift-tests` (`publish = false`) holds the integration test suite. `lift-demo`
(`publish = false`) contains a synthetic CPU classifier and historical IR
integration fixtures. Its [README](crates/lift-demo/README.md) distinguishes the
runnable example from unsupported export paths.

## Building and testing

```bash
# Build the whole workspace
cargo build --workspace --locked

# Run all tests
cargo test --workspace --locked

# Build a single crate
cargo build --locked -p lift-core
```

## Code style

- Run `rustfmt` — CI enforces `cargo fmt --all --check`.
- Run `clippy` with warnings denied — CI enforces `cargo clippy --all-targets --locked -- -D warnings`.
- Keep changes minimal and focused on a single concern.

```bash
cargo fmt --all
cargo clippy --all-targets --locked -- -D warnings
```

## Validation

Before submitting, run the end-to-end validation script, which exercises the
full pipeline (`verify → analyse → optimise → predict → export`) across all
example models:

```bash
bash examples/validate_all.sh
```

This is also run in CI on every push to `main` and on pull requests.

Documentation CI builds the book, repairs edit links to their repository paths
and checks rendered files and anchors. After deployment, the Pages workflow
also fetches the public home page, chapters and assets and compares their
contents with that build. Missing files or stale content fail the workflow.

The presentation sources are in `book/site/`. The book introduction stays at
`introduction.html`, while `index.html` presents the project in English.
Previously shared chapter and retired language URLs redirect to English pages.
After building mdBook, run `python3 scripts/prepare_book.py
--finalize` and `python3 scripts/prepare_book.py --site`. The displayed release
version comes from `Cargo.toml`; the IR examples come from checked source files.
The browser checks cover English on desktop/mobile, keyboard tabs,
clipboard, documentation navigation and reading without JavaScript:

```bash
python -m pip install -r tests/site-requirements.txt
python -m playwright install --with-deps chromium
python scripts/validate_site.py
```

## Publishing

Releases are published to [crates.io](https://crates.io). The process:

1. Bump the version in `Cargo.toml` (`[workspace.package] version`) and update
   version references across `README.md` and the docs (`docs/LIFT_Guide.md`,
   `docs/LIFT_Manual.md`, `docs/LIFT_design.md`, `docs/DIALECTS.md`).
2. Update `CHANGELOG.md` and record scope, migration, verification and remaining
   blockers in the release record. A version number alone does not establish
   production readiness; qualify the intended workload against the backend contract.
3. Run the full checks, including the distributable archives:

   ```bash
   cargo build --workspace --locked
   cargo test --workspace --locked
   cargo fmt --all --check
   cargo clippy --all-targets --locked -- -D warnings
   cargo build --locked -p lift-cli -p lift-codegen
   python3 scripts/validate_documentation.py
   cargo package --workspace --exclude lift-tests --exclude lift-demo --locked
   python3 scripts/validate_release.py --tag v0.5.0 --check-archives
   ```

   Backend execution and rendered book checks run in CI as well. Commit and
   review the changes, then merge them to `main`. Changes to `Cargo.toml` or
   `.github/workflows/publish.yml` on `main` start the publishing workflow.

   The [`publish` workflow](.github/workflows/publish.yml) repeats the entire CI
   suite, selects only crates missing at the workspace version, and creates the
   matching `v<version>` tag before Trusted Publishing. It refuses to move an
   existing tag to another commit or to reuse a yanked version. Uploads run in
   dependency order; the final step verifies all 13 registry versions and
   checksums of archives uploaded by that job, then creates the GitHub Release
   using the existing version tag and marks it as latest. This also repairs a
   missing GitHub Release when all crates were already published. Existing
   releases are preserved; GitHub API errors fail the job.

   A manual dispatch can run from `main` or the matching version tag. Tag pushes
   remain supported too. Publication runs are serialized. If an upload fails,
   rerun the same revision; crates already present are skipped. Corrections to
   published code require a new version. Per-crate Trusted Publishing is
   configured for `rustnew/Lift` and `publish.yml`; verify this configuration
   before releasing.

4. Confirm the workflow succeeded and the matching version appears on
   [GitHub Releases](https://github.com/rustnew/Lift/releases/latest).

### Manual fallback

If you need to publish outside CI (e.g. the very first release of a new
crate), publish in dependency order with the API token:

```bash
cargo publish -p lift-core
cargo publish -p lift-config
# ... then L1, L2, L3, L4 ...
```

## Commit conventions

Use conventional commit prefixes:

- `feat:` — new feature
- `fix:` — bug fix
- `docs:` — documentation only
- `chore:` — maintenance (bumps, metadata, tooling)
- `refactor:` — code change that neither fixes a bug nor adds a feature
- `test:` — adding or updating tests

Example: `docs: add vision, roadmap, and layer-graph diagrams to README`

## Opening a pull request

1. Fork the repository and create a feature branch.
2. Make your changes, keeping them focused.
3. Run `cargo fmt`, `cargo clippy`, `cargo test`, and `bash examples/validate_all.sh`.
4. Push your branch and open a pull request against `main`.
5. CI runs automatically (fmt, clippy, tests, validation). All checks must pass
   before merge.

Thank you for contributing to LIFT!

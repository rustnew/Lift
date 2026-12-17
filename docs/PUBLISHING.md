# LIFT — Publishing & Visibility Tracker

This document tracks where LIFT is published and referenced across the Rust,
AI, and quantum ecosystems, plus the channels still to pursue.

## Publication records and current checks

| Channel | URL | Status |
|---------|-----|--------|
| crates.io (13 crates) | https://crates.io/crates/lift-core | v0.5.0 published and all 13 versions verified on 2026-12-16 |
| docs.rs (13 crates) | https://docs.rs/lift-core | ✅ |
| GitHub repo | https://github.com/rustnew/Lift | ✅ |
| GitHub Releases | https://github.com/rustnew/Lift/releases | Created automatically after registry verification; previously omitted by the workflow |
| GitHub Pages (docs book) | https://rustnew.github.io/Lift/ | Deployment succeeded on 2026-12-16 ([run](https://github.com/rustnew/Lift/actions/runs/49776926083)) |
| GitHub Discussions | https://github.com/rustnew/Lift/discussions | ✅ |
| crates.io Trusted Publishing | 13 crates → `rustnew/Lift` workflow `publish.yml` | Used successfully for all 13 crates on 2026-12-16 |

> The repository records all 13 crates as configured for [Trusted Publishing](https://crates.io/docs/trusted-publishing)
> (OIDC, no API token). A version/dispatch change on main or a `v*` tag triggers
> [`.github/workflows/publish.yml`](../.github/workflows/publish.yml), which
> validates CI, preserves the version tag, publishes missing crates in dependency
> order and creates the GitHub Release after registry verification. See
> [CONTRIBUTING.md](../CONTRIBUTING.md#publishing).

## Previously submitted ecosystem pull requests (status not rechecked)

| List | PR | Section |
|------|----|---------|
| qosf/awesome-quantum-software | [#178](https://github.com/qosf/awesome-quantum-software/pull/178) | Quantum full-stack libraries + Quantum compilers (Rust) |
| merrymercy/awesome-tensor-compilers | [#47](https://github.com/merrymercy/awesome-tensor-compilers/pull/47) | Open Source Projects |
| rust-unofficial/awesome-rust | [#2689](https://github.com/rust-unofficial/awesome-rust/pull/2689) | Machine learning |

## To do — other awesome lists

| List | Section | Status |
|------|---------|--------|
| invictvs-choi/awesome-quantum-compiler | — | Skipped — list is research-papers only, not open-source tools |
| zwang4/awesome-machine-learning-in-compilers | — | Skipped — list is "ML applied to compilers", not "ML compilers" |

## Community announcements

Ready-to-post texts for each channel are in [ANNOUNCEMENTS.md](ANNOUNCEMENTS.md).

| Channel | Status |
|---------|--------|
| This Week in Rust | Text ready — submit via https://this-week-in-rust.org/ |
| users.rust-lang.org (Announcements) | Text ready |
| Reddit r/rust | Text ready |
| Reddit r/QuantumComputing | Text ready |
| Reddit r/MachineLearning | Text ready |
| Hacker News (Show HN) | Text ready |
| Lobste.rs | Reuse the HN/r/rust text |
| Rust Discord / Zulip | Reuse the announcement text |

## To do — academic / long-term

| Channel | When | Notes |
|---------|------|-------|
| arXiv paper | After appropriate evaluation | No committed date |
| Papers With Code | After arXiv | Link the repo |
| Quantum Open Source Foundation (QOSF) | Any time | Community + mentorship |
| Unitary Fund | Any time | Grants for open-source quantum projects |

## Notes

- The crate name `lift` is taken on crates.io (a DB migration tool, unrelated).
  Availability of alternative names must be checked before reserving them.
- lib.rs indexes crates.io automatically; no manual submission needed.

## Release 0.5.0

The workspace and all 13 published crates are at 0.5.0. The
[publication run](https://github.com/rustnew/Lift/actions/runs/49776926084)
passed the complete CI suite, published every crate and confirmed all registry
versions on 2026-12-16. The original workflow omitted GitHub Release creation,
leaving the repository's release badge at v0.4.7 despite successful uploads.
The final publication step now creates that release even when no upload is needed.
See [RELEASE-0.5.0.md](RELEASE-0.5.0.md) for evidence and remaining deployment limits.

The supported execution subset and remaining limits are maintained in
[CAPABILITIES.md](CAPABILITIES.md), [PRODUCTION-SUBSET.md](PRODUCTION-SUBSET.md)
and [QUANTUM-STABILIZATION.md](QUANTUM-STABILIZATION.md). Historical marketing
checklists are superseded by these contracts.

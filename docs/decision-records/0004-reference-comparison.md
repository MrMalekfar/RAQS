# 0004 — Separate reference data from benchmark acceptance

**Status** Proposed for [M03](https://github.com/MrMalekfar/RAQS/issues/42),
following the [versioned model interface](0003-model-contract.md).

## Decision

Keep the existing Literature comparison API and CLI. Add an opt-in reference
schema 3 with explicit source, observable, axis, normalization and uncertainty.
Require a separate versioned benchmark policy pinning the profile snapshot
and reference bytes. The policy owns alignment and comparison tolerances.
The comparator reads a completed run and reports residuals and numerical
evidence separately. No new profile, solver, physical model or dependency
is required.

## Rationale and limits

A numeric data table alone cannot establish compatible observables, axis
orientation, extraction bounds or an acceptance rule. Pinning the reference
lets reviewers audit the rule and detect subsequent data changes. Hashes
provide integrity relative to the reviewed policy. Source independence
and physical applicability still require review.

Preserve the two earlier reference formats, the Shi equation adapter and
Su's exploratory status. Support explicit linear interpolation only on
scalar curves, with no extrapolation or unordered root interpolation.
Absolute bounds give pointwise decisions without a statistical model.
New experimental acceptance criteria require separate evidence and review.

## Evidence

See the [comparison contract and recipe](../literature.md#pinned-benchmarks-with-reference-schema-3),
[registry](../benchmark-registry.json), [control tests](../../tests/test_reference_benchmark.py)
and [registry checks](../../tests/test_benchmark_registry.py). M04 owns the
next curated benchmark.

# 0003 — Versioned scientific model interface

Proposed for [M01](https://github.com/MrMalekfar/RAQS/issues/40), based on
v0.3.0 (80a7b5f). Maintainer review pending.

Adopt [scientific model contract version 1](../model-contract.md) as the
semantic boundary for stationary-model development. Route adapters retain
the responsibility for profile validation, declared preparation, frame and
physical initialization. Operator construction, stationary solving,
observable evaluation and reference comparison have explicit inputs and
outputs in sections 2–5. The ordinary four-state chain and Literature
schemas 2/3 have distinct supported capabilities and phase conventions.
Matching equivalent operators and independent generator action precede
solver unification.

This decision specifies a contract; implementation belongs to M02/M03
and editor compatibility to M05. The profile formats, numerical baselines
and defaults are unchanged by M01. Record actual verification in the linked
PR and revisit the decision if a future model needs a different frame,
state-space or population budget. A new profile version requires explicit
compatibility and migration evidence.

## Proposed addendum — 2026-12-30

[A01 issue #57](https://github.com/MrMalekfar/RAQS/issues/57) proposes
[section 7 of the model contract](../model-contract.md#7-multilevel-state-preparation-and-transition-selection)
on the v0.4.0 baseline (ba9137d). It specifies declared state preparation,
transition selection and external reservoir assumptions within existing routes.

This contract preserves existing profile meanings, defaults and numerical
baselines. It does not introduce a new schema, runtime capability or general
optical pumping. Alternatives include a separate multilevel contract or a
new profile schema. Extending the existing contract keeps its conventions
and compatibility boundaries together without prematurely exposing behavior.
Open-system preparation, return and loss models remain for A03.

The proposed contract is supported by
`tests/test_multilevel_preparation_contract.py` within its declared scope.
Independent scientific and maintainer review of the contract, test evidence
and compatibility are required before acceptance.

## Proposed A02 addendum — 2026-12-30

[A02 issue #58](https://github.com/MrMalekfar/RAQS/issues/58) proposes
[section 8 of the model contract](../model-contract.md#8-thermal-averaging-and-optical-beam-geometry).
It adds explicit schema-3 opt-ins for a Gaussian beam overlap approximation
and a declared velocity axis. Existing profiles preserve their interpretation
and laboratory-axis default. The Gaussian fraction is a probe-weighted
intensity average over a fixed path. It does not solve spatially varying Rabi
couplings or diffraction. Convolution remains limited to cases where all
non-scan fields are collinear with the chosen velocity axis.

The opt-in receipt records the geometry and thermal declarations and resolved
directions alongside the existing convergence history. Analytic limits,
independent numerical comparisons, compatibility and scientific review are
required for acceptance. The synthetic example does not establish experimental
agreement.

## Proposed A03 addendum — 2026-12-31

[A03 issue #59](https://github.com/MrMalekfar/RAQS/issues/59) proposes
[section 9 of the model contract](../model-contract.md#9-optical-pumping-and-population-accounting).
The schema-3 opt-in declares a single dark reservoir, explicit loss and
return rates, and ground preparation. Coherent drives and declared incoherent
branches provide the modeled pumping. Transit reset remains internal.

Both exchange totals must be positive or both zero. Zero exchange retains
the original numerical route. The extension requires a unique stationary
solution and reports the retained and external population budget for signal
and reference samples. It does not introduce transient evolution, implicit
branches, irreversible sinks or ARC changes. Synthetic controls provide
numerical evidence rather than experimental calibration. Scientific and
maintainer review remain necessary before acceptance.

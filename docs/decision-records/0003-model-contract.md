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

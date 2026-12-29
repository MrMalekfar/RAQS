# v0.2 agent foundation pilot

Issue: [G12](https://github.com/MrMalekfar/RAQS/issues/24). Baseline:
`0e2b334` (main, Literature integration PR #14).

Scope: public publication policy, protected scientific/reference contracts,
benchmark provenance, contribution workflow, canonical product version and
installer release checks. No change to physical or numerical model parameters.
The implementation was prepared in an isolated worktree.

## Local verification

Python 3.11 with project dependencies, single BLAS/OMP threads and offscreen Qt.
The first targeted selection ran publication guard fixtures, benchmark registry,
Literature profile/graph/execution and Shi reference tests, effective stationary
model and existing Literature profiles plus GUI Literature/editor checks.
Result: **135 passed, zero failed, zero skipped** (63.96 s). The CLI reported
`RAQS 0.2.0`.

The final registry and publication-policy selection passed six tests. The
outbound-history fixture demonstrates rejection of a private path even
after a later rename and deletion. All tracked paths in the foundation
checkout had a public classification. The full Shi CLI run and independent
equation comparison completed with `passes_equation_comparison=true` and
weak-probe convergence passing (maximum absolute errors approximately
2.19e-10, 2.19e-8 and 2.19e-6 for the three declared probe strengths).
Su schema 3 diagnostics completed through the CLI; the full thermal angle
campaign was not rerun in this governance pilot.

The Su provenance issue was traced to line-ending conversion: the original
CRLF hashes are reproduced by converting the repository LF bytes back to CRLF.
Both hash conventions are now recorded without changing the JSON model values.

## Remaining acceptance

- Final staged and outbound guard checks on the reviewed commit.
- Remote PR CI, installed Windows smoke tests and protected branch checks.
- Independent review of the guardrail implementation and scientific evidence;
  maintainer approval before merging and publishing a stable release.
- Project automation and remaining custom status fields. The RAQS Roadmap
  project has all 17 initial issues, a table grouped by milestone with labels,
  a status board and a timeline view with a target date field.

This pilot is incomplete until the pending checks and reviews are recorded.
It does not establish additional experimental validation.

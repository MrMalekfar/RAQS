# Scientific model interface — contract version 1

**Status:** Proposed for v0.4.0, issue [M01](https://github.com/MrMalekfar/RAQS/issues/40).
The implementation survey below describes v0.3.0 (commit
`80a7b5f7a8ef9711ad70d43cb664ac6f6fa79206`). Section 5 specifies the
interface for subsequent development. Contract version 1 is a documentation
version, independent of the existing profile and result schema versions.

## 1. Supported routes and entry points

All routes enter through `main.py` / `cli.main`,
`config.run_profile.load_run_profile` and
`simulation.profile_execution.execute_profile`. The latter dispatches
Literature profiles before any ordinary atomic configuration is applied.
Ordinary multipoint studies require `execute_study`.

| Mode and profile schema | Basis and preparation | Supported execution |
| --- | --- | --- |
| Prescribed, 1 | Declared four-state prepared ladder, ARC resolution | Diagnostics |
| Prescribed, 2 | Same prepared ladder; explicit environment and execution when applicable | Diagnostics, configured spectrum and sensing |
| Experimental, 1 or 2 | Experimentally declared fields/levels resolved by the canonical atomic pipeline | Configured diagnostics and sensing; schema 2 adds explicit thermal/spectrum controls |
| Literature, 2 | Four distinct effective states in ladder order, ground first; paper-supplied values | Stationary spectra and ground-prepared weak-probe pole analyses |
| Literature, 3 | Effective rooted tree, ground first, one earlier coherent parent per excited state | Stationary angle spectra with optional thermal averaging and declared optical readout |

The accepted fields and combinations are defined by the
[profile guide](usage.md) and [Literature schemas](literature.md).
The parsers reject invalid declarations at the entry point; no implicit
fallback route or automatic upgrade from effective to physical preparation
is part of this contract.

In the physical modes, `execute_profile` validates the request and
calls `atomic_config.initialize_atomic_physics(resolution_request=...)`
after the declared atom and fields have been applied. Initialization publishes
a resolved physical runtime or propagates the failure and rolls back the
transaction (ARCH-001). The QN-001 contract preserves F/mF versus j/mJ,
polarization, quantization axis, ladder order and the actual declared
transition. ARC is authoritative for the selected channel, not for choosing
a different channel by largest dipole. Prepared-state radiative models
describe selected internal transitions; omitted-state population return
requires a separately supported model. Magnetic-core diagnostics are
available under explicit controls; public multilevel sensing is rejected.
Literature labels and rates are effective, local declarations and do not
establish actual quantum-state selection or ARC-derived parameters.

Sources: [run_profile.py](../rydberg_aoa/config/run_profile.py),
[profile_execution.py](../rydberg_aoa/simulation/profile_execution.py),
[atomic_config.py](../rydberg_aoa/config/atomic_config.py),
[literature_profile.py](../rydberg_aoa/config/literature_profile.py),
[graph_literature.py](../rydberg_aoa/config/graph_literature.py).

## 2. Basis, units, frame and generator

Use an ordered basis of dimension N. Profile state references in effective
declarations are one-based; NumPy/QuTiP matrix positions are zero-based.
Matrices represent operators in the same basis as the state. Matrix entry
(i,j) is the coefficient of |i><j|, and a population transfer from j to i
uses that operator. Coherent tree order is topological, and four-state
logical ladder order is independent of the RF edge's energy ordering.

| Quantity | Internal convention |
| --- | --- |
| Time | µs |
| H/ℏ, Rabi amplitude and detuning | rad/µs; f Hz becomes 2πf/10⁶, f MHz becomes 2πf |
| Phase | rad; optical geometry angles are declared in degrees |
| Event rates | µs⁻¹; divide rates in s⁻¹ by 10⁶ |
| Collapse matrices | sqrt(µs⁻¹) |
| Density matrix and ordinary coherence | Dimensionless |
| Coherence normalized by angular Rabi | µs/rad |
| Density, dipole, path length, wavelength in physical readout | m⁻³, C m, m, m after conversion |

Linewidth conversion depends on its physical definition. Distinguish angular
linewidth, cyclic linewidth, population rate and projector coefficient.
The canonical per-level dephasing budget is documented in the
[research guide](README.md). Do not count transit reset again as dephasing.

Write H for H/ℏ. In the four-state rotating-wave model,

    H_diag = diag(0, Δp, Δp + Δc, Δp + Δc + s_rf Δrf)

The lab RF detuning is drive angular frequency minus the positive transition
angular frequency. The sign s_rf follows RF energy orientation
(+1 upward, -1 downward); the legacy orientation-free call uses +1.
Schema 2 independently declares s_rf and its directed population jumps.
Real optical drives enter both adjacent off-diagonals as -Ω/2. For the
ordinary complex RF amplitude Ω, the (3,4) entry is -Ω/2 and the
(4,3) entry is -conj(Ω)/2 in one-based notation.

Schema 3 sets H_11 = 0. For every directed parent i to child j,
H_jj = H_ii + Δ_field + offset and
H_ji = -Ω exp(iφ)/2 with H_ij = conj(H_ji).
Disabled drives remove their coupling but retain the diagonal convention.
A matching real four-state chain is a special case; matching a complex RF
drive requires Ω_graph exp(iφ_graph) = conj(Ω_ordinary). Matching a
downward RF edge additionally requires matching its signed diagonal
contribution and jump direction. A tree with the same labels alone does
not establish operator parity. Closed coherent loops, multiple coherent
parents and time-dependent effective graph drives are outside schema 3.

For every valid density matrix,

    dρ/dt = -i[H,ρ] + Σ_k (C_k ρ C_k† - ½{C_k† C_k,ρ}).

A population jump uses C = sqrt(γ)|target><source| with γ ≥ 0.
A projector on state j uses C = sqrt(γ)|j><j|, causing γ/2 damping of
coherences with exactly one index j. The four-state legacy population
rates or a named prepared radiative graph are exclusive alternatives to
explicit effective population jumps. Zero declared jump rates contribute
no operator. The transit reset is
C_j = sqrt(Γ_t)|g><j| for every j including g, yielding
Γ_t (|g><g| Tr ρ - ρ). It preserves trace and returns population to the
declared ground/prepared state. A population-loss term outside the modeled
basis without a return channel is outside this trace-one contract.

Sources: [create_sensor_model.py](../rydberg_aoa/physics/hamiltonian/create_sensor_model.py),
[create_transit_reset_collapse_ops.py](../rydberg_aoa/physics/lindblad/create_transit_reset_collapse_ops.py),
`graph_operators` in [graph_literature_execution.py](../rydberg_aoa/simulation/graph_literature_execution.py).

## 3. Solver and numerical contract

For stationary calculations solve Lρ = 0 with Tr ρ = 1. The
column-major vectorization of an N×N density uses N² complex coordinates.
The direct route replaces the last generator row by a scaled trace
functional. `DetuningAffineSteadyState` reuses that solve and certification.
The Hermitian-coordinate method expands in N² orthonormal Hermitian basis
matrices and solves the real trace-augmented least-squares system. Literature
2 explicitly checks constrained numerical rank before direct or QuTiP solves
and uses the Hermitian solver's rank check for that backend. Literature 3
uses an affine generator in Hermitian coordinates, replacing the first
coordinate row by the scaled trace constraint for the batch. It rejects
unresolved rank according to machine precision and checks the full original
complex residual. Backend defaults remain route-specific; the ordinary
direct solve does not imply the separate Literature rank diagnostic.

The existing NUM-SS-001 certification requires finite density, consistent
dimension, |Trρ - 1| ≤ 1e-9, max|ρ - ρ†| ≤ 1e-9, smallest Hermitian
density eigenvalue ≥ -1e-9, stationarity residual norm ≤ 1e-8 µs⁻¹ and
relative residual ≤ 1e-9 against the original generator. The implementation
in `utils.validation` is authoritative for the exact norms and zero-generator
handling. A failed gate raises a calculation error; there is no clipping or
density repair. Rank and conditioning are separate evidence. A valid
density and small residual alone do not prove a unique stationary solution,
physical model validity or convergence of a thermal average.

Temporal calculations begin with the certified LO-only steady-state density and use an evolving
drive in the ordinary sensor route. `time_domain` certifies the returned
density before using coherence (NUM-TD-001). Time integration, temporal
Doppler and sampling need their own convergence controls and cannot
inherit stationary certification as proof of temporal accuracy.

Sources: [solve_steady_state_direct.py](../rydberg_aoa/physics/lindblad/solve_steady_state_direct.py),
[validation.py](../rydberg_aoa/utils/validation.py),
[density_validation.py](../rydberg_aoa/utils/density_validation.py),
[time_domain.py](../rydberg_aoa/simulation/time_domain.py),
`GraphStationarySolver.solve` in [graph_literature_execution.py](../rydberg_aoa/simulation/graph_literature_execution.py).

## 4. Observable, averaging and result contract

The four-state operator |2><1| yields Tr(Oρ) = ρ[0,1] in zero-based
array notation (some ordinary function names call this rho21). Schema 2
stores the complex coherence, normalized coherence ρ[0,1]/Ωp and relative
absorption -Im(ρ[0,1]/Ωp) in µs/rad. The probe must be positive for
normalization. A pole is a denominator root of the closed ground-to-excited
block at zero probe, in rad/µs, with no persistent root ordering. Ground
preparation must be stationary at zero drive and the coherence block closed.

For schema 3 the normalized response is
ρ[source-1,target-1] exp(iφ_probe)/Ω_probe. The declared field wavevector
gives Δ_field(v) = Δ_field - k·v, converted once from rad/s to rad/µs.
A stationary thermal calculation averages complex coherence over velocity
classes before nonlinear transmission. The tensor and restricted convolution
paths check successive velocity and spectral-grid refinements independently.
Readout uses declared N, dipole, length and overlap:
χ = -2Nμ²/(ε₀ℏ 10⁶) times the normalized response, followed by the
appropriate Beer-Lambert exponent. The EIT peak and FWHM use the declared
contrast, baseline and peak window. Missing crossings or unconverged scans
are errors. Equal-cylinder overlap is an explicit geometry approximation.

Ordinary `run_profile_spectrum` derives physical prefactors from the
resolved atom and medium and calls `simulate_spectrum` for RF off/on.
The scan is LO-only; the signed IF signal belongs to the temporal receiver.
Spectral Doppler and temporal Doppler have separate controls.
`calculate_transmission_from_rho21` applies
χ = K_chi ρ[0,1], T = exp(-2 od_factor Imχ); K_chi includes probe-Rabi
normalization. Calibrated optical and temporal detector/IF/DoA results are
different observables with different inputs, units and array shapes.
Preserve existing sensor order, steering and signed-IF conventions.

Literature result arrays use a named analysis prefix. Ordinary and effective
schema outputs retain their existing layouts and receipts. Completed
receipts hash declared profile and output artifacts; compare against an
independent reference only through declared observable, units, grid,
normalization, tolerances and uncertainty. See the [benchmark registry](benchmark-registry.json).
Shi is an equation benchmark and Su an exploratory experimental comparison.

Sources: [profile_spectrum.py](../rydberg_aoa/simulation/profile_spectrum.py),
[steady_state.py](../rydberg_aoa/simulation/steady_state.py),
[literature_execution.py](../rydberg_aoa/simulation/literature_execution.py),
[graph_literature_execution.py](../rydberg_aoa/simulation/graph_literature_execution.py),
[run_receipt.py](../rydberg_aoa/simulation/run_receipt.py).

## 5. Proposed shared interface for M02 and M03

Use the following semantic interface as an implementation target. The
names are descriptions of boundary values, not new Python classes, JSON
fields or public API promises. M02 should choose the smallest implementation
consistent with the existing callers.

| Boundary | Required inputs | Required outputs/invariants |
| --- | --- | --- |
| Route adapter | Validated profile, mode/schema, declared preparation; physical runtime only if required | Ordered state identities, provenance, applicable capabilities and resolved values in canonical units; no implicit initialization in general numerical primitives |
| Operator construction | Basis N, resolved frame, coherent drives with directed complex matrix convention, explicit jumps, dephasing and reset | H of shape (N,N), Hermitian; collapse matrices all (N,N); observable operator and its identity; retain affine detuning structure where needed |
| Stationary solve | Complete operators at each point, selected supported backend and numerical controls | Certified density (N,N), batch (B,N,N) in supplied point order where supported; diagnostics with backend, rank/conditioning where provided, trace/Hermiticity/positivity and residual; explicit failure |
| Observable evaluation | Certified density, declared observable operator, normalization and physical parameters when required | Values with observable identity, units and shape; no implicit conjugation or conversion; ensemble reduction/readout order explicit |
| Reference comparison | Completed run receipt, independent reference and source, axes/units, declared normalization/alignment and uncertainty | Auditable residuals and declared acceptance decision; no mutation of input model or numerical certification criteria |

Adapters translate existing route conventions to these semantics; no profile
migration is required for parity. General operator/solver work should first
test the four-state common subset (including both RF orientations, complex
phase, zero rates and transit) and representative branched models against an
independent matrix Lindblad action, QuTiP or analytic limits. Compare the
operators before comparing densities or normalized observables, including
the declared basis order. Preserve existing tolerances, solver defaults,
and validated error paths. A new capability (including arbitrary loops,
open population reservoirs, time-dependent graph models, optical pumping
or new multilevel sensing) requires its own declaration, evidence and issue
before exposure through the GUI/CLI.

Existing schema versions 1/2/3 are interpreted together with mode.
Compatible additions use their documented explicit opt-in controls;
incompatible interpretation changes require a new version and a migration
and replay policy. Maintain the compatibility tests for each old schema
and preserve benchmark provenance, reference hashes and acceptance criteria.
A revision of this interface contract requires a decision record, scope and
compatibility assessment. M03 owns reusable reference metadata and M05
owns editor/schema coverage; M01 introduces no runtime declarations.

## 6. Baseline evidence and follow-up

Existing evidence targets include `test_effective_stationary_model.py`
(explicit jumps, RF orientation, Hermitian and direct solver parity),
`test_graph_literature.py` (independent matrix action, tree/ladder parity,
rank and thermal convergence), `test_literature_profile.py` and
`test_literature_execution.py` (schema and backend contract),
`test_shi2021_reference.py` (independent equations),
and `test_lab006_run_profile.py`/`test_lab007_profile_integration.py`
(ordinary execution compatibility). The issue/PR records current execution
outcomes. These checks cover declared cases; additional independent parity
and convergence evidence is required for M02, reusable reference evidence
for M03, and a third curated benchmark for M04.

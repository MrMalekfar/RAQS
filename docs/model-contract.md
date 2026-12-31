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
| Literature, 3 | Effective rooted tree, ground first, one earlier coherent parent per excited state, optional dark reservoir (§9) | Stationary angle spectra with optional thermal averaging and declared optical readout |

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

## 7. Multilevel state preparation and transition selection

**Proposed for [A01](https://github.com/MrMalekfar/RAQS/issues/57)** against
[v0.4.0](https://github.com/MrMalekfar/RAQS/tree/v0.4.0) (`ba9137d`).
See the [decision record](decision-records/0003-model-contract.md).
This section specifies the physical meaning of a prepared channel. The
existing profile schemas, initialization order and numerical criteria stand.
The example below is a test fixture. It introduces no profile fields.

### 7.1 Which states are prepared?

Resolve the isotope, nuclear spin `I`, quantization axis and ordered roles
`G, E, R1, R2` before constructing operators. A prescribed ladder fixes
the levels. Experimental selection may search the declared manifold bounds
while keeping the prepared projections and polarizations fixed. The
[selection routine](../rydberg_aoa/level_finder/prepared_channel.py)
retains RF-first ranking among bright candidates. An exact angular zero
or a valid zero dipole excludes a candidate on that edge. A dark fixed
probe or an empty bright set fails the request. A failed ARC call or
invalid result propagates. Changing power to zero switches off a drive
without changing its intrinsic transition strength.

| Role | State identity in the magnetic core | Projection along the declared axis |
| --- | --- | --- |
| Ground and excited | `(n,l,j,F,mF)` with all allowed hyperfine multiplets | `M = mF` |
| Rydberg 1 and 2 | `(n,l,j,mJ,mI)` in the electronic and nuclear product basis | `M = mJ + mI` |

For one valence electron require integer `n ≥ 1`, `0 ≤ l < n` and
`j = l ± 1/2 ≥ 1/2`. The allowed F values run from `abs(I−j)` through
`I+j` in unit steps. A projection of angular momentum K runs from −K to
+K in unit steps. Preserve the isotope and the complete state tuple in
state comparisons. An optical hyperfine state generally superposes several
electronic and nuclear projections. An ordinary Rydberg declaration gives
`mJ`. The internal radiative graph additionally needs a resolved nuclear
projection for the selected pair. The magnetic core expands **all** nuclear
projections of each Rydberg manifold. Its named approximation omits
Rydberg hyperfine and Zeeman terms.

In [build_magnetic_core](../rydberg_aoa/physics/magnetic_core.py) the basis
is grouped by role, then increasing F and mF for the low levels or increasing
mJ and mI for the Rydberg levels, with the last index varying fastest.
Each role contributes `(2j+1)(2I+1)` states. Keep the four zero-based
reference indices separate from the full basis. For prepared initial
conditions use the projector onto the selected G state. A diagnostic that
explicitly requests an LO steady state must satisfy its
[own initialization conditions](../rydberg_aoa/config/magnetic_core.py).
Literature labels alone cannot establish a physical preparation.

### 7.2 Which transitions are driven?

Use a pure spherical component `q ∈ {−1,0,+1}` along the same axis for
each field. In the declared source-to-target order `M_target − M_source = q`.
The experimental LO and signal address the same RF component. Keep this
convention separate from the direction of beam propagation, the phase of
a complex field and the sign of the transition energy.

Apply the [electric dipole rules](https://physics.nist.gov/Pubs/AtSpec/node17.html)
for the single-electron model. Require opposite parity, `abs(Δl) = 1`,
`abs(Δj) ≤ 1` and exclude `j = 0 → 0`. These are necessary conditions.
The angular coefficient and radial dipole must also support the transition.

| Directed edge | Additional check |
| --- | --- |
| Probe G → E | `mF_E − mF_G = q_p`, `abs(ΔF) ≤ 1`, no `F = 0 → 0`. Even `F = 1, mF = 0 → F = 1, mF = 0` is dark for q = 0 because the Wigner 3-j symbol vanishes. |
| Coupling E → R1 | The contributing component has `mJ_E = mJ_R1 − q_c` and `mI = mF_E − mJ_E`. Check both projection grids and the Clebsch–Gordan coefficient of that component in E. |
| RF R1 → R2 | Require `mJ_R2 − mJ_R1 = q_rf` and conserved `mI`. A change of nuclear projection cannot compensate a forbidden electronic transition. |

The [angular screen](../rydberg_aoa/arc/prepared_channel.py) and the
[ARC mixed-basis calculation](https://arc-alkali-rydberg-calculator.readthedocs.io/en/latest/_modules/arc/alkali_atom_functions.html#AlkaliAtom.getDipoleMatrixElementHFStoFS)
use complementary decompositions. The screen tests exact zeros. ARC supplies
the signed dipole on the declared channel. See also
[Steck, *Rubidium 87 D Line Data*, §3.3](https://steck.us/alkalidata/rubidium87numbers.pdf#page=9)
for the hyperfine reduction. Never select another projection by dipole size.

### 7.3 Energy, coupling signs and ordering

For the internal magnetic core, the reference Rabi magnitudes are nonnegative.
For a driven pair `i → j`, its upper matrix entry in angular units is
`(H/ℏ)[i,j] = −Ω_ref (d_ij / d_ref) / 2`. Preserve the relative sign of
each dipole and set the reverse entry by complex conjugation. Reject a
zero reference dipole. Keep the separate complex RF convention in §2.

Use the [signed RF frequency](../rydberg_aoa/arc/rf_orientation.py)
`ν = (E_R2 − E_R1)/h` in Hz. Reject degeneracy. Use `abs(ν)` for the
carrier and `Δ_rf = 2π(f_LO − abs(ν))/10⁶` in rad/µs. The difference of
reference diagonals R2 minus R1 is `sign(ν) Δ_rf`. With positive ν,
spontaneous RF emission goes R2 → R1. With negative ν it goes R1 → R2.
Keep the basis and q declarations fixed in both cases. The selected
four-state radiative graph uses fine-structure centroids. The internal core
includes low-state hyperfine shifts in optical detunings and line energies.

### 7.4 Population accounting and limits

The [selected graph](../rydberg_aoa/arc/prepared_decay.py) reports only
internal spontaneous branches at zero radiation temperature. Its outside
rates and return model are unspecified. The magnetic core retains internal
E1 lines, grouping degenerate magnetic amplitudes by resolved line and q.
At zero radiation temperature only downward jumps remain. A thermal
radiation bath can add stimulated transitions in both directions.
Trace preservation within the retained space does not demonstrate that
all physical branches are present.

A [transit reset](../rydberg_aoa/physics/lindblad/create_transit_reset_collapse_ops.py)
at rate Γ in µs⁻¹ acts as `Γ (Tr(ρ) |G⟩⟨G| − ρ)`, including the self-jump.
Use the prepared G index even when it is nonzero. Pure dephasing leaves
populations unchanged. Neither operation supplies missing branching fractions.

**Requirement for A03.** For any proposed external reservoir, identify the
retained states, loss and return channels, their rate sources, destinations
and initial populations. For a closed extended model require
`Tr(ρ_retained) + P_external = 1` with nonnegative populations and matched
opposite fluxes. For irreversible loss, account for the missing trace in a
cumulative sink. Reject silent renormalization or automatic reinjection.
Require the zero-exchange limit to recover the declared internal dynamics.
Section 9 applies these conditions to a closed extension. A01 enables no new optical
pumping, arbitrary initial mixtures or multilevel sensing route.

### 7.5 Independent checks

The [synthetic test](../tests/test_multilevel_preparation_contract.py) uses
`I = 1/2` and `(q_p,q_c,q_rf) = (+1,+1,−1)`. Its levels illustrate
angular algebra without assigning an isotope or measured line strength.

| Role | Reference state | Number of states | Reference index |
| --- | --- | ---: | ---: |
| G | 5S₁/₂, F = 1, mF = −1 | 4 | 1 |
| E | 5P₁/₂, F = 1, mF = 0 | 4 | 6 |
| R1 | 26D₃/₂, mJ = +3/2, mI = −1/2 | 8 | 14 |
| R2 | 27P₁/₂, mJ = +1/2, mI = −1/2 | 4 | 18 |

By direct addition the four M values are −1, 0, +1 and 0. The participating
E component has `mJ_E = +1/2`, despite `mF_E = 0`. Subtracting cumulative
q offsets `(0,1,2,1)` yields the same charge −1 at every reference index.
Changing only R2's nuclear projection breaks the channel. A reduced
charge-block calculation must reject initial inter-block coherence and
verify closure before discarding any matrix coordinates. These checks
test ordering, angular support and population bookkeeping. Absolute dipoles
and experimental preparation efficiency require independent physical evidence.

For example, the proposed transition from index 5 to 11 has ΔM = +1.
Its implied electronic projection in E would be −3/2, outside j = 1/2,
so the coupling must vanish. In contrast, the synthetic signed dipole
ratio on 6 → 13 is −1/2. With Ω_ref = 4 rad/µs the corresponding matrix
entry is +1 rad/µs. These two examples catch different errors in the
projection and amplitude calculations.

The [live Rb-85 test](../tests/test_auto001b_live_prepared_channel.py)
checks the prepared-channel selection separately. It reconstructs signed
amplitudes from angular coefficients and ARC reduced electronic matrix
elements and compares the selected candidates in order. It shares the
radial input with ARC. Neither test calibrates the absolute radial data,
a nonzero-temperature bath or the efficiency of a laboratory preparation.

## 8. Thermal averaging and optical beam geometry

**Proposed for [A02](https://github.com/MrMalekfar/RAQS/issues/58)** on
`3dabe0c`. The [decision record](decision-records/0003-model-contract.md)
and [profile guide](literature.md) cover this opt-in extension to stationary
Literature schema 3. It leaves the prepared atomic channel in §7, the
ordinary spectrum and temporal Doppler models, and existing profiles intact.

### 8.1 Optical weighting

For `gaussian_beams`, take z along the probe and x in the plane of the
two propagation directions. The probe path extends from −L/2 to L/2.
At closest approach the other axis passes through (0,d,0), with d ≥ 0
along y. Its axis direction makes a signed angle θ with the probe. The
angles are the actual field directions at each scan point, including
their respective angle multipliers. Both waists are fixed
[1/e² irradiance radii](https://www.edmundoptics.com/knowledge-center/application-notes/lasers/gaussian-beam-propagation).
Use metres for all lengths and radians in the equations.

Let the subscripts p and f denote the probe and the selected field.
Normalize each irradiance by its on-axis value. Define the scalar fraction
as the mean relative field irradiance sampled by the probe power.

```text
P(x,y)   = exp(−2(x²+y²)/wp²)
F(x,y,z) = exp(−2((x cosθ − z sinθ)² + (y−d)²)/wf²)
η = ∫ dz ∫ dx dy P F / (L ∫ dx dy P)
```

The transverse integrals cover the entire plane. Completing both squares
gives the following result after averaging along z.

```text
A = sqrt(wf² + wp² cos²θ)        B = sqrt(wf² + wp²)
u = L abs(sinθ) / (sqrt(2) A)
η = (wf/A)(wf/B) exp(−2d²/B²) g(u)
g(u) = sqrt(π) erf(u)/(2u)      g(0) = 1
```

For either collinear direction the fraction is
`wf²/(wf²+wp²) exp(−2d²/(wf²+wp²))`. Equal centered waists give 1/2.
A broad, centered field tends to full overlap at fixed L. The equal-cylinder
model keeps its original uniform intensity normalization.

Use the fraction once, after averaging complex coherence. In `density`
mode multiply both susceptibilities by η. In `interaction_path` mode
use `η χ + (1−η) χ_ref` for the signal and keep `χ_ref` unchanged.
Apply the Beer–Lambert exponential last. This is a lumped optical model.
The declared Rabi frequencies stay fixed throughout the calculation.
Diffraction, spatially varying saturation, wavefront curvature and detector
apertures require additional spatial modeling. The fraction alone cannot
establish agreement with an experimental linewidth.

### 8.2 Velocity coordinates and convergence

For a field with laboratory direction α and a chosen velocity axis β,
project the Doppler shift onto that orthonormal velocity frame.

```text
Δ(v) = Δ − (2π × 10⁻⁶ / λ) [v_parallel cos(α−β) + v_perp sin(α−β)]
```

Wavelength λ is in metres, velocity in m/s and detuning in rad/µs.
By default β is zero. With `quadrature.velocity_axis_field`, β follows
the named field for each angle. Rotation preserves an isotropic Maxwell
distribution. Finite rectangular truncation and quadrature can depend on
the frame. Rotating the fields and their chosen axis together must leave
the projected shifts unchanged.

The tensor method integrates both components where needed. Convolution
requires every unscanned field to have zero transverse projection in the
chosen frame at every declared angle. Co- and counter-propagation reduce
to a single velocity integral with opposite relative Doppler signs.
At zero temperature only the zero-velocity response contributes. Optical
overlap can still vary with angle.

Retain the independent velocity and spectral refinement checks of §4.
The nominal one-dimensional omitted Gaussian probability at positive
temperature is `erfc(n_sigma/√2)`. Spectral error also depends on the
response outside the sampled interval. Check sensitivity to the cut-off separately.
The [A02 tests](../tests/test_thermal_optical_geometry.py) compare direct
spatial quadrature and independent collinear velocity integration against
the production paths. They also check the zero-temperature response and
failure on inadequate refinement.

## 9. Optical pumping and population accounting

[Issue #59](https://github.com/MrMalekfar/RAQS/issues/59) implements the
closed extended case of §7.4 for stationary Literature schema 3. The
[profile guide](literature.md) gives a synthetic example. An optical drive
can excite an atom from the retained ground state. Branching from that
excited state into a dark state then reduces the population available to
the probe. Incoherent return competes with this pumping. The profile must
identify the physical or synthetic basis for both sets of rates.

### 9.1 Basis and channels

The optional `model.population_reservoir` declares one dark state D with
a distinct label. The N entries of `state_labels` remain the retained
basis, with ground g first. For active exchange, append D after those N
states. Its Hamiltonian row, column and detuning coefficients are zero.
Preparation is the ground projector with zero initial population in D.
A stationary solve uses the unique trace-one solution. The preparation
cannot select a solution of a rank-deficient stationary system.

In retained order, let ℓᵢ and rᵢ be the declared loss and return rates in
µs⁻¹. Each nonzero rate adds a separate Lindblad operator.

```text
Lᵢ = √ℓᵢ |D⟩⟨i|         Rᵢ = √rᵢ |i⟩⟨D|
J_out = Σᵢ ℓᵢ ρᵢᵢ        J_in = ρ_DD Σᵢ rᵢ
dρ_DD/dt = J_out − J_in = −d Tr(Pρ)/dt
P = Σᵢ |i⟩⟨i|           Tr(Pρ) + ρ_DD = 1
```

These are additional branches. When a measured total decay already
includes a dark channel, split that total between the retained jumps and
the loss rates before entering it. The solver cannot infer that split.
The transit term on the extended space is
`Γ_t (Tr(Pρ) |g⟩⟨g| − (Pρ + ρP)/2)`. It includes the ground self-jump
and never returns D to g. Projector dephasing stays on retained levels.
Probe coherence uses the full trace-one state without dividing by the
retained population. Optical averaging and readout then follow §8.

Both totals must be positive, or both zero. With two zero arrays the
empty dark state is omitted and the internal model is recovered exactly.
This is a boundary condition. Scaling two positive rates toward zero at
a fixed ratio can leave finite stationary dark population as equilibration
becomes arbitrarily slow. The stationary and zero-exchange limits need
not commute.

### 9.2 Checks and limits

For a resonant g–e drive of magnitude Ω, let Γ denote decay from e to g,
ℓ loss from e to D and r return from D to g. With no transit or pure
dephasing the optical coherence decays at (Γ + ℓ)/2. Stationary balance
gives the following analytic control.

```text
p_e = Ω² / ((Γ + ℓ)² + (2 + ℓ/r) Ω²)
p_D = (ℓ/r) p_e           p_g = 1 − p_e − p_D
```

The [A03 tests](../tests/test_open_population.py) check this limit,
the action of independent jumps on a coherent input, a separately built
QuTiP stationary state, transit isolation and exact zero-exchange spectra.
The [graph solver](../rydberg_aoa/simulation/graph_literature_execution.py)
certifies the extended density matrix under the existing NUM-SS-001
criteria. It also checks the population sum and absolute flux imbalance
using the existing trace and absolute stationarity tolerances respectively.
Signal and reference budgets report extrema over solved states including
velocity samples and grid refinement. They are numerical diagnostics,
not populations averaged over a measured velocity distribution.

This model assumes one memoryless dark pool with fixed rates. It supplies
no microscopic branching calculation, time evolution, irreversible sink,
coherent dark-state drive or general magnetic-sublevel pumping. Neither
the prepared atomic pipeline nor the experimental data are modified.

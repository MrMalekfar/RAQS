# Literature reproduction and comparison

RAQS supports an independent schema-2 `literature` profile for published effective four-state ladder models. The same coherent Hamiltonian, population collapse operators, transit reset and density-matrix certification are used by the stationary calculation. Literature declarations are local to the calculation and require no ARC initialization. The ordinary `prescribed` and `experimental` profiles retain their prepared-channel and energy-direction contracts.

The first reference is [Shi, Jiao and Zhao (2021)](../examples/literature002/README.md), a theoretical study of EIT–AT spectra and complex detuning poles. Its source, interpreted parameters, sampling assumptions, equation oracle and source discrepancies are documented in the benchmark manifest.

## Profile declaration

Import [the Shi profile](../examples/literature002/shi2021.json) in the desktop GUI or choose the Literature template. `Run Spectrum` computes the declared analyses, and `Run Diagnostics` inspects the declarations without executing the scans. The form edits existing labels, jumps, analyses, source metadata and schema-3 graph drives, rates, angles and quadrature values. Units appear beside the fields. Use Advanced structure to add or remove composite entries. The core parser validates the complete declaration before execution.

Use reference and benchmark JSON files with the comparison command after a run. Only the run profile can start a calculation.

The command-line workflow from the repository root uses the existing profile entry point and a fresh output directory.

```powershell
python main.py --profile examples/literature002/shi2021.json --output-dir outputs/shi2021
python -m rydberg_aoa.scripts.compare_shi2021 outputs/shi2021 --output outputs/shi2021-comparison.json --figure-dir outputs/shi2021-figures
```

Add `--no-plots` to the first command for an arrays-only calculation. The comparison command verifies the completed receipt, reconstructs the source equation independently and reports whether the numerical acceptance criteria pass. The independent density checks apply the source master equation directly to the saved density matrices. Choose a new run directory for subsequent executions.

Every literature profile contains the following sections.

| Field | Declaration |
| --- | --- |
| `schema_version`, `mode` | `2`, `"literature"` |
| `source` | Title, DOI, URL, source locations and explicit assumptions |
| `model.state_labels` | Four distinct labels in ladder order, ground first |
| `model.rabi_rad_per_us` | Real nonnegative angular drives, with `probe`, `coupling`, `rf` keys |
| `model.detunings_rad_per_us` | Signed angular detunings, same three keys |
| `model.population_jumps` | Directed one-based `source`, `target` and `rate_per_us` triples |
| `model.dephasing_rates_per_us` | Nonnegative projector coefficients for states 2, 3 and 4 |
| `model.transit_rate_per_us` | Nonnegative Markov reset rate |
| `model.rf_detuning_sign` | Explicit `+1` or `-1` for the RF term of the fourth diagonal |
| `analyses` | Named stationary spectra or weak-probe pole sweeps |

Each population jump has collapse operator `sqrt(rate_per_us) |target><source|`. The directed rate convention is independent of the coherent RF detuning sign. Effective transitions may represent source-specific phenomenology. Their interpretation belongs in `source.assumptions`. The model uses `H/ℏ` in rad/µs, with cumulative detuning diagonal and real nearest-neighbor interaction `−Ω/2`. The physical ARC route continues to resolve actual RF energy orientation from the atomic declaration.

Time is in µs. Convert cyclic MHz to angular rad/µs by multiplying by `2π`. Event rates in s⁻¹ are divided by `10⁶`. A reported effective decay rate expressed as `2π × f` is evaluated as that rate before conversion. A projector coefficient `γ` causes coherence damping `γ/2` for pairs with one state in the projector. The separate transit-reset term replenishes the ground state.

## Analyses and numerical evidence

A spectrum analysis declares `name`, `kind: "spectrum"`, `axis`, `backend`, one scan grid and `overrides_rad_per_us`. The axis and override names are `probe_detuning`, `coupling_detuning`, `rf_detuning`, `probe_rabi`, `coupling_rabi`, or `rf_rabi`. A grid can be `values_rad_per_us` or a `scan_rad_per_us` object containing `start`, `stop`, `count`. Values are absolute, in rad/µs. Overrides replace base values for the named analysis. To select RF off, set `rf_rabi` to exactly zero in an override. The effective probe drive must be positive for spectra because normalized coherence divides by it.

The `direct` and `qutip` backends solve the same Lindblad equations. The optional `hermitian` backend uses a real Hermitian-coordinate, trace-augmented least-squares system. It requires full numerical rank. Rank and conditioning use a machine-precision SVD diagnostic. A rank-deficient or unresolved stationary system fails explicitly. Every density state is checked against the unchanged `NUM-SS-001` trace, Hermiticity, positivity and stationarity bounds. The ordinary sensor spectrum also accepts the explicit `steady_state_backend: "hermitian"` selection. Its existing default backend choices are preserved.

A pole analysis declares `kind: "poles"`, `axis: "rf_rabi"`, and `pole_axis` of `probe_detuning` or `coupling_detuning`, along with its grid and overrides. The coherent probe is exactly zero in the ground-prepared linearization. RAQS extracts the closed ground-to-excited coherence block of the declared Liouvillian and computes the generalized eigenvalues of its affine detuning dependence. This requires a stationary ground population at zero probe. The roots are complex denominator roots and can include removable poles. Their order has no persistent branch identity.

The raw arrays in `simulation_arrays.npz` use `analysis_name__array_name` keys. Spectrum arrays include the scanned values, actual Rabi frequencies and detunings, complete density matrices, complex `coherence_rho12`, normalized coherence, `absorption_per_rabi`, numerical rank, smallest singular value, rank threshold, condition number and density validation metrics. RAQS defines `coherence_rho12 = Tr(|2><1| rho) = rho[0,1]`. Absorption per Rabi is `-Im(rho[0,1]/Omega_p)` in µs/rad. This is a relative theoretical optical response; calculating calibrated susceptibility, transmission or detector current requires a physical optical model. Pole arrays store complex `poles_rad_per_us`. Plots express angular axes and poles as cyclic MHz. The run report also records SHA-256 hashes of the model, configuration, integration and certification implementation files.

## Independent reference comparison

Reference adapters can evaluate analytic formulas on the saved input grid. `compare_shi2021` is one such adapter. For other papers with an available aligned numeric reference, the general `compare_literature` command also accepts a separate JSON data file. This file must declare:

- `schema_version: 1` and `source` with `title`, `location`, `method` identifying the original data or equations and extraction procedure.
- `analysis` matching the run's named analysis and `axis_rad_per_us` matching its exact declared grid.
- `observable` of `coherence_rho12`, `normalized_coherence_rho12`, `absorption_per_rabi` or `poles_rad_per_us`, with `value_units` of `dimensionless`, `us/rad`, `us/rad` or `rad/us` respectively.
- `values` as a numeric array for absorption, or an object with equal-shaped `real` and `imag` arrays for complex observations. Pole arrays have one row per scan point.
- Explicit finite nonnegative `atol` and `rtol` in the reference comparison convention.

The optional comparison report records the reference JSON SHA-256, verified run hashes, the absolute pointwise threshold test, max error, RMSE and error relative to the reference peak. Grid matching, units and complex root matching are checked explicitly. Interpolation or normalization must be declared and performed in the reference preparation if required by the source.

The comparison command syntax is `python -m rydberg_aoa.scripts.compare_literature RUN_DIRECTORY REFERENCE_JSON --output COMPARISON_JSON`. Store comparison outputs outside the completed run and reference file. It exits with status 1 when the numeric acceptance criterion fails.

When a paper reports a contradictory value, retain both the literal source declaration and the independently calculated result in the benchmark evidence. Agreement with a theoretical reference verifies the model implementation. Agreement with an experiment requires measured data, matched apparatus and appropriate uncertainties.

## Schema 3: stationary graphs, optical geometry and temperature

Schema 3 is an additional `mode: "literature"` contract. Schema 2 retains its original stationary four-state spectra and poles. The laboratory and prescribed routes retain the canonical RAQS chain. The new schema supports a rooted tree of effective states with one coherent parent per excited state, including optical branches. Closed coherent loops and time-dependent or reflected multiple drives on the same transition require a different rotating-frame model.

The [Su candidates](../examples/literature003/README.md) illustrate the declaration. `model.fields` declares an angular detuning, wavelength, direction from +z, and a multiplier of the scanned angle for each drive field. All drives sharing a field share its detuning and Doppler shift. Each `model.drives` entry declares a unique name, one-based source/target, field, Rabi amplitude, phase and fixed angular detuning offset. The state indices are ordered with each parent before its child. In the RAQS sign convention, the diagonal of a child equals its parent's diagonal plus the field detuning plus the edge offset. The matrix element `H[target,source]` is `-Omega*exp(i*phase)/2`, in rad/µs, with its Hermitian adjoint. Population jumps, projector dephasing and transit reset retain the schema-2 rate conventions and support the declared basis size. `model.probe_drive` identifies the observed ground-state transition and provides its normalization and optical field.

An `angle_spectrum` analysis specifies `scan_field`, an increasing uniform `scan_rad_per_us` detuning grid, `angles_deg`, an interior `peak_window_rad_per_us`, and `reference_drives_off` (non-probe drives disabled for the optical baseline). All other fields retain their declared detunings. The field direction is `direction_deg + angle_multiplier*angle`. With probe along +z and coupling direction `180-angle`, 0° is counter-propagation and 180° is co-propagation. Wavevectors enter as `Delta_f(v) = Delta_f - k_f·v` and are converted from rad/s to rad/µs once.

The thermal controls are declared in `quadrature`. `temperature_k` and `atom_mass_kg` define the Maxwell standard deviation `sqrt(k_B*T/m)` in each Cartesian direction. The finite domain is `±n_sigma` standard deviations, with normalized quadrature weights; the omitted one-dimensional Gaussian probability is `erfc(n_sigma/sqrt(2))`. A sinh velocity grid with explicitly declared `velocity_scale_ms` resolves near-resonance structure. `initial_nodes` is odd. The `tensor` method integrates both Cartesian components directly. The `convolution` method applies when transverse Doppler shifts affect only the scanned field. It computes the longitudinal average on a padded detuning grid and convolves that complex coherence with Gaussian transverse bin probabilities. The formulas commute with linear ensemble averaging. Both methods check successive velocity and spectral-grid refinements independently against `coherence_atol + coherence_rtol*max(abs(coherence))` and `metric_rtol` for peak height and FWHM. `max_refinements` bounds each refinement loop. A failed gate raises a calculation error. Zero temperature is the stationary zero-velocity limit.

The four-state and graph routes share `resolved_hamiltonian` and `resolved_collapse_ops` for already resolved operators. Their adapters retain the declared frame, basis, population channels, RF phase and transit conventions. The graph adapter uses the reusable `AffineHermitianSteadyState` batch solver. The ordinary scalar and Doppler solvers retain their established algorithms; both affine routes use the same column-stacked diagonal commutator. The graph solver builds the Liouvillian from the declared Hamiltonian and collapse matrices, then expresses it in an orthonormal Hermitian basis. It replaces the ground population equation by a scaled trace-one equation. The batch solver checks the numerical rank of each constrained system and certifies the original generator residual (including its imaginary component), trace, Hermiticity and positivity using the existing NUM-SS-001 tolerances. It does not repair states. Tests compare this route with an independently assembled matrix Lindblad action and QuTiP.

`optical_readout` declares density, effective probe dipole in C m, and path length. The probe phase is removed from the normalized coherence. The complex susceptibility uses the SI conversion `chi=-2*N*mu^2/(epsilon_0*hbar*1e6) * rho_probe/Omega_probe` (Omega in rad/µs). A single Beer-Lambert exponent gives transmission after the coherent thermal average. Optional `overlap.kind: "equal_cylinders"` models two finite identical circular cylinders crossing centrally with the declared diameter and path length. `application: "density"` scales the entire optical density by the overlap fraction, as in the Su manuscript's approximation. `application: "interaction_path"` instead combines the EIT susceptibility over the overlap fraction and the reference susceptibility over the remaining fraction. `kind: "none"` uses the full optical path. The overlap calculation integrates the intersection of rotated rectangular sections through the circular cross-section. This cylinder model does not implement Gaussian beam propagation.

The EIT contrast is transmission minus reference transmission at the same angle and detuning. The maximum in the declared window sets the height; the nearest interpolated half-height crossings define FWHM. Missing crossings and a maximum at the edge of the peak window are calculation errors. Reported relative height is divided by the first declared angle's height, and the spectral merit is relative height divided by FWHM in MHz. The output contains each refined detuning grid and its complex coherence, susceptibility, transmissions and contrast under `angle_<index>_refined_*`, along with the common declared grid for plotting. The `axis_deg`, `peak_height`, `relative_peak_height`, `fwhm_mhz`, `peak_center_mhz`, `overlap_fraction` and `spectral_merit_per_mhz` arrays are indexed in declared angle order. The receipt includes separate velocity and spectral convergence histories.

### Optional Gaussian geometry and velocity axis

For a synthetic study, copy [the Su main-peak profile](../examples/literature003/su2025_main_peak.json) to a new file and label its source assumptions as a new synthetic experiment. Keep the original profile unchanged. Replace `model.optical_readout.overlap` in the copy with this JSON object.

```json
{
  "kind": "gaussian_beams",
  "field": "coupling",
  "probe_waist_m": 0.0003,
  "field_waist_m": 0.00045,
  "offset_m": 0.00005,
  "application": "interaction_path"
}
```

The field must name a declared non-probe field with at least one drive whose Rabi amplitude is positive. The positive waists are the radii at which intensity falls to 1/e² of its axial value. The nonnegative offset is the separation outside the plane of the beam axes. The fraction is the absolute normalized intensity of the other field averaged with probe-intensity weighting over the fixed probe path. Select `density` to scale optical density or `interaction_path` to combine the EIT and reference path contributions. This approximation omits diffraction and spatially resolved Rabi-frequency solutions. This synthetic study does not establish a reproduction of Su's measurement.

Optionally add `"velocity_axis_field": "probe"` to an analysis's `quadrature` object. The name must identify an existing field and defines the velocity axis for either `tensor` or `convolution`. Without it the axis remains laboratory +z. For convolution every non-scan field must be collinear with the selected axis at each analysis angle. Tensor integration permits non-collinear fields. Refinement checks and the zero-temperature limit remain applicable.

For a quick cold synthetic control, use the values in [control()](../tests/test_thermal_optical_geometry.py#L24) on the copied Su profile. Set probe and coupling directions to 31° and 211°, and their Rabi amplitudes to 0.1 and 12 rad/µs. Set density to 1e14 m⁻³, angles to [0, 5, 180] degrees, scan start to −60, stop to 60 and count to 121, and peak window to [−40, 40] rad/µs. In quadrature set the velocity axis field to probe, temperature to 0 K, initial nodes to 3 and maximum refinements to 3. Retain the remaining quadrature values and the angle multipliers from the copied profile. These are synthetic control values, not paper data.

Save the edited copy as `synthetic-cold.json` and run it from the repository root with a fresh output directory.

```powershell
python main.py --profile synthetic-cold.json --output-dir outputs/synthetic-cold --no-plots
```

Alternatively import the copy in the GUI and use Advanced structure for these declarations. Inspect spectra, overlap fractions and convergence histories before interpreting peak and width changes. Compare geometry choices at fixed other inputs and numerical tolerances.

In `run_report.json`, each opt-in analysis records the declared `quadrature` and `overlap`, `velocity_axis_field` (null for laboratory +z), per-angle `velocity_axis_directions_deg`, and `field_directions_deg` mapping each field to its actual laboratory directions. It also records `velocity_sigma_ms`, `gaussian_tail_probability_1d`, per-angle `overlap_fraction`, and signed `overlap_relative_angles_deg` as field direction minus probe direction, or null for no overlap. The tail probability is zero at zero temperature and otherwise the nominal omitted one-dimensional Gaussian probability. It is not a spectral error estimate. Existing `quadrature_history` remains available. The separate completion receipt contains the hash manifest for the declared profile and output artifacts.

See [model contract section 8](model-contract.md#8-thermal-averaging-and-optical-beam-geometry) for the physical definitions and limits. Existing declarations retain their meanings and defaults.

### Optional dark population reservoir

Schema 3 can declare one dark reservoir with explicit loss and return rates.
The declared coherent drives and incoherent branches describe the pumping
mechanism. For a reproducible synthetic control, copy the cold geometry
profile described above and constructed by [control()](../tests/test_thermal_optical_geometry.py#L24).
Append `Synthetic A03 dark reservoir control.` to `source.assumptions`
and add this object as `model.population_reservoir`.

```json
{
  "label": "dark",
  "preparation": "ground",
  "initial_population": 0,
  "rate_source": "Synthetic A03 rates for numerical checks only.",
  "loss_rates_per_us": [0, 0.5, 0],
  "return_rates_per_us": [0.2, 0, 0]
}
```

Run the copied profile with the CLI command above, substituting its filename
and a fresh output directory. The values are synthetic and do not establish
experimental agreement. Entries follow `state_labels` order. Loss sends
population from each retained state to the dark state, and return sends it
back to that retained state. Rates are finite and nonnegative in µs⁻¹. Both
total loss and total return must be positive or both zero. In the zero
exchange case the dark state is omitted and the original numerical route is
used. Preparation is ground with zero initial external population. Transit
reset acts only within the retained space.

Only unique stationary solutions are supported. The declaration supplies no
transient evolution, implicit branching, renormalization, ARC changes or
irreversible sink. In `run_report.json`, each analysis has
`population_budget.signal` and `population_budget.reference`. Each records
`min_retained_population`, `max_external_population`,
`max_loss_flux_per_us`, `max_return_flux_per_us`,
`max_flux_imbalance_per_us`, `max_budget_error` and `states_checked`
across all solved samples including refinements. See
[model contract section 9](model-contract.md#9-optical-pumping-and-population-accounting)
and the [population tests](../tests/test_open_population.py) for the model
and its checks.

### Experimental angle reference

The existing `compare_literature` CLI also accepts reference schema 2 for a completed schema-3 run. Declare `source` (`title`, `location`, `method`), `analysis`, `observable`, `value_units`, `axis_deg`, `values`, `value_uncertainty`, `angle_uncertainty_deg`, `normalization_angle_deg`, `max_interpolation_gap_deg`, `uncertainty_multiplier`, `atol` and `rtol`. The supported observables and units are peak/relative peak height or overlap fraction (dimensionless), FWHM and peak center (MHz), and spectral merit (1/MHz). Units and normalization angle must match. The comparison linearly interpolates the saved angle curve and rejects extrapolation, including the full angle uncertainty interval. The declared maximum interpolation gap prevents comparisons across widely separated angle groups. It reports nominal residuals and the distance from the reference value to the range of the interpolated curve within `uncertainty_multiplier * angle_uncertainty_deg`. The declared value budget is `atol + rtol*abs(reference) + uncertainty_multiplier*value_uncertainty`. Passing this criterion establishes agreement only with the supplied reference and its declared uncertainty convention.

The [versioned scientific model interface](model-contract.md) records the relationship between Literature and ordinary RAQS routes and the proposed shared semantics for subsequent development.

## Pinned benchmarks with reference schema 3

Use this format for new comparisons against theory, measurements or digitized
figures. The reference schema is independent of the **profile** schema. It
works with completed Literature profiles 2 and 3. Reference schemas 1 and 2
and the Shi equation adapter keep their original commands and decisions.

```powershell
python -m rydberg_aoa.scripts.compare_literature RUN_DIRECTORY REFERENCE_JSON --benchmark BENCHMARK_JSON --output REPORT_JSON
```

The Python entry point is
`compare_reference_data(run_directory, reference_path, benchmark_path=...)`
in [literature_comparison.py](../rydberg_aoa/simulation/literature_comparison.py).
It verifies the completed receipt and artifacts before reading the saved curve.
The [benchmark comparator](../rydberg_aoa/simulation/reference_benchmark.py)
does no model fitting, solving or unit conversion. The CLI returns 0 for
agreement at every point, 1 for a completed comparison with a mismatch,
and 2 for invalid declarations. Keep the report outside the inputs and run.

### Prepare two JSON files

1. **Reference data.** Supply exactly `schema_version` (3), `source`, `analysis`,
   `observable`, `value_units`, `axis`, `normalization`, `values` and `uncertainty`.
   Give the source a `kind` of `theory`, `measured` or `digitized` and nonempty
   `title`, `location` (citation and figure or equation), `method` and
   `limitations`. Record extraction, conversions and any calibration in the
   method. Identify the saved analysis by name.
2. **Benchmark policy.** Pin the exact bytes of the profile and reference
   with lowercase SHA-256 digests. Supply exactly `schema_version` (1),
   nonempty string `id` and `revision`, `profile_sha256`, `reference_sha256`,
   `alignment`, `atol` (observable units) and `rtol` (dimensionless).
   Review and version the policy separately. Regenerating pins from an
   unreviewed input defeats the integrity check. Neither file supplies
   simulation settings or solver tolerances. The policy controls only
   comparison against the saved result.

The axis object contains `name`, `units` and unique, finite `values`. Additional
identifiers in the table are required where shown. Each real observation
occupies one entry of `values`. For complex data use an object containing
equal-shaped `real` and `imag` arrays. Normalization is an object containing
`kind` and, for `first_peak`, the first declared `angle_deg`. It identifies
the quantity already stored. Apply the same convention to reference values
and their bounds before comparison.

| Saved observable | Axis and identifiers | Value units | Normalization kind |
| --- | --- | --- | --- |
| `coherence_rho12` (complex) | Profile sweep name, rad/us | dimensionless | none |
| `normalized_coherence_rho12` (complex), `absorption_per_rabi` | Profile sweep name, rad/us | us/rad | probe_rabi |
| `poles_rad_per_us` (complex) | rf_rabi, rad/us, plus `pole_axis` matching the profile | rad/us | none |
| `peak_height`, `overlap_fraction` | crossing_angle, deg | dimensionless | none |
| `relative_peak_height`, `spectral_merit_per_mhz` | crossing_angle, deg | dimensionless, 1/MHz respectively | first_peak |
| `fwhm_mhz`, `peak_center_mhz` | crossing_angle, deg | MHz | none |
| `normalized_coherence`, `background_normalized_coherence` (complex) | field_detuning, rad/us, plus `scan_field` and exact `angle_deg` | us/rad | probe_rabi |
| `susceptibility` (complex), `transmission`, `reference_transmission`, `contrast` | field_detuning, rad/us, plus `scan_field` and exact `angle_deg` | dimensionless | none |

Graph spectra use the common saved detuning grid at the selected angle.
Angular metrics use the refined spectra. Pole rows contain two coupling
or three probe roots. Each predicted row is permuted to minimize the
largest complex distance to the reference row. This does not track branches.

### Alignment, uncertainty and decision

- `{"method":"exact"}` requires the entire ordered grid and zero axis bounds.
  Poles require this method and theoretical data with no uncertainty.
- `{"method":"linear","max_gap":2}` samples the simulation at the reference
  coordinates, interpolating real and imaginary parts separately. Choose a
  positive maximum gap in axis units. The full horizontal uncertainty interval
  must stay in the simulated domain and avoid gaps larger than this limit.
  An exact knot alone uses no gap. Reference order is preserved.
- For an analytic identity use `{"kind":"none","basis":"Exact equation"}`.
  Otherwise use `{"kind":"bounds","basis":"Reading limits","axis":[...],"value":[...]}`
  with one absolute nonnegative half-width per coordinate and value, in
  their respective units. State the origin of the bounds. For complex
  values use a magnitude radius and zero axis uncertainty. Measured and
  digitized data require explicit bounds. No probability distribution,
  correlations, confidence level or interpolation accuracy are inferred.

The report gives signed or complex `residual = predicted - reference`,
absolute errors, maximum and RMSE at nominal coordinates. For real data
with horizontal uncertainty, `predicted_min` and `predicted_max` include both
endpoints and every interior knot. `distance_to_band` is the distance from
the observation to this interval, or the absolute error for a point.
An entry passes when this distance is at most
`atol + rtol * abs(reference) + value_bound`. Inspect `accepted` alongside
the nominal residual. A small distance can coexist with a large nominal error.

The report preserves the policy, hashes, source, assumptions and run evidence.
Use `numerical_evidence` to check the original backend diagnostics or final
quadrature refinements. These are separate from the comparison budget.
A mismatch alone cannot distinguish interpolation, extraction, calibration
and model errors. Agreement with a digitized curve remains exploratory.

### Reproduce the Su shared-angle comparison

Run the following Python from the repository root to prepare both pairs of
files from the [registry](benchmark-registry.json) and verified source CSV.
The six profile angles are compared directly. Percentage points are converted
to fractions. Zero extra tolerance tests only the visual reading bounds.

```python
import csv
import json
from pathlib import Path
from rydberg_aoa.simulation.run_receipt import digest, write_json

out = Path("outputs")
out.mkdir(exist_ok=True)
registry = json.loads(Path("docs/benchmark-registry.json").read_text(encoding="utf-8"))
su = next(b for b in registry["benchmarks"] if b["id"] == "su2025")
meta = su["comparison"]
profile = next(p for p in su["profiles"] if p["path"] == meta["profile"])
for asset in (profile, su["reference_data"]):
    if digest(asset["path"]) != asset["sha256"]:
        raise ValueError("Unexpected benchmark input")
doc = json.loads(Path(profile["path"]).read_text(encoding="utf-8"))
angles = next(a["angles_deg"] for a in doc["analyses"] if a["name"] == meta["analysis"])
with open(su["reference_data"]["path"], encoding="utf-8", newline="") as stream:
    rows = {float(r[meta["axis_column"]]): r for r in csv.DictReader(stream)}

for name, field in meta["observables"].items():
    data = out / f"{name}.json"
    write_json(data, {
        "schema_version": 3, "analysis": meta["analysis"], "observable": name,
        "source": {"kind": meta["source_kind"], "title": "Su et al. (2025)",
                   "location": su["source_doi"] + " Fig. 2", "method": su["reference_method"],
                   "limitations": meta["uncertainty"]},
        "axis": {"name": "crossing_angle", "units": "deg", "values": angles},
        "value_units": field["units"], "normalization": field["normalization"],
        "values": [float(rows[a][field["column"]]) * field["scale"] for a in angles],
        "uncertainty": {"kind": "bounds", "basis": meta["uncertainty"], "axis": [0] * len(angles),
                        "value": [float(rows[a][field["bound_column"]]) * field["scale"] for a in angles]}
    })
    write_json(out / f"{name}-benchmark.json", {
        "schema_version": 1, "id": "su2025-" + name, "revision": "1",
        "profile_sha256": profile["sha256"], "reference_sha256": digest(data),
        "alignment": {"method": meta["alignment"]}, "atol": 0, "rtol": 0
    })
```

Run the profile once in a fresh directory, then run each comparison separately.

```powershell
python main.py --profile examples/literature003/su2025_main_peak.json --output-dir outputs/m03-su --no-plots
python -m rydberg_aoa.scripts.compare_literature outputs/m03-su outputs/fwhm_mhz.json --benchmark outputs/fwhm_mhz-benchmark.json --output outputs/fwhm_mhz-report.json
python -m rydberg_aoa.scripts.compare_literature outputs/m03-su outputs/relative_peak_height.json --benchmark outputs/relative_peak_height-benchmark.json --output outputs/relative_peak_height-report.json
```

Expect exit 1 for both comparisons with the published main-peak profile.
In particular, the width near 175° exceeds the reading bound.
See the [shared-angle evidence](../examples/literature003/su2025_fig2_comparison.md)
for the source limitations. The [Shi equation comparison](../examples/literature002/README.md)
retains its own finite-probe and pole criteria.


### Jing 2020 resonant LO equation benchmark

The [Jing et al. (2020)](https://doi.org/10.1038/s41567-020-0918-5) benchmark compares the cold, resonant, LO-only response at finite probe against Methods Eqs. (3)–(5). Its `resonant_lo` analysis compares `absorption_per_rabi` in us/rad at 18 positive `rf_rabi` points in rad/us on the exact grid, with `atol = 1e-12` us/rad and `rtol = 0`. The result tests the theoretical equation at fixed nominal parameters.

Use the [profile](../examples/literature004/jing2020_resonant_lo.json), [reference](../examples/literature004/reference.json), [benchmark policy](../examples/literature004/benchmark.json), [manifest](../examples/literature004/manifest.json), [execution guide](../examples/literature004/README.md), and [evidence review](../examples/literature004/evidence_review.md).

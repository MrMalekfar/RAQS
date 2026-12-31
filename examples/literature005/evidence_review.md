# Evidence review for the Shylla Cs EIT linewidth comparison

## What was compared

The observable is the width of the RF-off EIT peak on the coupling detuning
axis, in MHz. The six settings are the experimental coupling Rabi frequencies
divided by 2π. No point was interpolated, excluded, shifted or used to tune
an atomic parameter. The model uses the fixed probe setting Ωp/2π = 3 MHz.

[Shylla et al., preprint v1](https://arxiv.org/pdf/2509.15463v1),
pp. 1–2, Sec. II and Fig. 1 give the apparatus, effective matrix elements
and linewidths. Section III identifies RF-off spectra of both fine-structure
lines. The Fig. 2(a) and Fig. 4(a) captions and the NIST data file identify
a coupling sweep. A sentence on p. 3 reverses the order of the two panels.
We follow the captions and data columns. Page 3 describes Lorentzian EIT
fits but does not establish the exact fit window and weights used here.

## Measured reference

The data come from the [National Institute of Standards and Technology (NIST), mds2-3951](https://catalog.data.gov/dataset/dataset-in-support-of-publication-sensitivity-comparison-of-rydberg-atom-based-radio-frequ).
The [original CSV](https://data.nist.gov/od/ds/mds2-3951/FIG4a_EIT_ION_WidthandAmplitude_with_CouplingRabiFrequency.csv) contains the widths from experimental fits.
On 2026-12-31 we verified its exact SHA-256 against the value recorded in the
[manifest](manifest.json), selected columns 1–3 in all six rows, renamed the
headings and wrote [reference.csv](reference.csv) as UTF-8 with LF endings.
Numeric text is unchanged. The other columns include ionization data and
are outside this comparison. See the [NIST data terms](https://www.nist.gov/open/license).
The supplied standard deviations describe individual fits. They do not cover
laser calibration, model error or the full experimental uncertainty budget.

## Apparatus and assumptions

- Counter-propagating 852 and 510 nm beams in a 5 cm Cs cell. The
  [profile](shylla2025_cs_eit.json) retains 6S₁/₂ (F=4), 6P₃/₂ (F′=5)
  and effective 43D₅/₂. It omits 43D₃/₂, magnetic substructure, RF fields,
  ionization and the readout electronics. The source shows both lines.
  The width table alone does not identify contributions of the weaker line.
- Use the reported probe dipole 2.0214 ea₀. Treat Γ₂/2π = 5.2 MHz and
  Γ₃/2π = 5.1 kHz as population widths. Assign decay to the preceding
  retained level, giving 32.673 and 0.03204 µs⁻¹. This closure is an
  assumption. No independently measured dark-state exchange rates support
  enabling A03. There is no additional pure dephasing or linewidth fit.
- Represent room temperature by 298.15 K. Using [Steck, *Cesium D Line
  Data*](https://steck.us/alkalidata/cesiumnumbers.pdf), p. 3 Eq. (1)
  for the solid and Table 2, take m = 2.20694695096 × 10⁻²⁵ kg and
  log₁₀(P/Torr) = 7.592 − 3999/T. The ideal gas estimate P/(kT) gives
  4.8941 × 10¹⁶ m⁻³. Using all saturated Cs atoms as active atoms ignores
  the hyperfine population fraction and cell-specific density.
- Approximate each reported waist by a constant 1 mm radius. The A02
  Gaussian interaction-path fraction is 1/2 with aligned axes. Fixed
  Rabi frequencies omit transverse saturation. Estimate the transit reset
  rate as mean thermal transverse speed √(πkT/2m) divided by a 2 mm
  diameter, or 0.08558 µs⁻¹. This is a characteristic time approximation.

## Calculation and checks

Run the [guide commands](README.md) from the source tree. The
[comparison](../../rydberg_aoa/scripts/compare_shylla2025.py) verifies
the bundle and calls `parse_run_profile` and `execute_profile` at each
setting. The [stationary graph](../../rydberg_aoa/simulation/graph_literature_execution.py)
averages complex response over thermal velocities before optical readout.
The coupling-off reference is subtracted from transmission. The scan covers
±12 MHz. The primary statistic fits b + a/(1 + 4δ²/w²) to that contrast,
with w the FWHM in MHz, a positive and b free. The model is symmetric
about zero. We use equal weights for samples within ±10 MHz.
The secondary width uses interpolated half-height crossings.

As an independent check on the nominal first case, solving linearly for
a and b at each trial width and minimizing the squared residual over w
gave 3.96091835 MHz versus 3.96091839 MHz from joint least squares.
Changing only the half-window to 8 or 12 MHz gave 4.09304 or 3.87112 MHz.
This sensitivity is separate from the numerical grid check.

## Results

The 2026-12-31 checkout used base `ba27b70`, Python 3.11 and single-threaded
BLAS. Run `python -m rydberg_aoa.scripts.compare_shylla2025 --refine`.
All settings and widths below are in MHz. The first fit uses the nominal
adaptive run. The refined fit and crossings use the second run. Δ is
the refined fitted width minus the NIST width, and s is the quoted fit
standard deviation.

| Ωc/2π | NIST | s | First fit | Refined fit | Crossings | Δ | Δ/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.540 | 4.1294 | 0.309 | 3.961 | 3.933 | 4.128 | −0.196 | −0.63 |
| 1.045 | 4.1880 | 0.369 | 4.213 | 4.207 | 4.228 | +0.019 | +0.05 |
| 1.539 | 4.8385 | 0.223 | 4.327 | 4.319 | 4.442 | −0.520 | −2.33 |
| 2.091 | 5.8067 | 0.263 | 4.443 | 4.435 | 4.470 | −1.371 | −5.21 |
| 2.525 | 6.0668 | 0.272 | 4.578 | 4.573 | 4.491 | −1.494 | −5.49 |
| 2.831 | 7.5822 | 0.367 | 4.700 | 4.698 | 4.769 | −2.884 | −7.86 |

Mean absolute residual is 1.081 MHz and RMS residual is 1.457 MHz.
The model captures the increase with coupling strength but underestimates
the broadening at high drive. The ratios describe the size of the mismatch
relative to individual fit errors. They do not establish a statistical
acceptance interval.

### Numerical resolution

The nominal run starts at 129 velocity nodes and 49 spectral samples.
Simply doubling those starting intervals led to the same terminal
grids for five settings in a preliminary check. At the weakest setting,
going from 193 to 385 spectral points changed the direct crossing width
from 4.011 to 4.131 MHz, exceeding the 1% refinement criterion.

For this reason `--refine` restarts from the nominal terminal counts with
a minimum of 193 initial spectral points. Both axes must refine again.
The physical inputs, half-height algorithm and acceptance criteria remain
fixed. In order of increasing coupling, the nominal runs finish at 1025
velocity nodes and [97, 193, 193, 193, 193, 385] spectral samples. The
second runs finish at 2049 nodes and [769, 385, 1537, 769, 385, 769]
samples. All six meet the separate velocity and spectral criteria.
At the first setting the last spectral metric change is 0.0675%.

The largest absolute shift in the fitted width between the two runs is
0.0277 MHz. This is an empirical sensitivity check, not a bound on the
physical error. At 2.831 MHz the fit changes by 0.002 MHz. Repeating
the independent fit on this final spectrum at half-windows of 8 and
12 MHz gives 4.968 and 4.525 MHz respectively. Neither the tested grid
refinement nor these windows explain the 2.884 MHz discrepancy.
Unmodeled branches, saturation across the beams, active density and
unreported broadening remain possible contributors. This comparison
does not isolate any one cause or establish experimental validation.

The [automated tests](../../tests/test_shylla2025_benchmark.py) check
input identity, units, exact settings, invalid references, analytic fit
recovery, refinement controls and an actual thermal solve. The six-point
study is a separate reproduction command. No generated solver output is
used as a reference.

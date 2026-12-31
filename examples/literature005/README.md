# Shylla (2025) — Cs EIT linewidths

This benchmark compares RF-off Cs EIT linewidths with the six coupling
settings in Fig. 4(a) of [Shylla et al.](https://arxiv.org/abs/2509.15463v1).
It uses the NIST `mds2-3951` data at a fixed 3 MHz probe setting. The
reference widths and their quoted fit standard deviations are in MHz.

## Run

From the repository root, run the first case through the normal pipeline
with a fresh output directory.

```powershell
python main.py --profile examples/literature005/shylla2025_cs_eit.json --output-dir outputs/shylla-first --no-plots
```

You can also open the same profile in the GUI. The profile shows the
first case's direct half-height width. To compare all six settings offline
in a source checkout, run the following command.

```powershell
python -m rydberg_aoa.scripts.compare_shylla2025 --refine
```

The command prints JSON to standard output. Each case includes a nominal
solve. With `--refine`, the second solve starts at the first solve's final
resolution with at least 193 spectral points. Both grids must then refine
again. Use `cases[].refinement.fit.fwhm_mhz` for the comparison in the
[evidence review](evidence_review.md). Omitting the flag runs only the
nominal grids.

The primary width comes from an unweighted, centered Lorentzian plus
constant fitted to the computed contrast within ±10 MHz. Half-height
crossings provide a secondary width. Residuals are signed model minus
observed. The quoted standard deviations describe the reference fits only.
The model uses A02 thermal averaging and Gaussian geometry. The experiment
does not supply the exchange rates required to enable A03.

See [manifest.json](manifest.json) for provenance and [reference.csv](reference.csv)
for the measured widths. This is a comparison with an effective model.
The residuals do not establish experimental validation.

# Su 2025 Figure 2 digitization and RAQS comparison

## Source and extraction

The article is Kevin Su et al., “Two-photon Rydberg EIT resonances in non-collinear beam configurations,” *JOSA B* 42, 757–762 (2025), DOI [10.1364/JOSAB.550937](https://doi.org/10.1364/JOSAB.550937). The publisher states that the data underlying the results are not publicly available. The accessible author manuscript contains Figure 2; Kevin Su's [2025 William & Mary thesis](https://physics.wm.edu/~inovikova/webpage/documents/KevinSu_Thesis.pdf), Figure 3.3, contains the corresponding amplitude and FWHM plot and the extraction-method description.

The CSV is a manual digitization of the red experimental markers, read against the plotted grid. Amplitudes are rounded to whole percent and linewidths to whole MHz. The `*_reading_bound_*` columns describe visual reading uncertainty only; they are not the authors' experimental error bars. Do not treat interpolated values as raw measurements. The original arrays and complete experimental traces are unavailable.

## Shared-angle comparison

The RAQS values below are from `outputs/literature003_su2025_main_peak_refined/simulation_arrays.npz`. Amplitude is normalized to the 0-degree RAQS peak. RAQS FWHM is the interpolated nearest half-height width of its baseline-subtracted calculated contrast.

| φ (deg) | Figure amplitude (%) | RAQS amplitude (%) | Figure FWHM (MHz) | RAQS FWHM (MHz) | RAQS − figure (MHz) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 100 | 100.0 | 10 ± 5 | 10.35 | +0.35 |
| 2 | 45 | 29.5 | 38 ± 5 | 33.23 | −4.77 |
| 5 | 14 | 7.7 | 82 ± 8 | 76.77 | −5.23 |
| 175 | 12 | 6.7 | 70 ± 8 | 85.93 | +15.93 |
| 178 | 23 | 19.8 | 40 ± 5 | 46.19 | +6.19 |
| 180 | 30 | 31.4 | 30 ± 5 | 30.11 | +0.11 |

The figure-read counter-propagating widths rise from about 10 MHz at 0° to about 82 MHz at 5°. Thus the plotted 5° point is near RAQS's 76.8 MHz, and does not support a 30 MHz target. The manuscript/thesis prose says the width “triples” at 5°; that sentence and the plotted points appear inconsistent. This explains the large apparent 5° discrepancy that results from using the prose as the numerical target. The plotted point estimate is approximate, so the authors' arrays are needed to resolve the conflict.

At 175°, the current RAQS model is about 16 MHz (roughly 23%) wider than the figure-read experimental point. At 178°, the excess is about 6 MHz and close to the digitization bound; at 180° the rounded source statement and RAQS agree. This residual is concentrated in the intermediate co-propagating branch, rather than a uniform linewidth offset.

## Likely sources of the remaining difference

1. **Different linewidth estimators.** The source says experimental widths come from Lorentzian fits to measured traces. Current RAQS widths are direct half-height crossings of the calculated contrast. A sensitivity check fitting Lorentzians to the saved RAQS traces shows strong dependence on the chosen fit window: for 5°, fitted widths ranged from about 74 to 109 MHz across ±250 to ±60 MHz windows; for 175°, about 86 to 123 MHz. The paper does not state the fit window or provide traces, so its estimator cannot be reproduced exactly.
2. **Different model calibration and state content.** The current comparison uses the exploratory three-state 45D5/2 effective branch. The source describes a four-state model with 45D3/2 and 45D5/2 branches, and calibrates effective Rabi frequencies against the counter-propagating peak. RAQS's branched control used an illustrative, unmeasured secondary Rabi value; it did not reduce the 175° linewidth. It therefore cannot identify the missing physical parameter.
3. **Overlap scaling is not the linewidth cause.** In RAQS, turning the overlap density scaling off at 5° changes FWHM only from 76.77 to 76.08 MHz while changing peak height more. This agrees with overlap being a stronger amplitude effect. The paper likewise proposes its omitted Gaussian beam intensity profile to explain amplitude deviations, not this co-branch linewidth residual.
4. **Thermal transverse Doppler broadening is captured at 5°.** At 310.15 K and 480 nm, the transverse Doppler Gaussian contribution at 5° has σ ≈ 31.6 MHz and Gaussian FWHM ≈ 74.5 MHz. RAQS's total 5° width is 76.8 MHz and the plotted experimental point is about 82 MHz. This strongly supports thermal transverse velocity as the main broadening mechanism in the counter-propagating scan.

## Assessment

The apparent “RAQS 77 MHz versus experiment 30 MHz at 5°” conflict comes from treating a prose summary as an exact data point. The figure suggests approximately 82 MHz at 5°, close to RAQS. The unresolved issue is a narrower comparison: RAQS overestimates the plotted co-propagating width around 175° by roughly 16 MHz. The strongest immediate audit items are to align the width estimator and fit window, then compare the four-state model using source-calibrated branch strengths. The existing public material does not identify a unique cause for the remaining difference.

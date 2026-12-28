# Evidence review — Literature 3 / Su 2025

## Evidence boundary

The accessed author manuscript (compiled 2024-12-02), the corresponding thesis figure, and final publication metadata (JOSA B 42, 757–762; DOI 10.1364/JOSAB.550937) identify the source. Original measured arrays, experimental traces, and simulation code are unavailable. The source's data statement establishes that measured arrays are not publicly provided. The manifest identifies source locations, profile hashes and declared model assumptions. The text's reference to two optical branches and the printed Eq. (5) matrix disagree on the last coherent edge. The branched candidate follows the text and records the unknown secondary Rabi as an illustrative assumption. The later figure digitization is explicitly approximate and records visual reading bounds separately from source uncertainties.

Run artifacts cited below are under the ignored `outputs/` directory and are not included in the repository. The profiles, source provenance and extracted comparison data needed to reproduce the documented analysis are included.

## Implementation and evidence chain

| Scope | Implementation | Evidence |
| --- | --- | --- |
| Schema and versioning | `config/graph_literature.py::parse_graph_literature`, `config/literature_profile.py` | Strict parse/round-trip tests, Shi v2 regression tests |
| State ordering, phases, offsets, decay | `simulation/graph_literature_execution.py::graph_operators` | Branch topology and independent operator action; tree-to-canonical-chain parity test |
| Stationary density | `GraphStationarySolver.solve` | Full constrained numerical rank; trace, Hermiticity, positivity and original-generator residual checks; independent QuTiP reference |
| Maxwell geometry | `wavevectors`, `velocity_rule`, `thermal_response` | Original collinear shift parity, separate tensor/convolution comparison, independent velocity and spectral refinement |
| Transmission and overlap | `optical_response`, `cylinder_overlap_fraction` | Analytic perpendicular-cylinder volume and collinear symmetry tests; same-coherence no-overlap optical control |
| Spectral metrics | `peak_metrics`, `_angle_analysis` | Refined grids saved; peak height and nearest half-height crossings tested against saved contrast arrays |
| Experiment comparison | `simulation/literature_comparison.py::compare_angle_reference` | Receipt/hash verification, uncertainty/interpolation pass/fail tests, rejection outside domain and across declared maximum gap |

## Completed main-peak calculation

`outputs/literature003_su2025_main_peak_refined/` contains the completed schema-3 run. All five receipt artifact hashes and all five implementation hashes were verified. The CLI completed its scientific outputs and receipt; the blocking interactive figure display was then stopped. `outputs/literature003_su2025_main_peak_figures/` contains a separate replot from verified refined arrays, displaying angle samples as points without joining the unsampled 5–175° interval. `outputs/literature003_su2025_main_peak_evidence.json` records the approximate source anchors, verified run hashes and the optical control using the same coherence. This is a calculation with the declared effective three-state model, not an experiment.

| Angle (deg) | Relative height (counter=1) | FWHM (MHz) | Cylinder overlap fraction |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 10.35 | 1 |
| 2 | 0.295 | 33.23 | 0.559 |
| 5 | 0.0766 | 76.77 | 0.234 |
| 175 | 0.0668 | 85.93 | 0.234 |
| 178 | 0.198 | 46.19 | 0.559 |
| 180 | 0.314 | 30.11 | 1 |

The numerical run certified 5,462,352 stationary density evaluations over the declared refinement history. Maximum trace error 6.66e-16, Hermiticity error zero within the chosen coordinates, minimum eigenvalue -5.65e-16, maximum stationarity residual 2.43e-14 per microsecond. At 0° and 180°, 2049 longitudinal nodes were needed for the declared complex-coherence convergence test. The final spectra used 361 detuning points. At 5°, the no-overlap optical control has relative height 0.143 and FWHM 76.08 MHz. Adding volume scaling reduces the relative height to 0.0766, with a much smaller FWHM change. The collinear widths and relative co-propagating height are close to the manuscript's rounded Fig. 2 statements. A manual digitization of the corresponding published figure now reads about 82 MHz at 5°, close to the RAQS 76.77 MHz result. The prose statement that the width triples at 5° appears inconsistent with the plotted counter-propagating points; the earlier 7.4x model-to-0° ratio should not be read as evidence of a 30 MHz experimental target. Approximate point-by-point comparisons and their visual reading bounds are recorded in [`su2025_fig2_comparison.md`](su2025_fig2_comparison.md) and [`su2025_fig2_digitized.csv`](su2025_fig2_digitized.csv). The public source still lacks measured arrays and a linewidth fit window, so exact reproduction and experimental acceptance remain open. No source uncertainties were fabricated.

## Regression verification

The affected Literature and GUI regression set passed 120 tests. After adding the interpolation gap guard, all 14 graph tests passed again; the additional independent tree-to-canonical-chain equivalence test passed. The separate legacy parser, transit, RF orientation and Doppler affine regression set ultimately has 100 passing cases and four QN-001A skips. Its first attempt encountered read-only ARC database errors/failures and ARC-dependent skips. The affected cases were repeated using a byte-for-byte, process-local temporary copy of the ARC data, without changing the model, fixtures, baselines or tolerances. The recovery selection passed 37 tests with four documented QN-001A skips, including repeated already-passing RF cases. The new graph model does not initialize ARC. The full repository suite was not executed.

## Branched warm control

The full four-state candidate was stopped at approximately 604 CPU seconds, with no numerical receipt (`outputs/literature003_su2025_branched_candidate/interrupted.json`). Its illustrative Rabi parameter is not experimentally calibrated. The same model and original convergence tolerances completed at 5° and 175° in `outputs/literature003_su2025_branched_control/`. The source and five implementation hashes and all completed artifacts were checked. It certified 1,137,928 stationary evaluations with maximum trace error 5.55e-16, minimum density eigenvalue -5.65e-16 and maximum stationarity residual 3.11e-14 per microsecond. Both angles converged with 257 longitudinal nodes and 601 detuning samples. The main-peak widths were 77.79 and 89.93 MHz and the absolute transmission contrasts were 0.01173 and 0.01027, respectively. These results validate execution of the warm two-branch graph, with normalization to 5° for this control. They do not establish the unknown secondary amplitude, final printed Hamiltonian or experimental agreement. The final targeted comparison/graph regression recheck passed 23 tests.

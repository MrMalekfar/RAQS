# Run profile catalog

This catalog gives each curated profile a readable title and a one-line purpose. Use the linked JSON path when importing a profile in the GUI or passing it to `main.py --profile`.

## Read the names first

- `prescribed_` profiles use values declared directly in the file. `experimental_` profiles expose bounded values for an estimation run; the prefix does not mean the file contains measured data.
- `reference` and `control` identify comparison cases. `sweep`, `statistics`, `candidate` and `validation` identify a study or role in a study; check the linked folder README before running these.
- A directory ID such as `noise014` is a project identifier. The directory README supplies the scientific meaning of names that use short technical tokens.
- `design.json`, `manifest.json`, `source_guard.json` and `validation_evidence.json` are study instructions or provenance records, not ordinary run profiles.

## Good starting points

| Readable name | Profile file | What it is for |
|---|---|---|
| Prescribed reference sensor | [lab006/prescribed_reference.json](lab006/prescribed_reference.json) | Small diagnostic run with fixed input values. |
| Bounded near-resonant sensor fit | [lab006/experimental_near_resonant.json](lab006/experimental_near_resonant.json) | Estimates declared bounded inputs near resonance and reports IF/AoA observables. |
| Bounded reference-channel fit | [lab006/experimental_reference.json](lab006/experimental_reference.json) | Checks parameter estimation and channel diagnostics against the reference case. |
| Su 2025 main EIT peak | [literature003/su2025_main_peak.json](literature003/su2025_main_peak.json) | Exploratory single-branch optical angle spectrum; see the Literature 3 README for assumptions. |
| Shi 2021 equation benchmark | [literature002/shi2021.json](literature002/shi2021.json) | Evaluates the declared four-state theoretical spectrum and pole cases. |

## Profile sets

### Atom and scan examples

| Readable name | Profile files | What changes |
|---|---|---|
| Species contract examples, without the temporal-Doppler extension | Rb85: [prescribed](atom001/rb85_prescribed.json), [bounded](atom001/rb85_experimental.json); Rb87: [prescribed](atom001/rb87_prescribed.json), [bounded](atom001/rb87_experimental.json); Cs133: [prescribed](atom001/cs133_prescribed.json), [bounded](atom001/cs133_experimental.json) | Each species pair compares fixed inputs with bounded experimental-mode estimation. |
| Species examples with temporal Doppler declarations | Rb85: [prescribed](atom002/rb85_prescribed.json), [bounded](atom002/rb85_experimental.json); Rb87: [prescribed](atom002/rb87_prescribed.json), [bounded](atom002/rb87_experimental.json); Cs133: [prescribed](atom002/cs133_prescribed.json), [bounded](atom002/cs133_experimental.json) | Same species/mode pairs with an explicit `temporal_doppler` section. |
| Full sensing or uniform/nonuniform sensor scan | Prescribed: [full](lab007/prescribed_full.json), [uniform](lab007/prescribed_uniform_scan.json), [nonuniform](lab007/prescribed_nonuniform_scan.json); bounded: [full](lab007/experimental_full.json), [uniform](lab007/experimental_uniform_scan.json), [nonuniform](lab007/experimental_nonuniform_scan.json) | Fixed-input or bounded-estimation runs, with full settings or the two sensor-position patterns. |

### Doppler and numerical controls

| Readable name | Profile file | What it is for |
|---|---|---|
| Optical Doppler, prescribed inputs | [dop_td001/prescribed_optical_doppler.json](dop_td001/prescribed_optical_doppler.json) | Time-domain optical Doppler averaging with prescribed inputs and declared readout model. |
| Optical Doppler, bounded inputs | [dop_td001/experimental_optical_doppler.json](dop_td001/experimental_optical_doppler.json) | Same family with bounded input estimation. |
| Adaptive Doppler for AoA | [dop_profile001/rb85_adaptive_aoa.json](dop_profile001/rb85_adaptive_aoa.json) | Adaptive thermal averaging for phase/AoA analysis. |
| Adaptive Doppler for IF | [dop_profile001/rb85_adaptive_if.json](dop_profile001/rb85_adaptive_if.json) | Adaptive thermal averaging for the IF-only observable. |
| Sinh-grid scale 1 | [dop_conv001/rb85_sinh_scale1.json](dop_conv001/rb85_sinh_scale1.json) | Transformed Maxwell quadrature with velocity scale 1 m/s and the default ODE order. |
| Sinh-grid scale 2 | [dop_conv001/rb85_sinh_scale2.json](dop_conv001/rb85_sinh_scale2.json) | Same quadrature control with velocity scale 2 m/s. |
| Sinh-grid scale 1, ODE order 2 | [dop_conv001/rb85_sinh_scale1_order2.json](dop_conv001/rb85_sinh_scale1_order2.json) | Scale 1 with the BDF maximum order explicitly set to 2. |
| Sinh-grid scale 2, ODE order 2 | [dop_conv001/rb85_sinh_scale2_order2.json](dop_conv001/rb85_sinh_scale2_order2.json) | Scale 2 with the BDF maximum order explicitly set to 2. |
| ODE accuracy profiles by species | Rb85: [prescribed](num_ode002/rb85_prescribed.json), [bounded](num_ode002/rb85_experimental.json), [warm](num_ode002/rb85_bounded_warm.json); Rb87: [prescribed](num_ode002/rb87_prescribed.json), [bounded](num_ode002/rb87_experimental.json), [warm](num_ode002/rb87_bounded_warm.json); Cs133: [prescribed](num_ode002/cs133_prescribed.json), [bounded](num_ode002/cs133_experimental.json), [warm](num_ode002/cs133_bounded_warm.json) | Explicit ODE controls for each species; warm profiles are prescribed bounded-warm cases, not experimental-mode fits. |

### Readout noise, drive noise, and detection studies

In paired directories, the prescribed and experimental-mode profiles hold the same study setup while differing in whether values are fixed or estimated within bounds.

| Readable name | Profile files | What it is for |
|---|---|---|
| Gaussian readout noise | [noise002/prescribed_gaussian.json](noise002/prescribed_gaussian.json), [noise002/experimental_gaussian.json](noise002/experimental_gaussian.json) | Baseline Gaussian readout perturbation. |
| Repeated Gaussian campaign | [noise003/prescribed_campaign.json](noise003/prescribed_campaign.json), [noise003/experimental_campaign.json](noise003/experimental_campaign.json) | Repeated-trial readout-noise campaign. |
| PIN detector noise | [noise004/prescribed_pin.json](noise004/prescribed_pin.json), [noise004/experimental_pin.json](noise004/experimental_pin.json) | Shot/electronic detector readout model. |
| RF drive noise | [prescribed RF](noise005/prescribed_rf.json), [bounded RF](noise005/experimental_rf.json), [prescribed RF + PIN](noise005/prescribed_rf_pin.json) | RF source/drive fluctuations; the third profile adds PIN readout noise. |
| Laser frequency noise | [prescribed laser frequency](noise006/prescribed_laser_frequency.json), [bounded laser frequency](noise006/experimental_laser_frequency.json), [prescribed laser + PIN](noise006/prescribed_laser_pin.json) | Probe/coupling laser frequency fluctuations; the third profile adds PIN readout noise. |
| Probe RIN | [prescribed RIN](noise007/prescribed_rin.json), [bounded RIN](noise007/experimental_rin.json), [prescribed RIN + PIN](noise007/prescribed_rin_pin.json) | Probe relative-intensity noise; the third profile adds PIN readout noise. |
| Noise-strength sweeps | [noise008/prescribed_rin_sweep.json](noise008/prescribed_rin_sweep.json), [noise008/prescribed_readout_sweep.json](noise008/prescribed_readout_sweep.json), [noise008/experimental_rin_sweep.json](noise008/experimental_rin_sweep.json) | Probe RIN versus phase/AoA error and readout-noise sensitivity across declared strengths. |
| Readout-noise Monte Carlo statistics | [noise009/prescribed_readout_statistics.json](noise009/prescribed_readout_statistics.json) | Repeated-trial uncertainty for the readout-noise sweep. |
| Coupled time/grid convergence | [noise010/prescribed_grid_convergence.json](noise010/prescribed_grid_convergence.json), [noise010/experimental_grid_convergence.json](noise010/experimental_grid_convergence.json) | Checks coupled temporal-step and Ornstein–Uhlenbeck grid effects. |
| IF readout SNR and phase | [noise011/prescribed_if_study.json](noise011/prescribed_if_study.json), [noise011/experimental_if_study.json](noise011/experimental_if_study.json) | IF-stage readout SNR and relative-phase study. |
| Deterministic field responsivity | [noise012/prescribed_field_response.json](noise012/prescribed_field_response.json), [noise012/experimental_field_response.json](noise012/experimental_field_response.json) | Sweeps the RF signal field to measure deterministic IF response. |
| PIN signal versus null | [prescribed signal](noise013/prescribed_signal_pin.json), [prescribed null](noise013/prescribed_null_pin.json), [bounded signal](noise013/experimental_signal_pin.json), [bounded null](noise013/experimental_null_pin.json) | Signal-present and null-reference detector runs. Keep the signal/null pair together. |
| IF detection with independent null | [noise014/prescribed_detection_pin.json](noise014/prescribed_detection_pin.json), [noise014/experimental_detection_pin.json](noise014/experimental_detection_pin.json) | Calibrates on an independent null reference and evaluates detection at declared field levels. |
| Sampled detection sensitivity | [noise015/prescribed_sampled_sensitivity_pin.json](noise015/prescribed_sampled_sensitivity_pin.json), [noise015/experimental_sampled_sensitivity_pin.json](noise015/experimental_sampled_sensitivity_pin.json) | Adds a separate sampled-field refinement to the detection study. |
| Detection numerical validation | [noise016/prescribed_numerical_validation_pin.json](noise016/prescribed_numerical_validation_pin.json), [noise016/experimental_numerical_validation_pin.json](noise016/experimental_numerical_validation_pin.json) | Repeats detection under tighter ODE and output-grid settings. |
| Operating-point pilot and held-out candidate | [prescribed pilot](noise018/prescribed_operating_points.json), [bounded pilot](noise018/experimental_operating_points.json), [prescribed validation](noise018/prescribed_candidate_validation.json), [bounded validation](noise018/experimental_candidate_validation.json) | First compares declared probe detunings/cell lengths, then validates detection at a chosen candidate. The two stages are separate. |

### Literature and radiative controls

| Readable name | Profile file | What it is for |
|---|---|---|
| Holloway 2014, 1.7 GHz case | [literature001/holloway2014_17ghz.json](literature001/holloway2014_17ghz.json) | Literature-related RF/EIT operating point. |
| Holloway 2014, 6.8 GHz case | [literature001/holloway2014_68ghz.json](literature001/holloway2014_68ghz.json) | Second declared operating point. |
| Holloway 2014, 10.4 GHz case | [literature001/holloway2014_104ghz.json](literature001/holloway2014_104ghz.json) | Third declared operating point. |
| PSN 2026 π-channel proxy | [literature001/psn2026_pi_channel_proxy.json](literature001/psn2026_pi_channel_proxy.json) | Explicit channel proxy for a literature-style case, not a complete reproduction. See `literature001/manifest.json`. |
| Shi 2021 theory benchmark | [literature002/shi2021.json](literature002/shi2021.json) | Four-state analytic spectrum and pole comparison; see [literature002/README.md](literature002/README.md). |
| Jing 2020 resonant LO theory benchmark | [literature004/jing2020_resonant_lo.json](literature004/jing2020_resonant_lo.json) | Cold finite-probe resonant LO-only response; see [literature004/README.md](literature004/README.md). |
| Su 2025 main branch | [literature003/su2025_main_peak.json](literature003/su2025_main_peak.json) | Effective three-state main 45D5/2 branch. |
| Su 2025 two-branch candidate | [literature003/su2025_branched_candidate.json](literature003/su2025_branched_candidate.json) | Four-state branch candidate with an explicitly illustrative secondary Rabi value. |
| Su 2025 two-angle solver control | [literature003/su2025_branched_control.json](literature003/su2025_branched_control.json) | Same branched candidate restricted to 5° and 175° to exercise the solver at non-collinear angles. |
| Prepared internal-state radiative model | [relax002/prescribed_prepared_internal.json](relax002/prescribed_prepared_internal.json), [relax002/experimental_prepared_internal.json](relax002/experimental_prepared_internal.json) | Compares prescribed versus bounded-input execution with the selected internal spontaneous E1 model. |

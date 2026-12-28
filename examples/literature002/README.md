# Shi (2021) theoretical EIT–AT benchmark

This profile exercises the four-state model of Meng Shi, Yuechun Jiao and Jianming Zhao, *Pole analysis of EIT-AT spectrum with Rydberg atoms*, Optics Express 29(23), 37253–37261 (2021). The benchmark covers the analytic probe coherence and complex detuning poles described in the article. Its evidence scope is theoretical equation verification. [DOI](https://doi.org/10.1364/OE.440103) · [Full article](https://laserspec.sxu.edu.cn/docs/2021-11/dee5c9a553394a0a9848db82c37d0287.pdf)

## Executing the case

From the repository root, using the Python environment with the installed project requirements:

```powershell
python main.py --profile examples/literature002/shi2021.json --output-dir outputs/shi2021
python -m rydberg_aoa.scripts.compare_shi2021 outputs/shi2021 --output outputs/shi2021-comparison.json --figure-dir outputs/shi2021-figures
```

The comparison command verifies the completed receipt and all artifact hashes. It independently checks the stored density matrices by applying the article's master equation in matrix form, then compares complex normalized coherence and matched roots to the separate implementation of Eqs. (4)–(5). Its JSON reports discrepancies with the paper's quoted pole thresholds separately from the numerical equation comparison. The optional figure directory receives a numerical/reference overlay and absolute complex-error curves.

## Model and source assumptions

The simulated basis has four effective states. Section 2 presents an illustrative Cs-133 ladder including 52D5/2 and 53P3/2. Magnetic sublevels, the cell path length, probe intensity and an absolute applied RF field are unspecified. These quantities are unnecessary for evaluating the abstract equations. The profile uses only declared Rabi frequencies, detunings and effective rates. The three population jumps are those in Eq. (3), including the effective transition from state 4 to state 3. In the actual Cs ladder, 53P3/2 has lower energy than 52D5/2, so the final phenomenological jump cannot be interpreted as physical spontaneous emission on that RF edge. This benchmark uses the separate literature mode to preserve the physical model's energy-direction rules.

The paper specifies a weak-probe limit and neglects Doppler broadening. We set the probe Rabi frequency divided by 2π to 0.0001 MHz. Two companion analyses at 0.001 and 0.01 MHz check numerical approach to the linear limit. Eq. (4) fixes the Rabi half-factor convention. The paper's description after Eq. (3) repeats the label Gamma2 for its last decay rate. We interpret that rate as Gamma4 and record this assumption in the profile. Effective rates are converted from the paper's stated products of 2π and cyclic frequencies to reciprocal microseconds. The coherence damping rates are half these population rates.

| Quantity | Value in the model |
| --- | ---: |
| Gamma2 (µs⁻¹) | 37.6991118431 |
| Gamma3 (µs⁻¹) | 0.0188495559 |
| Gamma4 (µs⁻¹) | 0.0125663706 |
| Coupling Rabi (rad/µs) | 37.6991118431 |
| Microwave Rabi, Fig. 2 (rad/µs) | 10.0530964915 |
| Microwave Rabi, Fig. 5 (rad/µs) | 50.2654824574 |
| Fixed optical detuning, Fig. 5 (rad/µs) | 3.1415926536 |

Zero-RF spectra, the Fig. 2 probe/coupling scans, the corresponding positive fixed detuning in Fig. 5, and the Fig. 3–4 and Fig. 6–7 pole studies use declared numerical sampling grids. Exact source numerical grids and raw published curves are unavailable. All model choices and provenance appear in [the manifest](manifest.json).

## Reference observable and threshold discrepancy

The paper labels its upper-right matrix element rho21. RAQS labels this element rho12 and uses the opposite overall real Hamiltonian sign. For the real drives in the profile, the two coherences are conjugates. The reference compares complex rho12/Omega_p and its negative imaginary part (absorption per Rabi) in the RAQS convention. The source does not establish a calibrated optical transmission curve or an experimental sensor sensitivity.

For a coupling-detuning scan at zero probe and RF detunings, Eq. (5) yields a quadratic proportional to `(x - i*a)(x - i*b) - Omega_rf**2/4`. Here `a = Gamma3/2 + Omega_c**2/(2*Gamma2)` and `b = Gamma4/2`. The coalescence condition is `Omega_rf = abs(a-b)`. With the printed parameters, the critical Rabi frequency divided by 2π is 3.0005 MHz. The reported value is 0.86 MHz. For the probe-detuning scan, writing its cubic denominator in a purely imaginary detuning yields a positive depressed-cubic linear coefficient for all real RF amplitudes at the same parameters. Two poles cannot coalesce on that axis at the reported 0.88 MHz. These discrepancies remain part of the evidence record. The benchmark fixes the reported parameters and tests the equations directly.

The spectrum acceptance bound of 5×10⁻⁹ µs/rad at the base probe is an absolute complex-coherence error budget. The finite-probe controls scale that bound quadratically and require error reductions consistent with the leading weak-probe correction. Pole comparison matches unordered complex roots and uses an absolute 2×10⁻⁶ rad/µs tolerance that accounts for double-root conditioning. The source's real-axis absorption extrema and complex denominator roots are separate quantities.

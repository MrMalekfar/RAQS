# Jing (2020) — resonant absorption versus microwave drive

This example tests a finite optical probe in a four-state Rydberg ladder.
It sweeps the local oscillator (LO) amplitude with the microwave signal off.
The comparison target is the **cold stationary equation** in
[Jing et al., Nature Physics 16, 911–915 (2020)](https://doi.org/10.1038/s41567-020-0918-5),
[Methods, PDF page 6, Eqs. (3)–(5)](https://laserspec.sxu.edu.cn/docs/2020-09/6f9a83e33f82405caa24290a90e1a35f.pdf#page=6).
The probe is strong enough for saturation to matter.

## Run and compare

From the repository root, use a fresh run directory. Only
[jing2020_resonant_lo.json](jing2020_resonant_lo.json) is a run profile.

```powershell
python main.py --profile examples/literature004/jing2020_resonant_lo.json --output-dir outputs/jing2020 --no-plots
python -m rydberg_aoa.scripts.compare_literature outputs/jing2020 examples/literature004/reference.json --benchmark examples/literature004/benchmark.json --output outputs/jing2020-comparison.json
```

Open `outputs/jing2020-comparison.json`. Check `comparison.passes`, the
18 signed residuals (simulation minus reference) and
`numerical_evidence.stationary_states_certified`. At sample 7 the
absorption should reach one quarter of its asymptote, at sample 10 one
half. Both are sampled directly. The first is also the point of maximum
slope with respect to LO Rabi frequency in this ideal model.

[reference.json](reference.json) holds equation values, [benchmark.json](benchmark.json)
pins inputs and the comparison budget, and [manifest.json](manifest.json)
records provenance. The [evidence review](evidence_review.md) gives observed
errors and the independent density check. Changing the profile bytes or
reference requires a separately reviewed benchmark revision.

## Map the paper to RAQS

Use the effective basis in Fig. 1a and Methods, in order
`6S1/2 F=4, 6P3/2 F=5, 47D5/2, 48P3/2` of Cs. No magnetic sublevel
or ARC-derived channel is inferred. The optical drives use the central
values from the experimental description on PDF page 6, held fixed in
the cold equation. The paper quotes 5.7 ± 0.6 MHz and 0.97 ± 0.12 MHz
for the probe and coupling Rabi frequencies divided by 2π.

| Symbol | Profile input | Value |
| --- | --- | --- |
| p | Probe Rabi frequency | 2π × 5.7 rad/µs |
| c | Coupling Rabi frequency | 2π × 0.97 rad/µs |
| g | Population loss from state 2 to state 1 | 2π × 5.2 µs⁻¹ |
| L | Local microwave Rabi frequency | x Γ rad/µs, with x from the manifest |

The source reports **g/(2π)** in MHz, hence the factor 2π for this
particular population rate. The coherence damping due to this jump is
g/2. All detunings vanish, so the declared RF detuning sign has no effect.
Eq. (5) takes both upper decays to zero. There is no velocity average,
transit reset, pure dephasing or time-dependent signal in this limit.

With the signal off, multiplying basis states 2 and 4 by −1 takes the
positive couplings in Eq. (3) to the RAQS convention. The jump changes
sign under the same transformation, leaving its dissipator invariant.
RAQS stores the upper-right coherence, so
`ρ12(RAQS) = −conj(ρ21(paper))`. The comparison uses the positive
absorption per probe Rabi `A = −Im(ρ12)/p`, in µs/rad.

## Reconstruct the reference

Use the ratio of Eq. (5) to its large-LO limit. This removes the optical
susceptibility prefactor. The corresponding RAQS scale follows from the
saturated resonant two-level solution. For the declared inputs,

```text
Γ = p sqrt(2 (c² + p²) / (2 p² + g²)) = 30.5283014624 rad/µs
x = L / Γ
A∞ = g / (g² + 2 p²) = 0.00899375900976 µs/rad
A = A∞ x² / (1 + x²)
```

For each `lo_over_Gamma` entry in the manifest, calculate the axis as
`Γ x` and the value as `A` above. The grid from 0.05 to 10 is a
benchmark choice. No reference value comes from a simulation or a fit.
Γ is an LO amplitude scale, distinct from a detuning linewidth. At L = 0
the lossless fourth state decouples. The analytic limit as L approaches
zero does not establish a unique stationary density at zero.

This checks the static shape and scale at fixed parameters. The quoted
optical uncertainties are not propagated. It cannot certify thermal cell
transmission, an intermediate-frequency response, noise or sensitivity.

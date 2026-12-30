# Jing (2020) — verification evidence

**Scope.** The cold, resonant, signal-off response of [Jing et al.](https://doi.org/10.1038/s41567-020-0918-5),
[Methods, PDF page 6](https://laserspec.sxu.edu.cn/docs/2020-09/6f9a83e33f82405caa24290a90e1a35f.pdf#page=6).
Eq. (3) supplies the coherent couplings, Eq. (4) the dissipation and
Eq. (5) the normalized LO dependence. The [guide](README.md) defines
the sign, saturation scale, sampling and units. See the [manifest](manifest.json)
for the source edition, extraction assumptions and input hashes. No points
were read from a plot.

## Independent check of the full density

The following solution is derived here from stationarity in the RAQS
basis. It provides a control beyond the single observable in Eq. (5).
For p, c, g, L as defined in the guide, solve with trace one and L > 0.

```text
H/ℏ = −1/2 [[0,p,0,0], [p,0,c,0], [0,c,0,L], [0,0,L,0]]
J = sqrt(g) |1><2|
0 = −i[H/ℏ,ρ] + JρJ† − (J†Jρ + ρJ†J)/2
```

With only the 2→1 jump, steady population balance gives
`g ρ22 = −p Im(ρ12)`. Solving the remaining coherence equations and
normalizing yields the following entries, indexed from one.

```text
b = p² / (g² + 2p² + 2p²(p²+c²)/L²)
d = b p²/L²                  e = b (p²+c²)/L²
diag(ρ) = (1−b−d−e, b, d, e)
ρ12 = −i g b/p               ρ13 = −p c b/L²
ρ14 = i c g b/(L p)          ρ24 = −c b/L
ρ23 = ρ34 = 0                ρji = conj(ρij)
```

Thus `g b/p²` recovers the independent absorption reference. The
[regression tests](../../tests/test_jing2020_benchmark.py) check all
matrix entries, the two characteristic amplitudes, the Hermitian backend,
the zero-LO uniqueness failure and the reference and policy hashes.

## Reproduction record

The two commands in the [guide](README.md#run-and-compare) ran on
2026-12-30 with simulation code at `d463ff238c8da1ec6acba891f36006b2546b5467`
and the new revision 1 inputs. Local Windows Python 3.11.0 used NumPy
2.3.4, SciPy 1.16.2 and QuTiP 5.2.1, with OpenBLAS, OMP and MKL thread
counts set to one. No random samples or ARC initialization enter this
calculation. The local package versions are distinct from CI pins.

`execute_profile` dispatched the schema-2 profile to
[`_execute_analysis`](../../rydberg_aoa/simulation/literature_execution.py).
Its direct solve used the [sensor model](../../rydberg_aoa/physics/hamiltonian/create_sensor_model.py)
and [stationary checks](../../rydberg_aoa/utils/validation.py).
[`compare_reference_data`](../../rydberg_aoa/simulation/literature_comparison.py)
verified the completed run and used the exact 18-point grid. Every
absolute residual had to be at most 1e-12 µs/rad, with no relative term,
interpolation or additional uncertainty. This numerical budget is about
1.1e-10 of the asymptote. It has no experimental interpretation.

| Quantity | Observed |
| --- | ---: |
| Accepted samples / certified states | 18 / 18 |
| Maximum absolute residual | 3.47e-18 µs/rad |
| RMS residual | 1.72e-18 µs/rad |
| Minimum constrained rank | 16 of 16 |
| Maximum condition number | 7.39e4 |
| Maximum trace / Hermiticity error | 2.22e-16 / 6.33e-14 |
| Minimum density eigenvalue | 3.58e-4 |
| Maximum stationarity residual / relative residual | 3.27e-15 µs⁻¹ / 1.13e-17 |
| Largest elementwise density error against the formula above | 3.17e-14 |

The direct matrix action above gave maximum Frobenius residuals of
6.14e-15 µs⁻¹ or less for the analytic states and 3.23e-15 µs⁻¹ or less
for the stored states. The saved drives matched the declared axis and
fixed optical inputs and every detuning was zero. The rank check applies
only to sampled positive amplitudes. Grid refinement is unnecessary for
these pointwise identities. No peak or derivative was estimated from a
sampled curve.

The recorded run report SHA-256 was
`7a572b6ffa90b976f97890298aa92731cc205f187ac463ef38dc3ce0994d9046`
and the numerical archive SHA-256 was
`36686d4659436765dccafb842afd65bd1d24ec432d9900f0888776dc8e6ec21a`.
These identify local evidence. Replays use the pinned input hashes and
numerical criteria, since artifact bytes can vary across environments.

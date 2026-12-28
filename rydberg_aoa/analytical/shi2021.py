"""Independent weak-probe reference for Shi, Jiao and Zhao (2021), Eq. (4)–(5).

DOI: 10.1364/OE.440103. The reference is an abstract four-state model with
ladder-index population decay, real drives and no Doppler, pure dephasing or
transit contribution. Frequencies are angular rad/µs; population decay rates
are µs⁻¹. The paper calls its upper-right coherence rho21. RAQS calls that
matrix element rho12 and uses the opposite overall real Hamiltonian sign,
so the responses (and complex detuning poles) are conjugates.
"""

import numpy as np
from numpy.polynomial import Polynomial


def _denominator(omega_c, omega_rf, d2, d3, d4):
    return d2 * (omega_rf**2 - 4 * d3 * d4) + d4 * omega_c**2


def paper_normalized_coherence(omega_c, omega_rf, delta_p, delta_c, delta_rf,
                               decay_rates_per_us):
    """Paper Eq. (4), rho21/Omega_p, for scalar or array-valued real inputs.

    The three decay rates are Gamma2, Gamma3 and Gamma4, in that order. The
    result is the linear-response limit, with units µs/rad. The algebraic
    form avoids a separate division at zeros of the numerator.
    """
    gamma2, gamma3, gamma4 = np.asarray(decay_rates_per_us) / 2
    d2 = np.asarray(delta_p) - 1j * gamma2
    d3 = np.asarray(delta_p) + delta_c - 1j * gamma3
    d4 = np.asarray(delta_p) + delta_c + delta_rf - 1j * gamma4
    return ((omega_rf**2 - 4 * d3 * d4) /
            (2 * _denominator(omega_c, omega_rf, d2, d3, d4)))


def raqs_normalized_coherence(omega_c, omega_rf, delta_p, delta_c, delta_rf,
                               decay_rates_per_us):
    """Reference for conventional RAQS rho12/Omega_p, at real detunings."""
    return np.conj(paper_normalized_coherence(omega_c, omega_rf, delta_p,
                                               delta_c, delta_rf,
                                               decay_rates_per_us))


def paper_pole_polynomial(pole_axis, omega_c, omega_rf, delta_p, delta_c,
                         delta_rf, decay_rates_per_us):
    """Denominator of Eq. (4)–(5), with the nominated detuning as variable.

    The other detunings are held fixed. This is a polynomial in the absolute
    scanned detuning, with degree three for probe and two for coupling. Its
    roots include denominator roots canceled by the numerator at special
    settings such as zero RF drive.
    """
    gamma2, gamma3, gamma4 = np.asarray(decay_rates_per_us) / 2
    variable = Polynomial([0j, 1])
    if pole_axis == 'probe_detuning':
        delta_p = variable
    elif pole_axis == 'coupling_detuning':
        delta_c = variable
    else:
        raise ValueError(f'Shi pole scan axis is unsupported: {pole_axis!r}')
    d2 = delta_p - 1j * gamma2
    d3 = delta_p + delta_c - 1j * gamma3
    d4 = delta_p + delta_c + delta_rf - 1j * gamma4
    return _denominator(omega_c, omega_rf, d2, d3, d4)


def raqs_poles(pole_axis, omega_c, omega_rf, delta_p, delta_c, delta_rf,
               decay_rates_per_us):
    """Unordered complex RAQS detuning denominator roots, in rad/µs."""
    polynomial = paper_pole_polynomial(pole_axis, omega_c, omega_rf, delta_p,
                                       delta_c, delta_rf, decay_rates_per_us)
    return np.conj(polynomial.roots())


def resonant_coupling_coalescence_rabi(omega_c, decay_rates_per_us):
    """Critical RF drive from Eq. (10) at delta_p = delta_rf = 0.

    After dividing the denominator by -4*d2, the quadratic is
    (x - i*a)(x - i*b) - Omega_rf**2/4, with a = Gamma3/2 +
    Omega_c**2/(2*Gamma2), b = Gamma4/2. Its discriminant vanishes at
    Omega_rf = |a-b|. This is a pole criterion, separate from real-axis
    absorption extrema.
    """
    gamma2, gamma3, gamma4 = decay_rates_per_us
    if gamma2 <= 0:
        raise ValueError('Resonant coupling-scan reduction requires positive Gamma2.')
    return abs(gamma3 / 2 + omega_c**2 / (2 * gamma2) - gamma4 / 2)

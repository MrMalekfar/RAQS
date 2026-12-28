"""Check the literature reference against independently constructed equations."""

import json
from pathlib import Path

import numpy as np
import pytest

from rydberg_aoa.analytical.shi2021 import (
    paper_normalized_coherence,
    paper_pole_polynomial,
    raqs_normalized_coherence,
    raqs_poles,
    resonant_coupling_coalescence_rabi,
)
from rydberg_aoa.physics.hamiltonian.create_sensor_model import create_sensor_model
from rydberg_aoa.physics.lindblad.solve_steady_state_direct import solve_steady_state_direct


TAU = 2 * np.pi
RATES = TAU * np.array([6.0, 0.003, 0.002])
COUPLING = TAU * 6.0
PROFILE = Path(__file__).resolve().parents[1] / 'examples/literature002/shi2021.json'


def test_two_level_coherence_conjugation():
    detuning = TAU * np.array([-1., 0., 1.])
    paper = paper_normalized_coherence(0., 0., detuning, 0., 0., RATES)
    raqs = raqs_normalized_coherence(0., 0., detuning, 0., 0., RATES)
    expected = 1 / (2 * detuning - 1j * RATES[0])
    np.testing.assert_allclose(paper, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(raqs, expected.conj(), rtol=1e-13, atol=1e-14)
    assert paper[1].imag > 0 > raqs[1].imag


@pytest.mark.parametrize('delta_p,delta_c,delta_rf,omega_rf', [
    (0., 0., 0., 0.), (0.25, 0., 0., 1.6), (-0.5, 0.2, 0., 8.),
    (0.4, -0.5, 0.3, 1.6),
])
def test_rational_formula_matches_independent_ground_coherence_system(
        delta_p, delta_c, delta_rf, omega_rf):
    dp, dc, drf, mw = TAU * np.array([delta_p, delta_c, delta_rf, omega_rf])
    gamma2, gamma3, gamma4 = RATES / 2
    system = np.array([
        [dp - 1j * gamma2, -COUPLING / 2, 0],
        [-COUPLING / 2, dp + dc - 1j * gamma3, -mw / 2],
        [0, -mw / 2, dp + dc + drf - 1j * gamma4],
    ])
    expected = np.linalg.solve(system, np.array([0.5, 0., 0.]))[0]
    actual = paper_normalized_coherence(COUPLING, mw, dp, dc, drf, RATES)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize('axis,order', [('probe_detuning', 3), ('coupling_detuning', 2)])
def test_pole_denominator_matches_independent_determinant(axis, order):
    omega_rf = TAU * 1.6
    dp, dc, drf = TAU * np.array([0.2, -0.25, 0.1])
    polynomial = paper_pole_polynomial(axis, COUPLING, omega_rf, dp, dc, drf, RATES)
    assert polynomial.degree() == order
    for z in TAU * np.array([1. + 0.2j, -0.5 + 2.j, 0.3 - 0.7j]):
        p = z if axis == 'probe_detuning' else dp
        c = z if axis == 'coupling_detuning' else dc
        matrix = np.diag(np.array([p, p + c, p + c + drf]) - 1j * RATES / 2)
        matrix[0, 1] = matrix[1, 0] = -COUPLING / 2
        matrix[1, 2] = matrix[2, 1] = -omega_rf / 2
        np.testing.assert_allclose(polynomial(z), -4 * np.linalg.det(matrix),
                                   rtol=1e-13, atol=1e-11)
    roots = raqs_poles(axis, COUPLING, omega_rf, dp, dc, drf, RATES)
    np.testing.assert_allclose(polynomial(roots.conj()), 0., rtol=0., atol=1e-8)


def test_coupling_pole_threshold_disagrees_with_reported_value():
    calculated = resonant_coupling_coalescence_rabi(COUPLING, RATES)
    assert calculated / TAU == pytest.approx(3.0005, abs=1e-12)
    roots = raqs_poles('coupling_detuning', COUPLING, calculated, 0., 0., 0., RATES)
    np.testing.assert_allclose(roots / TAU, [-1.50125j, -1.50125j], atol=1e-7, rtol=0.)
    reported = raqs_poles('coupling_detuning', COUPLING, TAU * 0.86, 0., 0., 0., RATES)
    assert abs(reported[0] - reported[1]) / TAU > 2.8


def test_probe_poles_do_not_coalesce_at_reported_weak_rf():
    roots = raqs_poles('probe_detuning', COUPLING, TAU * 0.88, 0., 0., 0., RATES)
    assert np.count_nonzero(np.abs(roots.real) / TAU > 1.) == 2
    # For pure imaginary detuning x=iy, the corresponding cubic in y has
    # depressed-cubic coefficient b-a²/3 > 0 for all real RF amplitudes.
    gamma2, gamma3, gamma4 = RATES / (2 * TAU)
    a = -(gamma2 + gamma3 + gamma4)
    b_min = gamma2 * gamma3 + gamma2 * gamma4 + gamma3 * gamma4 + (COUPLING / TAU)**2 / 4
    assert b_min - a**2 / 3 > 6.


def test_declared_weak_probe_limit_and_finite_probe_control():
    profile = json.loads(PROFILE.read_text(encoding='utf-8'))
    model = profile['model']
    rates = [edge['rate_per_us'] for edge in model['population_jumps']]
    dp, dc, drf = TAU * np.array([0.8, 0., 0.])
    omega_rf = model['rabi_rad_per_us']['rf']
    expected = raqs_normalized_coherence(COUPLING, omega_rf, dp, dc, drf, rates)
    errors = []
    for probe_rabi_mhz in [0.01, 0.001, 0.0001]:
        omega_p = TAU * probe_rabi_mhz
        hamiltonian, collapses, observable = create_sensor_model(
            omega_p, COUPLING, omega_rf, dp, dc, drf, rates, [0., 0., 0.])
        rho, diag = solve_steady_state_direct(hamiltonian, collapses, return_diagnostics=True)
        assert diag['trace_error'] < 1e-12
        assert diag['hermiticity_error'] < 1e-12
        assert np.min(np.linalg.eigvalsh(rho.full())) > -1e-10
        normalized = complex((observable * rho).tr()) / omega_p
        errors.append(abs(normalized - expected))
    assert errors[1] < errors[0] / 50
    assert errors[2] < errors[1] / 50
    assert errors[2] < 1e-8

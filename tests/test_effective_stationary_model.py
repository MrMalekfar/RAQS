"""Explicit four-state population channels and opt-in real stationary solve."""

import json

import numpy as np
import pytest
import qutip as qt

from rydberg_aoa.arc.rf_orientation import resolve_rf_orientation
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.physics.hamiltonian.create_sensor_model import create_sensor_model
from rydberg_aoa.physics.lindblad.solve_steady_state_direct import (
    _hermitian_basis,
    solve_steady_state_direct,
    solve_steady_state_hermitian,
    steady_state_diagnostics,
)


def build(jumps, **options):
    arguments = dict(omega_p=.1, omega_c=5., omega_rf_lo=1.0+2.0j,
                     delta_p=.4, delta_c=.2, delta_rf=.3, gammas=None,
                     dephasing_rates_list=[.01, .02, .03], population_jumps=jumps)
    arguments.update(options)
    return create_sensor_model(**arguments)


def test_explicit_channel_direction_amplitude_and_observable():
    jumps = ((3, 4, .005), (4, 1, .02), (4, 3, 0.), (3, 1, .07), (3, 4, .01))
    h, channels, observable = build(jumps, rf_detuning_sign=-1)
    # The nonadjacent and reversed ladder edges are the explicit operators;
    # the zero-rate jump is omitted and independent same-edge channels sum.
    expected = [(s, t, r) for s, t, r in jumps if r > 0]
    assert len(channels) == len(expected) + 3
    for channel, (source, target, rate) in zip(channels, expected):
        matrix = np.zeros((4, 4))
        matrix[target - 1, source - 1] = np.sqrt(rate)
        np.testing.assert_array_equal(channel.full(), matrix)
    assert h.isherm
    np.testing.assert_allclose(h.full().diagonal(), [0., .4, .6, .3])
    # RF Rabi and the conjugate preserve the canonical Hamiltonian sign.
    assert h[2, 3] == -(.5 + 1.j)
    assert h[3, 2] == -(.5 - 1.j)
    np.testing.assert_array_equal(observable.full(), (qt.basis(4, 1) * qt.basis(4, 0).dag()).full())


def test_zero_population_rate_is_not_replaced_by_a_decay_floor():
    h_zero, jumps_zero, _ = build(((4, 1, 0.),), dephasing_rates_list=[0., 0., 0.])
    h_empty, jumps_empty, _ = build((), dephasing_rates_list=[0., 0., 0.])
    np.testing.assert_array_equal(h_zero.full(), h_empty.full())
    assert jumps_zero == jumps_empty == []


@pytest.mark.parametrize('orientation', [None, resolve_rf_orientation(1e9), resolve_rf_orientation(-1e9)])
def test_explicit_equivalent_channels_preserve_legacy_model_bitwise(orientation):
    rates = (.2, .03, .007)
    direction = -1 if orientation is not None and orientation.is_downward else 1
    rf_jump = (3, 4, rates[2]) if direction == -1 else (4, 3, rates[2])
    jumps = ((2, 1, rates[0]), (3, 2, rates[1]), rf_jump)
    legacy = build(None, gammas=rates, rf_orientation=orientation, transit_rate_per_us=.02)
    explicit = build(jumps, rf_detuning_sign=direction, transit_rate_per_us=.02)
    np.testing.assert_array_equal(legacy[0].full(), explicit[0].full())
    np.testing.assert_array_equal(legacy[2].full(), explicit[2].full())
    assert len(legacy[1]) == len(explicit[1])
    for old, new in zip(legacy[1], explicit[1]):
        np.testing.assert_array_equal(old.full(), new.full())


@pytest.mark.parametrize('jumps,options', [
    (((2, 1, 1.),), {'gammas': (1., 0., 0.)}),
    (((2, 1, 1.),), {'rf_orientation': resolve_rf_orientation(1e9)}),
    (None, {'gammas': (1., 0., 0.), 'rf_detuning_sign': -1}),
    (((2, 1, 1.),), {'rf_detuning_sign': True}),
    (((2, 1, 1.),), {'rf_detuning_sign': 0}),
    (((2, 1, 1.),), {'rf_detuning_sign': '1'}),
    ([(2, 1, 1.)], {}),
    (([2, 1, 1.],), {}),
    (((1, 2),), {}),
    (((True, 1, 1.),), {}),
    (((2., 1, 1.),), {}),
    (((0, 1, 1.),), {}),
    (((2, 5, 1.),), {}),
    (((2, 2, 0.),), {}),
    (((2, 1, -1.),), {}),
    (((2, 1, np.nan),), {}),
    (((2, 1, np.inf),), {}),
    (((2, 1, '1'),), {}),
    (((2, 1, False),), {}),
])
def test_invalid_effective_population_channels_fail(jumps, options):
    with pytest.raises(PhysicsConfigurationError):
        build(jumps, **options)


@pytest.mark.parametrize('dimension', [2, 4, 5])
def test_orthonormal_hermitian_basis_spans_every_hermitian_matrix(dimension):
    basis = _hermitian_basis(dimension)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(dimension**2), atol=1e-14)
    for i in range(dimension**2):
        matrix = basis[:, i].reshape(dimension, dimension, order='F')
        np.testing.assert_array_equal(matrix, matrix.conj().T)
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(dimension, dimension)) + 1j*rng.normal(size=(dimension, dimension))
    matrix = matrix + matrix.conj().T
    vector = matrix.flatten(order='F')
    coordinates = basis.conj().T @ vector
    np.testing.assert_allclose(coordinates.imag, 0., atol=1e-14)
    np.testing.assert_allclose(basis @ coordinates.real, vector, atol=1e-14)


@pytest.mark.parametrize('omega_rf', [0., .002, 2.+1.j])
def test_full_rank_hermitian_solution_matches_both_existing_solvers(omega_rf):
    h, jumps, obs = build(((2, 1, 2*np.pi*6), (3, 2, 2*np.pi*.003),
                            (4, 3, 2*np.pi*.002)), omega_rf_lo=omega_rf,
                          dephasing_rates_list=[0., 0., 0.])
    rho, metrics = solve_steady_state_hermitian(h, jumps, return_diagnostics=True)
    direct = solve_steady_state_direct(h, jumps)
    reference = qt.steadystate(h, jumps)
    np.testing.assert_allclose(rho.full(), direct.full(), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(rho.full(), reference.full(), atol=1e-12, rtol=0.)
    assert abs((obs * rho).tr() - (obs * reference).tr()) < 1e-12
    assert metrics['rank'] == metrics['required_rank'] == 16
    assert metrics['numerically_unique']
    assert metrics['condition_number'] > 1.
    assert metrics['hermiticity_error'] == 0.
    assert metrics['trace_error'] < 1e-12
    assert metrics['min_eigenvalue'] >= -1e-12
    assert metrics['stationarity_residual'] < 1e-12
    json.dumps(metrics, allow_nan=False)


def test_zero_generator_is_rank_deficient_and_condition_is_json_null():
    h = qt.Qobj(np.zeros((4, 4)))
    diagnostics = steady_state_diagnostics(h, [])
    assert diagnostics['rank'] == 1
    assert diagnostics['required_rank'] == 16
    assert not diagnostics['numerically_unique']
    assert diagnostics['condition_number'] is None
    assert diagnostics['smallest_singular_value'] == 0.
    json.dumps(diagnostics, allow_nan=False)
    with pytest.raises(PhysicsCalculationError, match='numerical rank 1/16'):
        solve_steady_state_hermitian(h, [])


def test_legacy_downward_rf_off_has_unresolved_stationary_state():
    h, jumps, _ = build(None, gammas=(32.81496, .0064682, 5.129e-8),
                         rf_orientation=resolve_rf_orientation(-1e9),
                         omega_p=2*np.pi*.01, omega_c=2*np.pi*6, omega_rf_lo=0.,
                         delta_p=-2*np.pi*10, delta_c=0., delta_rf=0.,
                         dephasing_rates_list=[0., 0., 0.])
    rho4 = qt.basis(4, 3).proj()
    np.testing.assert_array_equal(qt.liouvillian(h, jumps).full() @ rho4.full().ravel(order='F'), 0.)
    diagnostics = steady_state_diagnostics(h, jumps)
    assert diagnostics['rank'] < diagnostics['required_rank']
    assert not diagnostics['numerically_unique']
    with pytest.raises(PhysicsCalculationError, match='unique stationary state cannot be resolved'):
        solve_steady_state_hermitian(h, jumps)

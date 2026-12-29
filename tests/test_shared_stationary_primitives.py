"""M02 common operator/affine-solver parity against an independent matrix oracle."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import qutip

from rydberg_aoa.arc.rf_orientation import resolve_rf_orientation
from rydberg_aoa.config.run_profile import load_run_profile
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.physics.hamiltonian.create_sensor_model import create_sensor_model
from rydberg_aoa.physics.lindblad.solve_steady_state_direct import (
    AffineHermitianSteadyState, DetuningAffineSteadyState,
    solve_steady_state_direct, solve_steady_state_hermitian,
)
from rydberg_aoa.simulation.graph_literature_execution import GraphStationarySolver, graph_operators
from rydberg_aoa.simulation.profile_execution import execute_profile

ROOT = Path(__file__).resolve().parents[1]
JUMPS = (0.7, 0., 0.04)
DEPHASING = (0.02, 0., 0.07)
POINTS = np.array([[0.3, -0.5, 0.4], [-0.8, 0.2, -0.3], [0., 0., 0.]])


def matrix_unit(n, target, source):
    matrix = np.zeros((n, n), complex)
    matrix[target, source] = 1.
    return matrix


def collapse_oracle(n, jumps, dephasing, transit):
    # Independently assemble all collapse matrices, including the reset self-jump.
    matrices = [np.sqrt(rate) * matrix_unit(n, target, source)
                for source, target, rate in jumps if rate > 0]
    matrices += [np.sqrt(rate) * matrix_unit(n, i, i)
                 for i, rate in enumerate(dephasing, 1) if rate > 0]
    if transit:
        matrices += [np.sqrt(transit) * matrix_unit(n, 0, i) for i in range(n)]
    return matrices


def lindblad_action(h, channels, rho):
    action = -1j * (h @ rho - rho @ h)
    for c in channels:
        product = c.conj().T @ c
        action += c @ rho @ c.conj().T - (product @ rho + rho @ product) / 2
    return action


def independent_generator(h, channels):
    n = len(h)
    # Column stacking is set independently by constructing every matrix unit.
    return np.column_stack([
        lindblad_action(h, channels, matrix_unit(n, i, j)).ravel(order='F')
        for j in range(n) for i in range(n)
    ])


def check_operator_and_density(h, actual_channels, expected_h, expected_channels, rho):
    np.testing.assert_allclose(h.full(), expected_h, atol=1e-14, rtol=0.)
    assert h.isherm
    assert len(actual_channels) == len(expected_channels)
    for actual, expected in zip(actual_channels, expected_channels):
        np.testing.assert_array_equal(actual.full(), expected)
    oracle = independent_generator(expected_h, expected_channels)
    np.testing.assert_allclose(qutip.liouvillian(h, actual_channels).full(),
                               oracle, atol=1e-14, rtol=0.)
    assert np.linalg.norm(lindblad_action(expected_h, expected_channels, rho)) < 1e-10
    assert abs(np.trace(rho) - 1) < 1e-12
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12, rtol=0.)
    assert np.linalg.eigvalsh(rho).min() >= -1e-12
    reference = qutip.steadystate(qutip.Qobj(expected_h),
                                  [qutip.Qobj(c) for c in expected_channels]).full()
    np.testing.assert_allclose(rho, reference, atol=1e-11, rtol=0.)


def chain_model(rf, jumps, transit):
    return {
        'state_labels': ['g', 'e', 'r1', 'r2'],
        'fields': {name: {} for name in ('probe', 'coupling', 'rf')},
        'drives': [
            {'name': name, 'source': i, 'target': i + 1, 'field': name,
             'rabi_rad_per_us': abs(amplitude), 'phase_rad': float(np.angle(amplitude)),
             'detuning_offset_rad_per_us': 0.}
            for i, (name, amplitude) in enumerate(
                [('probe', .6), ('coupling', 1.4), ('rf', np.conj(rf))], 1)
        ],
        'population_jumps': [{'source': i + 1, 'target': j + 1, 'rate_per_us': rate}
                             for i, j, rate in jumps],
        'dephasing_rates_per_us': DEPHASING,
        'transit_rate_per_us': transit,
        'probe_drive': 'probe',
    }


@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('transit', [0., .12])
@pytest.mark.parametrize('rf', [.8, .8 - .35j])
def test_prepared_effective_and_graph_routes_match_independent_generator(direction, transit, rf):
    orientation = resolve_rf_orientation(direction * 1e9)
    rf_edge = (3, 2) if direction > 0 else (2, 3)
    jumps = [(1, 0, JUMPS[0]), (2, 1, JUMPS[1]), (*rf_edge, JUMPS[2])]
    expected_channels = collapse_oracle(4, jumps, DEPHASING, transit)
    # Graph detuning values already express the signed rotating-frame edge.
    graph_points = POINTS * [1, 1, direction]
    model = chain_model(rf, jumps, transit)
    graph_h, coefficients, graph_ops, _ = graph_operators(model)
    graph_solver = GraphStationarySolver(model)
    graph_states = graph_solver.solve(graph_points)
    assert graph_solver.count == len(POINTS)
    assert graph_solver.metrics['max_trace_error'] < 1e-12

    h0, c0, _ = create_sensor_model(
        .6, 1.4, rf, 0., 0., 0., JUMPS, DEPHASING, transit,
        rf_orientation=orientation,
    )
    # The generalized affine solver is also usable with resolved ordinary
    # operators, without converting their declarations to a graph profile.
    ordinary_coefficients = np.array([[0., 0., 0.], [1., 0., 0.],
                                      [1., 1., 0.], [1., 1., direction]])
    shared_states = AffineHermitianSteadyState(h0, c0, ordinary_coefficients).solve(POINTS)

    for index, (dp, dc, dr) in enumerate(POINTS):
        expected_h = np.array([
            [0., -.3, 0., 0.],
            [-.3, dp, -.7, 0.],
            [0., -.7, dp + dc, -rf / 2],
            [0., 0., -np.conj(rf) / 2, dp + dc + direction * dr],
        ], complex)
        ordinary_h, ordinary_ops, ordinary_observable = create_sensor_model(
            .6, 1.4, rf, dp, dc, dr, JUMPS, DEPHASING, transit,
            rf_orientation=orientation,
        )
        explicit_h, explicit_ops, _ = create_sensor_model(
            .6, 1.4, rf, dp, dc, dr, None, DEPHASING, transit,
            population_jumps=tuple((i + 1, j + 1, rate) for i, j, rate in jumps),
            rf_detuning_sign=direction,
        )
        actual_graph_h = qutip.Qobj(graph_h.full() + np.diag(coefficients @ graph_points[index]))
        direct = solve_steady_state_direct(ordinary_h, ordinary_ops).full()
        hermitian = solve_steady_state_hermitian(explicit_h, explicit_ops).full()
        for h, ops, rho in (
            (ordinary_h, ordinary_ops, direct),
            (explicit_h, explicit_ops, hermitian),
            (actual_graph_h, graph_ops, graph_states[index]),
            (ordinary_h, ordinary_ops, shared_states[index]),
        ):
            check_operator_and_density(h, ops, expected_h, expected_channels, rho)
            np.testing.assert_allclose(rho, direct, atol=1e-11, rtol=0.)
        np.testing.assert_array_equal(ordinary_observable.full(), matrix_unit(4, 1, 0))
        fixed_rf_h, fixed_rf_ops, fixed_rf_observable = create_sensor_model(
            .6, 1.4, rf, 0., 0., dr, JUMPS, DEPHASING, transit, rf_orientation=orientation,
        )
        ordinary_kernel = DetuningAffineSteadyState(fixed_rf_h, fixed_rf_ops, fixed_rf_observable)
        assert ordinary_kernel.coherence(dp, dc) == pytest.approx(direct[0, 1], abs=1e-11, rel=0.)
    np.testing.assert_allclose(graph_solver.response(graph_points), graph_states[:, 0, 1] / .6,
                               atol=1e-11, rtol=0.)


@pytest.mark.parametrize('disabled', [(), ('branch',)])
def test_branched_shared_field_with_phase_offset_and_disabled_drive(disabled):
    model = chain_model(.8, [(1, 0, .7), (2, 1, .2), (3, 1, .04)], .12)
    model['drives'][0].update(phase_rad=.32)
    model['drives'][2].update(name='branch', source=2, field='coupling',
                              phase_rad=-.7, detuning_offset_rad_per_us=.45)
    model['fields'].pop('rf')
    state_jumps = [(1, 0, .7), (2, 1, .2), (3, 1, .04)]
    expected_channels = collapse_oracle(4, state_jumps, DEPHASING, .12)
    h0, coefficients, ops, _ = graph_operators(model, disabled)
    np.testing.assert_array_equal(coefficients, [[0, 0], [1, 0], [1, 1], [1, 1]])
    solver = GraphStationarySolver(model, disabled)
    points = POINTS[:, :2]
    states = solver.solve(points)
    for (dp, dc), rho in zip(points, states):
        h = np.diag([0., dp, dp + dc, dp + dc + .45]).astype(complex)
        h[1, 0] = -.3 * np.exp(.32j)
        h[2, 1] = -.7
        h[3, 1] = -.4 * np.exp(-.7j) if not disabled else 0.
        h = h + np.tril(h, -1).conj().T
        actual = qutip.Qobj(h0.full() + np.diag(coefficients @ [dp, dc]))
        check_operator_and_density(actual, ops, h, expected_channels, rho)
    np.testing.assert_allclose(solver.response(points), states[:, 0, 1] * np.exp(.32j) / .6,
                               atol=1e-11, rtol=0.)


def test_affine_rejects_bad_declarations_and_rank_without_certifying():
    h = qutip.Qobj(np.zeros((2, 2)))
    with pytest.raises(ValueError, match='diagonal coefficients'):
        AffineHermitianSteadyState(h, [], [[0.], [1j]])
    solver = AffineHermitianSteadyState(h, [], [[0.], [1.]])
    for bad in ([[1j]], [[np.nan]], [[0., 1.]], []):
        with pytest.raises(ValueError, match='detunings'):
            solver.solve(bad)
    with pytest.raises(PhysicsCalculationError, match='rank'):
        solver.solve([[1.]])
    assert solver.count == 0


def test_unsigned_coefficients_preserve_signed_commutator():
    h = qutip.Qobj([[0., .3], [.3, 0.]])
    channels = [qutip.Qobj([[0., 1.], [0., 0.]])]
    coefficients = np.array([[0], [1]], dtype=np.uint64)
    rho = AffineHermitianSteadyState(h, channels, coefficients).solve([[.5]])[0]
    expected = qutip.steadystate(h + qutip.Qobj([[0., 0.], [0., .5]]), channels).full()
    np.testing.assert_allclose(rho, expected, atol=1e-12, rtol=0.)


def test_prepared_ladder_rejects_undeclared_complex_optical_drive():
    with pytest.raises(PhysicsConfigurationError, match='real optical'):
        create_sensor_model(.6j, 1.4, .8, 0., 0., 0., JUMPS, DEPHASING)


@pytest.mark.parametrize('name', ['literature002/shi2021.json', 'literature003/su2025_main_peak.json'])
def test_public_literature_receipt_hashes_common_operator_module(name):
    profile = load_run_profile(ROOT / 'examples' / name)
    report, _ = execute_profile(profile, diagnostics_only=True)
    path = 'physics/hamiltonian/resolved_operators.py'
    expected = hashlib.sha256((ROOT / 'rydberg_aoa' / path).read_bytes()).hexdigest()
    assert report['implementation_sha256'][path] == expected

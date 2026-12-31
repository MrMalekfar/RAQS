"""A03 effective stationary pumping, explicit dark-state exchange and budgets."""

import numpy as np
import pytest
import qutip

from rydberg_aoa.config.run_profile import parse_run_profile
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.simulation.graph_literature_execution import GraphStationarySolver, graph_operators
from rydberg_aoa.simulation.profile_execution import execute_profile
from tests.test_thermal_optical_geometry import control


def pumping_control():
    doc = control()
    doc['source']['assumptions'].append('Synthetic A03 dark reservoir control.')
    doc['model']['population_reservoir'] = dict(
        label='dark', preparation='ground', initial_population=0,
        rate_source='Synthetic A03 rates for numerical checks only.',
        loss_rates_per_us=[0, 0.5, 0], return_rates_per_us=[0.2, 0, 0],
    )
    return doc


@pytest.mark.parametrize('key,value', [
    ('preparation', 'mixed'), ('initial_population', 0.1), ('initial_population', False),
    ('label', '  '), ('label', 1), ('rate_source', ''), ('rate_source', None),
    ('loss_rates_per_us', [0, 1]), ('return_rates_per_us', [1, 0, 0, 0]),
    ('loss_rates_per_us', [0, -1, 0]), ('return_rates_per_us', [0, True, 0]),
    ('loss_rates_per_us', [0, np.inf, 0]), ('return_rates_per_us', [np.nan, 0, 0]),
    ('loss_rates_per_us', [1e308, 1e308, 0]), ('return_rates_per_us', [0, 0, 0]),
    ('loss_rates_per_us', [0, 0, 0]), ('undeclared_pump', 1),
])
def test_invalid_reservoir_declarations(key, value):
    doc = pumping_control()
    doc['model']['population_reservoir'][key] = value
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


def test_reservoir_identity_and_rate_source_required():
    doc = pumping_control()
    model = doc['model']
    reservoir = model['population_reservoir']
    reservoir['label'] = model['state_labels'][0]
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)
    reservoir['label'] = 'dark'
    del reservoir['rate_source']
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


@pytest.mark.parametrize('omega', [0.04, 1., 9.])
def test_resonant_pumping_against_closed_form(omega):
    # Disable the upper drive. The third retained level empties by decay.
    doc = pumping_control()
    doc['model']['drives'][0].update(rabi_rad_per_us=omega, phase_rad=.37)
    model = parse_run_profile(doc).document()['model']
    solver = GraphStationarySolver(model, ['coupling_main'])
    zero = np.zeros((1, 2))
    rho = solver.solve(zero)[0]
    gamma, loss, back = model['population_jumps'][0]['rate_per_us'], .5, .2
    pe = omega**2 / ((gamma+loss)**2 + (2+loss/back)*omega**2)
    dark = pe*loss/back
    np.testing.assert_allclose(rho.diagonal(), [1-pe-dark, pe, 0, dark], atol=1e-13, rtol=0)
    # No normalization by the remaining bright population is allowed.
    response = -1j*(gamma+loss)*pe/omega**2
    np.testing.assert_allclose(solver.response(zero), [response], atol=1e-12, rtol=0)


def test_transit_cannot_reinject_reservoir_population():
    doc = pumping_control()
    doc['model']['population_reservoir']['loss_rates_per_us'] = [.3, 0, 0]
    doc['model']['transit_rate_per_us'] = 4.
    model = parse_run_profile(doc).document()['model']
    # All lasers off for this operator check, retained atoms stay in g.
    solver = GraphStationarySolver(model, ['probe', 'coupling_main'])
    rho = solver.solve(np.zeros((1, 2)))[0]
    np.testing.assert_allclose(rho, np.diag([.4, 0, 0, .6]), atol=1e-13, rtol=0)


def test_nonunique_reference_is_rejected():
    doc = pumping_control()
    doc['model']['population_jumps'].pop()  # isolate level 3 with the coupling off
    model = parse_run_profile(doc).document()['model']
    solver = GraphStationarySolver(model, ['coupling_main'])
    with pytest.raises(PhysicsCalculationError, match='rank'):
        solver.solve(np.zeros((1, 2)))


def test_exchange_action_and_stationary_density_against_independent_operators():
    doc = pumping_control()
    m = doc['model']
    m['population_reservoir'].update(loss_rates_per_us=[.2, .7, .1],
                                     return_rates_per_us=[.5, .1, .3])
    m.update(transit_rate_per_us=.4, dephasing_rates_per_us=[.15, .23])
    m['drives'][0]['phase_rad'] = .43
    m = parse_run_profile(doc).document()['model']
    h, slopes, collapse, _ = graph_operators(m)
    np.testing.assert_array_equal(slopes[3], [0., 0.])
    detuning = dict(probe=.7, coupling=-1.3)
    delta = np.array([detuning[key] for key in m['fields']])
    expected_h = np.diag([0., .7, -.6, 0.]).astype(complex)
    expected_h[1, 0] = -.05*np.exp(.43j)
    expected_h[0, 1] = expected_h[1, 0].conjugate()
    expected_h[1, 2] = expected_h[2, 1] = -6.
    np.testing.assert_allclose(h.full()+np.diag(slopes@delta), expected_h, atol=1e-15, rtol=0)
    # Explicit list of (target, source, rate) in the four-state extended basis.
    terms = [(0, 1, 12*np.pi), (1, 2, .002*np.pi), (1, 1, .15), (2, 2, .23),
             (0, 0, .4), (0, 1, .4), (0, 2, .4),
             (3, 0, .2), (3, 1, .7), (3, 2, .1),
             (0, 3, .5), (1, 3, .1), (2, 3, .3)]
    ket = np.array([1, 2j, -3, 4j])/np.sqrt(30)
    rho = np.outer(ket, ket.conj())
    action = np.zeros_like(rho)
    independent = []
    for target, source, rate in terms:
        action[target, target] += rate*rho[source, source]
        action[source, :] -= rate*rho[source, :]/2
        action[:, source] -= rate*rho[:, source]/2
        independent.append(np.sqrt(rate)*qutip.basis(4, target)*qutip.basis(4, source).dag())
    actual = np.zeros_like(rho)
    for op in collapse:
        c = op.full()
        a = c.conj().T@c
        actual += c@rho@c.conj().T - (a@rho+rho@a)/2
    np.testing.assert_allclose(actual, action, atol=1e-13, rtol=0)
    assert abs(np.trace(actual)) < 1e-13
    assert actual[3, 3] == pytest.approx((.2+4*.7+9*.1-16*.9)/30)
    expected = qutip.steadystate(qutip.Qobj(expected_h), independent).full()
    state = GraphStationarySolver(m).solve(delta[None, :])[0]
    np.testing.assert_allclose(state, expected, atol=1e-11, rtol=0)
    np.testing.assert_allclose(state, state.conj().T, atol=1e-13, rtol=0)
    assert abs(np.trace(state)-1) < 1e-13 and np.linalg.eigvalsh(state).min() >= -1e-13
    np.testing.assert_allclose([.2, .7, .1] @ state.diagonal()[:3], .9*state[3, 3],
                               atol=1e-13, rtol=0)


def test_zero_exchange_reproduces_internal_spectrum_exactly():
    doc = pumping_control()
    doc['analyses'][0]['angles_deg'] = [0.]
    reservoir = doc['model']['population_reservoir']
    reservoir.update(loss_rates_per_us=[0]*3, return_rates_per_us=[0]*3)
    extended = parse_run_profile(doc)
    del doc['model']['population_reservoir']
    original = parse_run_profile(doc)
    assert GraphStationarySolver(extended.document()['model']).n == 3
    new_report, new_result = execute_profile(extended)
    old_report, old_result = execute_profile(original)
    record = new_report['analyses'][0]
    budget = record.pop('population_budget')
    assert record == old_report['analyses'][0]
    for side in ('signal', 'reference'):
        assert budget[side]['max_external_population'] == 0
        assert budget[side]['max_loss_flux_per_us'] == budget[side]['max_return_flux_per_us'] == 0
    for key, array in old_result['analyses'][record['name']].items():
        np.testing.assert_array_equal(new_result['analyses'][record['name']][key], array)


def test_public_execution_checks_signal_and_reference_budgets():
    doc = pumping_control()
    profile = parse_run_profile(doc)
    assert profile.document() == doc
    diagnostics, empty = execute_profile(profile, diagnostics_only=True)
    assert empty is None and diagnostics['model'] == doc['model']
    report, result = execute_profile(profile)
    record = report['analyses'][0]
    budget = record['population_budget']
    assert sum(budget[k]['states_checked'] for k in ('signal', 'reference')) == record['stationary_states_certified']
    for key in ('signal', 'reference'):
        part = budget[key]
        assert part['states_checked'] > 0
        assert 0 < part['max_external_population'] < 1
        assert abs(part['min_retained_population']+part['max_external_population']-1) < 1e-12
        assert part['max_loss_flux_per_us'] > 0
        assert part['max_return_flux_per_us'] == pytest.approx(.2*part['max_external_population'])
        assert part['max_flux_imbalance_per_us'] < 1e-12
        assert part['max_budget_error'] < 1e-12
    assert np.all(result['analyses'][record['name']]['fwhm_mhz'] > 0)


@pytest.mark.parametrize('diagonal', [
    [.9, .1, 0, 0],       # trace one, unmatched external flux
    [.8, 0, 0, 0],        # missing trace
    [1.1, 0, -.1, 0],     # negative retained population
])
def test_budget_fails_closed_on_corrupted_stationary_output(monkeypatch, diagonal):
    from rydberg_aoa.physics.lindblad.solve_steady_state_direct import AffineHermitianSteadyState

    model = parse_run_profile(pumping_control()).document()['model']
    solver = GraphStationarySolver(model)
    # Isolate the extra budget gate from the upstream density certification.
    monkeypatch.setattr(AffineHermitianSteadyState, 'solve',
                        lambda self, detunings: np.diag(diagonal)[None, :, :])
    with pytest.raises(PhysicsCalculationError, match='population budget'):
        solver.solve(np.zeros((1, 2)))
    assert solver.population_budget['states_checked'] == 0


def test_operator_accepts_finite_integer_rates_beyond_native_integer_range():
    # Operator assembly only. This is a numeric type check, not a physical rate.
    doc = pumping_control()
    doc['model']['population_reservoir'].update(loss_rates_per_us=[0, 10**20, 0],
                                               return_rates_per_us=[10**20, 0, 0])
    model = parse_run_profile(doc).document()['model']
    _, _, collapse, _ = graph_operators(model)
    assert any(op[3, 1] == 1e10 for op in collapse)
    assert any(op[0, 3] == 1e10 for op in collapse)

"""General literature graph, thermal geometry, and public angle comparison."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import qutip

from rydberg_aoa.config.profile_document import profile_document
from rydberg_aoa.config.run_profile import parse_run_profile
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.simulation.graph_literature_execution import (
    GraphStationarySolver, graph_operators, wavevectors, cylinder_overlap_fraction,
    thermal_response, peak_metrics, optical_response,
)
from rydberg_aoa.simulation.profile_execution import execute_profile, save_profile_results
from rydberg_aoa.simulation.literature_comparison import compare_reference_data
from rydberg_aoa.simulation.run_receipt import write_run_receipt
from rydberg_aoa.utils.validation import validate_steady_state


ROOT = Path(__file__).resolve().parents[1]


def profile(name='su2025_main_peak'):
    return json.loads((ROOT/'examples/literature003'/f'{name}.json').read_text(encoding='utf-8'))


def test_graph_round_trip_and_diagnostics():
    doc = profile('su2025_branched_candidate')
    parsed = parse_run_profile(doc)
    assert parsed.schema_version == 3
    assert profile_document(parsed) == doc
    doc['model']['state_labels'][0] = 'changed'
    assert profile_document(parsed)['model']['state_labels'][0] != 'changed'
    report, result = execute_profile(parsed, diagnostics_only=True)
    assert result is None and report['declared_analyses'] and report['schema_version'] == 3


@pytest.mark.parametrize('mutate', [
    lambda d: d['model']['drives'][1].update(target=4),
    lambda d: d['model']['drives'][1].update(source=3),
    lambda d: d['model']['drives'][1].update(field='unknown'),
    lambda d: d['model']['fields']['probe'].update(wavelength_m=0),
    lambda d: d['model']['fields']['probe'].update(direction_deg=90),
    lambda d: d['analyses'][0].update(reference_drives_off=['probe']),
    lambda d: d['analyses'][0]['quadrature'].update(initial_nodes=12),
    lambda d: d['analyses'][0].update(angles_deg=[0, 0]),
])
def test_graph_declaration_gates(mutate):
    doc = profile()
    mutate(doc)
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


def test_branched_graph_stationary_matches_independent_matrix_action():
    doc = profile_document(parse_run_profile(profile('su2025_branched_candidate')))
    model = doc['model']
    model['drives'][0]['phase_rad'] = 0.37
    h, coefficient, collapse, probe = graph_operators(model)
    assert h.isherm and h[1, 3] != 0 and h[2, 3] == 0
    assert h[3, 3] == pytest.approx(128*2*np.pi)
    assert np.array_equal(coefficient[2], coefficient[3])
    solver = GraphStationarySolver(model)
    detunings = np.array([[0., 0.], [2., -4.], [-10., 17.]])
    states = solver.solve(detunings)
    for rho, detuning in zip(states, detunings):
        matrix = h.full()+np.diag(coefficient@detuning)
        H = qutip.Qobj(matrix)
        expected = qutip.steadystate(H, collapse).full()
        np.testing.assert_allclose(rho, expected, atol=1e-10, rtol=0)
        validate_steady_state(rho, qutip.liouvillian(H, collapse), context='independent graph test')
        action = -1j*(matrix@rho-rho@matrix)
        for op in collapse:
            c = op.full(); a = c.conj().T@c
            action += c@rho@c.conj().T - (a@rho+rho@a)/2
        assert np.linalg.norm(action) < 1e-10
    expected = states[:, 0, 1]*np.exp(1j*probe['phase_rad'])/probe['rabi_rad_per_us']
    np.testing.assert_allclose(solver.response(detunings), expected, atol=1e-12)


def test_graph_rejects_nonunique_stationary_model():
    model = profile()['model']
    model['population_jumps'] = []
    with pytest.raises(PhysicsCalculationError, match='rank'):
        GraphStationarySolver(model).solve(np.zeros((1,2)))


def test_wavevector_collinear_and_overlap_limits():
    model = profile()['model']
    for phi, counter in ((0, True), (180, False)):
        k = wavevectors(model, phi)
        from rydberg_aoa.physics.doppler.doppler_shifts import get_doppler_shifts
        np.testing.assert_allclose(-k[:,0]*17, get_doppler_shifts(17, 780e-9, 480e-9, counter), atol=1e-12)
        assert np.max(abs(k[:,1])) < 1e-12
    assert cylinder_overlap_fraction(0, .0006, .025) == 1
    assert cylinder_overlap_fraction(180, .0006, .025) == 1
    r, length = .0003, .025
    exact = (16*r**3/3)/(np.pi*r*r*length)
    assert cylinder_overlap_fraction(90, 2*r, length) == pytest.approx(exact, rel=1e-9)
    assert cylinder_overlap_fraction(5, 2*r, length) == pytest.approx(cylinder_overlap_fraction(175, 2*r, length), rel=1e-10)


def test_convolution_matches_tensor_on_resolved_small_thermal_case():
    doc = profile(); model = doc['model']; a = doc['analyses'][0]
    a['quadrature'].update(temperature_k=.001, velocity_scale_ms=.1, n_sigma=6.)
    grid = np.linspace(-30, 30, 301)
    solver = GraphStationarySolver(model)
    convolution = thermal_response(solver, model, a, 15, grid, 65)
    a['quadrature']['method']='tensor'
    idx = np.array([100, 150, 200])
    # Tensor evaluation contains no spectral convolution approximation.
    tensor = thermal_response(solver, model, a, 15, grid[idx], 65)
    np.testing.assert_allclose(convolution[idx], tensor, atol=4e-6, rtol=0)


def test_angle_run_comparison_and_refined_arrays(tmp_path):
    doc = profile(); a = doc['analyses'][0]
    a['angles_deg'] = [0., 2., 4.]
    a['scan_rad_per_us'] = {'start': -60, 'stop':60, 'count':121}
    a['peak_window_rad_per_us'] = [-40, 40]
    a['quadrature'].update(temperature_k=0, initial_nodes=3, max_refinements=3)
    doc['model']['optical_readout']['density_m3']=1e14
    doc['model']['drives'][0]['rabi_rad_per_us']=.1
    doc['model']['drives'][1]['rabi_rad_per_us']=12.
    doc['model']['optical_readout']['overlap']={'kind':'none'}
    report, result = execute_profile(parse_run_profile(doc))
    row = result['analyses'][a['name']]
    assert row['transmission'].shape == (3,121)
    assert row['relative_peak_height'][0] == 1
    grid = row['angle_0_refined_detuning_rad_per_us']
    height, width, _ = peak_metrics(grid, row['angle_0_refined_contrast'], a['peak_window_rad_per_us'])
    assert height == row['peak_height'][0] and width == row['fwhm_mhz'][0]
    run = tmp_path/'run'; run.mkdir()
    (run/'profile.json').write_text(json.dumps(doc), encoding='utf-8')
    (run/'run_report.json').write_text(json.dumps(report), encoding='utf-8')
    save_profile_results(run, result)
    write_run_receipt(run, ['profile.json','run_report.json','simulation_arrays.npz'], {})
    ref = {'schema_version':2,'source':{'title':'Synthetic comparator fixture','location':'test','method':'interpolated synthetic control'},
           'analysis':a['name'],'observable':'relative_peak_height','value_units':'dimensionless','axis_deg':[1.,3.],
           'values':[1.,1.], 'value_uncertainty':[.01,.01],'angle_uncertainty_deg':[.1,.1],
           'normalization_angle_deg':0.,'max_interpolation_gap_deg':2.,'uncertainty_multiplier':1.,'atol':0.,'rtol':0.}
    path = tmp_path/'ref.json'
    path.write_text(json.dumps(ref),encoding='utf-8')
    assert compare_reference_data(run,path)['comparison']['passes']
    ref['values']=[2.,2.]
    path.write_text(json.dumps(ref),encoding='utf-8')
    assert not compare_reference_data(run,path)['comparison']['passes']
    ref['max_interpolation_gap_deg']=1.
    path.write_text(json.dumps(ref),encoding='utf-8')
    with pytest.raises(ValueError,match='unsampled angular gap'):
        compare_reference_data(run,path)
    ref['max_interpolation_gap_deg']=2.
    ref['axis_deg']=[0.,3.]
    path.write_text(json.dumps(ref),encoding='utf-8')
    with pytest.raises(ValueError,match='extrapolation'):
        compare_reference_data(run,path)


def test_tree_chain_reduces_to_existing_raqs_hamiltonian_and_stationary_solution():
    from rydberg_aoa.physics.hamiltonian.create_sensor_model import create_sensor_model
    from rydberg_aoa.physics.lindblad.solve_steady_state_direct import solve_steady_state_direct
    model = profile('su2025_branched_candidate')['model']
    model['fields']['rf'] = {'detuning_rad_per_us':0.,'wavelength_m':.03,'direction_deg':90.,'angle_multiplier':0.}
    model['drives'][2].update(source=3, field='rf', detuning_offset_rad_per_us=0., phase_rad=0.)
    model['population_jumps'][2]['target']=3
    model['dephasing_rates_per_us']=[.2,.03,.04]
    model['transit_rate_per_us']=.1
    p,c,r=[edge['rabi_rad_per_us'] for edge in model['drives']]
    dp,dc,dr=1.,-2.,3.
    legacy_h,legacy_ops,_=create_sensor_model(p,c,r,dp,dc,dr,None,model['dephasing_rates_per_us'],
        transit_rate_per_us=.1,population_jumps=tuple((j['source'],j['target'],j['rate_per_us']) for j in model['population_jumps']))
    h,coef,ops,_=graph_operators(model)
    detunings=np.array([dp,dc,dr])
    H=qutip.Qobj(h.full()+np.diag(coef@detunings))
    np.testing.assert_allclose(H.full(),legacy_h.full(),atol=1e-14,rtol=0)
    np.testing.assert_allclose(qutip.liouvillian(H,ops).full(),qutip.liouvillian(legacy_h,legacy_ops).full(),atol=1e-14,rtol=0)
    np.testing.assert_allclose(GraphStationarySolver(model).solve(detunings[None,:])[0],solve_steady_state_direct(legacy_h,legacy_ops).full(),atol=1e-11,rtol=0)

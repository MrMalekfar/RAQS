"""M03 reference comparison through completed, receipt-backed Literature runs."""

import json
from pathlib import Path

import numpy as np
import pytest

from rydberg_aoa.config.run_profile import parse_run_profile
from rydberg_aoa.scripts.compare_literature import main
from rydberg_aoa.simulation.literature_comparison import compare_reference_data
from rydberg_aoa.simulation.profile_execution import execute_profile, save_profile_results
from rydberg_aoa.simulation.run_receipt import digest, write_json, write_run_receipt


def save_run(run, doc):
    report, result = execute_profile(parse_run_profile(doc))
    run.mkdir()
    write_json(run / 'profile.json', doc)
    write_json(run / 'run_report.json', report)
    save_profile_results(run, result)
    write_run_receipt(run, ['profile.json', 'run_report.json', 'simulation_arrays.npz'], {})
    return run


@pytest.fixture(scope='module')
def ladder(tmp_path_factory):
    # Two-level steady state at Omega=1 rad/us, Gamma=2/us. The remaining
    # levels decay independently, giving unordered zero-drive poles -2i, -3i.
    doc = {
        'schema_version': 2, 'mode': 'literature',
        'source': {'title': 'Two-level control', 'doi': 'synthetic', 'url': 'fixture',
                   'locations': ['test_reference_benchmark.py'], 'assumptions': ['zero velocity']},
        'model': {'state_labels': ['g', 'e', 'r', 's'],
                  'rabi_rad_per_us': {'probe': 1., 'coupling': 0., 'rf': 0.},
                  'detunings_rad_per_us': {'probe': 0., 'coupling': 0., 'rf': 0.},
                  'population_jumps': [{'source': i, 'target': 1, 'rate_per_us': 2. * (i - 1)}
                                       for i in (2, 3, 4)],
                  'dephasing_rates_per_us': [0., 0., 0.],
                  'transit_rate_per_us': 0., 'rf_detuning_sign': 1},
        'analyses': [
            {'name': 'line', 'kind': 'spectrum', 'axis': 'probe_detuning',
             'values_rad_per_us': [1., 0., -1.], 'overrides_rad_per_us': {}, 'backend': 'direct'},
            {'name': 'roots', 'kind': 'poles', 'axis': 'rf_rabi', 'pole_axis': 'coupling_detuning',
             'values_rad_per_us': [0.], 'overrides_rad_per_us': {}},
        ],
    }
    return save_run(tmp_path_factory.mktemp('ladder') / 'run', doc)


@pytest.fixture
def ref():
    # Optical Bloch equations give rho_ge = (Delta - i)/(2 Delta^2 + 3).
    return {'schema_version': 3,
            'source': {'title': 'Two-level control', 'location': 'test_reference_benchmark.py',
                       'method': 'Optical Bloch steady state', 'kind': 'theory',
                       'limitations': 'Uncoupled upper levels'},
            'analysis': 'line', 'observable': 'absorption_per_rabi', 'value_units': 'us/rad',
            'axis': {'name': 'probe_detuning', 'units': 'rad/us', 'values': [1, 0, -1]},
            'values': [0.2, 1/3, 0.2], 'normalization': {'kind': 'probe_rabi'},
            'uncertainty': {'kind': 'none', 'basis': 'Exact synthetic identity'}}


def inputs(folder, run, ref, **overrides):
    data = folder / 'reference.json'
    policy = folder / 'benchmark.json'
    write_json(data, ref)
    plan = {'schema_version': 1, 'id': 'synthetic', 'revision': 'v1',
            'profile_sha256': digest(run / 'profile.json'), 'reference_sha256': digest(data),
            'alignment': {'method': 'exact'}, 'atol': 1e-12, 'rtol': 0.}
    write_json(policy, {**plan, **overrides})
    return data, policy


def compare(folder, run, ref, **overrides):
    data, policy = inputs(folder, run, ref, **overrides)
    return compare_reference_data(run, data, benchmark_path=policy)


def test_cli_and_independent_control(tmp_path, ladder, ref):
    before = {p.name: digest(p) for p in ladder.iterdir()}
    data, policy = inputs(tmp_path, ladder, ref)
    output = tmp_path / 'result.json'
    args = [str(ladder), str(data), '--benchmark', str(policy), '--output']
    assert main([*args, str(output)]) == 0
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report['benchmark_sha256'] == digest(policy)
    assert report['reference_sha256'] == digest(data)
    assert report['numerical_evidence']['stationary_states_certified'] == 3
    assert report['comparison']['accepted'] == [True] * 3
    assert report['model_assumptions'] == ['zero velocity']
    for path in (data, policy, ladder / 'report.json'):
        with pytest.raises(SystemExit) as exc:
            main([*args, str(path)])
        assert exc.value.code == 2
    ref['values'][0] = 0.1
    inputs(tmp_path, ladder, ref)
    assert main([*args, str(output)]) == 1
    failed = json.loads(output.read_text(encoding='utf-8'))['comparison']
    assert failed['accepted'] == [False, True, True]
    assert failed['residual'] == pytest.approx([0.1, 0., 0.])
    assert failed['rmse'] == pytest.approx(0.1 / np.sqrt(3))
    assert {p.name: digest(p) for p in ladder.iterdir()} == before


def test_cli_preserves_existing_temporary_file_and_replaces_report(tmp_path, ladder, ref):
    data, policy = inputs(tmp_path, ladder, ref)
    output = tmp_path / 'result.json'
    output.write_text('Previous report', encoding='utf-8')
    temporary = output.with_suffix('.tmp')
    temporary.write_bytes(b'Existing temporary data')
    before = set(tmp_path.iterdir())

    assert main([str(ladder), str(data), '--benchmark', str(policy), '--output', str(output)]) == 0

    assert json.loads(output.read_text(encoding='utf-8'))['comparison']['passes']
    assert temporary.read_bytes() == b'Existing temporary data'
    assert set(tmp_path.iterdir()) == before


def test_complex_theory(tmp_path, ladder, ref):
    ref.update(observable='normalized_coherence_rho12',
               values={'real': [0.2, 0., -0.2], 'imag': [-0.2, -1/3, -0.2]})
    result = compare(tmp_path, ladder, ref)['comparison']
    assert result['passes']
    assert result['residual']['imag'] == pytest.approx([0.] * 3)


def test_complex_interpolation_and_radius(tmp_path, ladder, ref):
    ref['axis']['values'] = [0.5]
    ref.update(observable='coherence_rho12', value_units='dimensionless', normalization={'kind': 'none'},
               values={'real': [0.1], 'imag': [-0.27]},
               uncertainty={'kind': 'bounds', 'basis': 'Synthetic radius', 'axis': [0.], 'value': [0.004]})
    linear = {'method': 'linear', 'max_gap': 1}
    c = compare(tmp_path, ladder, ref, alignment=linear)['comparison']
    assert c['passes']
    assert c['predicted']['real'] == pytest.approx([0.1])
    assert c['predicted']['imag'] == pytest.approx([-4/15])
    ref['uncertainty']['axis'] = [0.1]
    with pytest.raises(ValueError, match='axis uncertainty'):
        compare(tmp_path, ladder, ref, alignment=linear)


def test_unordered_roots(tmp_path, ladder, ref):
    ref.update(observable='poles_rad_per_us', analysis='roots', value_units='rad/us',
               normalization={'kind': 'none'}, values={'real': [[0., 0.]], 'imag': [[-3., -2.]]},
               axis={'name': 'rf_rabi', 'units': 'rad/us', 'pole_axis': 'coupling_detuning', 'values': [0]})
    result = compare(tmp_path, ladder, ref)['comparison']
    assert result['passes'] and result['accepted'] == [[True, True]]
    np.testing.assert_allclose(result['predicted']['imag'], [[-3., -2.]])
    with pytest.raises(ValueError, match='exact'):
        compare(tmp_path, ladder, ref, alignment={'method': 'linear', 'max_gap': 1})
    ref['axis']['pole_axis'] = 'probe_detuning'
    with pytest.raises(ValueError, match='axis identity'):
        compare(tmp_path, ladder, ref)


def test_digitized_envelope_includes_interior_extremum(tmp_path, ladder, ref):
    ref['source'].update(kind='digitized', method='Synthetic reading', limitations='Visual bounds only')
    ref['axis']['values'] = [-0.25, 0.75]
    ref.update(values=[0.34, 0.30],
               uncertainty={'kind': 'bounds', 'basis': 'Visual reading',
                            'axis': [0.5, 0.], 'value': [0.01, 0.01]})
    report = compare(tmp_path, ladder, ref, alignment={'method': 'linear', 'max_gap': 1},
                     atol=0.001, rtol=0.01)
    assert report['comparison_kind'] == 'exploratory_experimental_comparison'
    c = report['comparison']
    assert c['predicted'] == pytest.approx([0.3, 7/30])
    assert c['predicted_max'] == pytest.approx([1/3, 7/30])
    assert c['distance_to_band'] == pytest.approx([0.34 - 1/3, 0.30 - 7/30])
    assert c['comparison_tolerance'] == pytest.approx([0.0044, 0.004])
    assert c['allowed_value_error'] == pytest.approx([0.0144, 0.014])
    assert c['accepted'] == [True, False] and not c['passes']


def test_alignment_limits(tmp_path, ladder, ref):
    ref['axis']['values'] = [0.]
    ref['values'] = [1/3]
    with pytest.raises(ValueError, match='full ordered'):
        compare(tmp_path, ladder, ref)
    linear = {'method': 'linear', 'max_gap': 0.5}
    assert compare(tmp_path, ladder, ref, alignment=linear)['comparison']['passes']
    ref['uncertainty'] = {'kind': 'bounds', 'basis': 'Synthetic', 'axis': [0.1], 'value': [0.]}
    with pytest.raises(ValueError, match='gap'):
        compare(tmp_path, ladder, ref, alignment=linear)
    ref['axis']['values'] = [1.]
    with pytest.raises(ValueError, match='Extrapolation'):
        compare(tmp_path, ladder, ref, alignment=linear)


@pytest.mark.parametrize('change', [
    lambda r: r.pop('uncertainty'), lambda r: r['source'].pop('location'),
    lambda r: r['source'].update(kind='measured'), lambda r: r['source'].update(method=' '),
    lambda r: r.update(atol=1), lambda r: r.update(model={}), lambda r: r.update(analysis='missing'),
    lambda r: r.update(observable='transmission'), lambda r: r.update(value_units='MHz'),
    lambda r: r['axis'].update(units='MHz'), lambda r: r['axis'].update(name='rf_detuning'),
    lambda r: r['axis'].update(values=[1, 1, -1]), lambda r: r['axis'].update(values=[-1, 0, 1]),
    lambda r: r['normalization'].update(kind='none'), lambda r: r.update(values=[0, False, 0]),
    lambda r: r.update(values=[[0], [1], [2]]), lambda r: r.update(values=[1., 2.]),
    lambda r: r['uncertainty'].update(kind='sigma'),
    lambda r: r['uncertainty'].update(kind='bounds', axis=[0]*3, value=[0, -1, 0]),
    lambda r: r['uncertainty'].update(kind='bounds', axis=[0]*3, value=[1]),
])
def test_bad_declarations(tmp_path, ladder, ref, change):
    change(ref)
    with pytest.raises(ValueError):
        compare(tmp_path, ladder, ref)


@pytest.mark.parametrize('changes', [
    {'profile_sha256': '0'*64}, {'reference_sha256': '0'*64}, {'revision': ''},
    {'rtol': -1}, {'atol': True}, {'backend': 'qutip'}, {'alignment': {'method': 'nearest'}},
    {'alignment': {'method': 'linear', 'max_gap': 0}},
])
def test_bad_policy(tmp_path, ladder, ref, changes):
    with pytest.raises(ValueError):
        compare(tmp_path, ladder, ref, **changes)


def test_hash_and_no_silent_fallback(tmp_path, ladder, ref):
    data, policy = inputs(tmp_path, ladder, ref)
    with pytest.raises(ValueError, match='separate benchmark'):
        compare_reference_data(ladder, data)
    data.write_bytes(data.read_bytes() + b' ')
    with pytest.raises(ValueError, match='SHA-256'):
        compare_reference_data(ladder, data, benchmark_path=policy)
    with pytest.raises(SystemExit) as exc:
        main([str(ladder), str(data), '--benchmark', str(policy)])
    assert exc.value.code == 2
    write_json(data, {'schema_version': 1})
    with pytest.raises(ValueError, match='schema 3'):
        compare_reference_data(ladder, data, benchmark_path=policy)


def test_corrupt_run_or_inconsistent_saved_grid(tmp_path, ladder, ref):
    from shutil import copytree

    run = copytree(ladder, tmp_path / 'copy')
    path = run / 'simulation_arrays.npz'
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays['line__axis_rad_per_us'] = np.array([0., 1., -1.])
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='hash mismatch'):
        compare(tmp_path, run, ref)
    write_run_receipt(run, ['profile.json', 'run_report.json', path.name], {})
    with pytest.raises(ValueError, match='Saved grid'):
        compare(tmp_path, run, ref)


def test_graph_angle_and_fixed_field_spectrum(tmp_path, ref):
    # Small zero-temperature control using the public Su graph topology.
    path = Path(__file__).resolve().parents[1] / 'examples/literature003/su2025_main_peak.json'
    doc = json.loads(path.read_text(encoding='utf-8'))
    a = doc['analyses'][0]
    a.update(angles_deg=[2., 0.], scan_rad_per_us={'start': -60, 'stop': 60, 'count': 121},
             peak_window_rad_per_us=[-40, 40])
    a['quadrature'].update(temperature_k=0, initial_nodes=3, max_refinements=3)
    doc['model']['optical_readout'].update(density_m3=1e14, overlap={'kind': 'none'})
    doc['model']['drives'][0]['rabi_rad_per_us'] = 0.1
    doc['model']['drives'][1]['rabi_rad_per_us'] = 12.
    graph = save_run(tmp_path / 'graph', doc)
    ref['source'].update(kind='measured', method='Synthetic flat control', limitations='No apparatus')
    ref.update(analysis=a['name'], observable='relative_peak_height', value_units='dimensionless',
               axis={'name': 'crossing_angle', 'units': 'deg', 'values': [1.]}, values=[1.],
               normalization={'kind': 'first_peak', 'angle_deg': 2.},
               uncertainty={'kind': 'bounds', 'basis': 'Synthetic', 'axis': [0.1], 'value': [0.01]})
    linear = {'method': 'linear', 'max_gap': 2}
    result = compare(tmp_path, graph, ref, alignment=linear)
    assert result['comparison']['passes']
    assert len(result['numerical_evidence']['final_refinements']) == 2
    ref['normalization']['angle_deg'] = 0.
    with pytest.raises(ValueError, match='normalization'):
        compare(tmp_path, graph, ref, alignment=linear)
    ref.update(observable='contrast', normalization={'kind': 'none'},
               axis={'name': 'field_detuning', 'scan_field': 'coupling', 'angle_deg': 0.,
                     'units': 'rad/us', 'values': [0.]})
    result = compare(tmp_path, graph, ref, alignment=linear)
    with np.load(graph / 'simulation_arrays.npz', allow_pickle=False) as arrays:
        expected = (arrays[a['name'] + '__transmission'] - arrays[a['name'] + '__reference_transmission'])
    assert result['comparison']['predicted'] == pytest.approx([expected[1, 60]])
    ref['axis']['scan_field'] = 'probe'
    with pytest.raises(ValueError, match='axis identity'):
        compare(tmp_path, graph, ref, alignment=linear)

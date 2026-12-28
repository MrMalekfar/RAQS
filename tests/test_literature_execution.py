"""Exercise the public effective-model route independently of any one paper."""

import copy
import json

import numpy as np
import pytest

from rydberg_aoa.config.run_profile import parse_run_profile
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.simulation.literature_execution import compare_aligned_values
from rydberg_aoa.simulation.profile_execution import execute_profile, save_profile_results


@pytest.fixture
def document():
    return {
        'schema_version': 2, 'mode': 'literature',
        'source': {'title': 'Explicit synthetic ladder fixture', 'doi': 'synthetic', 'url': 'fixture',
                   'locations': ['test_literature_execution.py'], 'assumptions': ['zero velocity']},
        'model': {'state_labels': ['g', 'e', 'r', 's'],
                  'rabi_rad_per_us': {'probe': 0.02, 'coupling': 3., 'rf': 0.},
                  'detunings_rad_per_us': {'probe': 0.1, 'coupling': 0.2, 'rf': 0.4},
                  'population_jumps': [{'source': 2, 'target': 1, 'rate_per_us': 6.},
                                       {'source': 3, 'target': 1, 'rate_per_us': 0.2},
                                       {'source': 4, 'target': 3, 'rate_per_us': 0.1}],
                  'dephasing_rates_per_us': [0.01, 0.02, 0.03],
                  'transit_rate_per_us': 0.05, 'rf_detuning_sign': -1},
        'analyses': [
            {'name': 'off', 'kind': 'spectrum', 'axis': 'coupling_detuning',
             'values_rad_per_us': [-1., 0., 1.], 'overrides_rad_per_us': {}, 'backend': 'direct'},
            {'name': 'on', 'kind': 'spectrum', 'axis': 'probe_detuning',
             'values_rad_per_us': [0.], 'overrides_rad_per_us': {'rf_rabi': 1.5}, 'backend': 'hermitian'},
            {'name': 'poles', 'kind': 'poles', 'axis': 'rf_rabi', 'pole_axis': 'coupling_detuning',
             'values_rad_per_us': [0., 1.5], 'overrides_rad_per_us': {'coupling_rabi': 0.}},
        ],
    }


def test_public_execution_and_numeric_output(document, tmp_path):
    report, result = execute_profile(parse_run_profile(document))
    assert report['mode'] == 'literature'
    assert report['diagnostics_only'] is False
    assert report['analyses'][0]['stationary_states_certified'] == 3
    assert report['analyses'][1]['stationary_states_certified'] == 1
    assert report['analyses'][2]['pole_count'] == 2
    json.dumps(report, allow_nan=False)
    off, on, poles = (result['analyses'][key] for key in ('off', 'on', 'poles'))
    np.testing.assert_array_equal(off['rabi_rad_per_us'][:, 2], 0.)
    np.testing.assert_array_equal(on['rabi_rad_per_us'][:, 2], 1.5)
    np.testing.assert_array_equal(off['detunings_rad_per_us'][:, 1], [-1., 0., 1.])
    np.testing.assert_allclose(off['coherence_rho12'], off['density_matrices'][:, 0, 1])
    np.testing.assert_allclose(off['normalized_coherence_rho12'], off['density_matrices'][:, 0, 1] / 0.02)
    np.testing.assert_allclose(off['absorption_per_rabi'], -off['normalized_coherence_rho12'].imag)
    assert np.all(off['condition_number'] > 0)
    # Uncoupled Rydberg states: pole locations follow their rotating-frame
    # offsets and total coherence damping (including projector/Markov reset).
    expected = [-0.1 - 1j * (0.2 / 2 + 0.02 / 2 + 0.05),
                0.3 - 1j * (0.1 / 2 + 0.03 / 2 + 0.05)]
    np.testing.assert_allclose(np.sort_complex(poles['poles_rad_per_us'][0]), np.sort_complex(expected))
    np.testing.assert_array_equal(poles['rabi_rad_per_us'][:, 0], 0.)
    np.testing.assert_array_equal(poles['detunings_rad_per_us'][:, 1], 0.)
    save_profile_results(tmp_path, result)
    with np.load(tmp_path / 'simulation_arrays.npz', allow_pickle=False) as arrays:
        for name, output in result['analyses'].items():
            for key, values in output.items():
                np.testing.assert_array_equal(arrays[f'{name}__{key}'], values)


def test_exact_backend_parity(document):
    reference = copy.deepcopy(document['analyses'][1])
    document['analyses'] = [dict(reference, name=backend, backend=backend)
                            for backend in ('direct', 'qutip', 'hermitian')]
    _, result = execute_profile(parse_run_profile(document))
    arrays = result['analyses']
    for backend in ('qutip', 'hermitian'):
        np.testing.assert_allclose(arrays[backend]['density_matrices'],
                                   arrays['direct']['density_matrices'], atol=1e-12, rtol=0.)


def test_literature_diagnostics_respects_requested_scope(document, monkeypatch):
    from rydberg_aoa.simulation import literature_execution

    monkeypatch.setattr(literature_execution, '_execute_analysis', lambda *_: pytest.fail('executed scan'))
    report, result = execute_profile(parse_run_profile(document), diagnostics_only=True)
    assert report['diagnostics_only'] is True and result is None
    assert len(report['declared_analyses']) == 3 and not report['analyses']


def test_nonunique_and_invalid_ground_response_fail(document):
    document['analyses'] = [document['analyses'][0]]
    document['model']['population_jumps'] = []
    document['model']['dephasing_rates_per_us'] = [0., 0., 0.]
    document['model']['transit_rate_per_us'] = 0.
    with pytest.raises(PhysicsCalculationError, match='uniqueness unresolved'):
        execute_profile(parse_run_profile(document))
    document['analyses'] = [{'kind': 'poles', 'name': 'p', 'axis': 'rf_rabi', 'pole_axis': 'probe_detuning',
                             'values_rad_per_us': [0.1], 'overrides_rad_per_us': {}}]
    document['model']['population_jumps'] = [{'source': 1, 'target': 2, 'rate_per_us': 1.}]
    with pytest.raises(PhysicsConfigurationError, match='stationary ground'):
        execute_profile(parse_run_profile(document))


def test_aligned_comparison():
    comparison = compare_aligned_values([1+1j, 2], [1+1.001j, 2], atol=.002, rtol=0.)
    assert comparison['passes']
    assert comparison['max_abs_error'] == pytest.approx(.001)
    assert not compare_aligned_values([1., 2.], [1., 3.], atol=.01, rtol=.01)['passes']
    with pytest.raises(ValueError, match='aligned'):
        compare_aligned_values([1.], [1., 2.], atol=0., rtol=0.)
    with pytest.raises(ValueError, match='tolerances'):
        compare_aligned_values([1.], [1.], atol=True, rtol=0.)


def test_generic_reference_data_and_receipt(document, tmp_path):
    from rydberg_aoa.simulation.literature_comparison import compare_reference_data
    from rydberg_aoa.simulation.run_receipt import write_run_receipt

    document['analyses'] = [document['analyses'][0]]
    report, result = execute_profile(parse_run_profile(document))
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'profile.json').write_text(json.dumps(document), encoding='utf-8')
    (run / 'run_report.json').write_text(json.dumps(report), encoding='utf-8')
    save_profile_results(run, result)
    write_run_receipt(run, ['profile.json', 'run_report.json', 'simulation_arrays.npz'], {})
    reference = {'schema_version': 1,
                 'source': {'title': 'Comparator fixture', 'location': 'this test', 'method': 'exact array copy'},
                 'analysis': 'off', 'observable': 'absorption_per_rabi', 'value_units': 'us/rad',
                 'axis_rad_per_us': [-1., 0., 1.], 'atol': 1e-12, 'rtol': 0.,
                 'values': result['analyses']['off']['absorption_per_rabi'].tolist()}
    path = tmp_path / 'reference.json'
    path.write_text(json.dumps(reference), encoding='utf-8')
    compared = compare_reference_data(run, path)
    assert compared['comparison']['passes'] and compared['reference_sha256']
    reference['axis_rad_per_us'] = [1., 0., -1.]
    path.write_text(json.dumps(reference), encoding='utf-8')
    with pytest.raises(ValueError, match='grid'):
        compare_reference_data(run, path)
    reference['axis_rad_per_us'] = [-1., 0., 1.]
    reference['value_units'] = 'dimensionless'
    path.write_text(json.dumps(reference), encoding='utf-8')
    with pytest.raises(ValueError, match='units'):
        compare_reference_data(run, path)
    (run / 'profile.json').write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        compare_reference_data(run, path)


def test_cli_console_report_can_encode_unicode(monkeypatch):
    import io
    import sys
    from cli import _print_report

    encoded = json.dumps({'case': '2→1'}, ensure_ascii=False)
    stream = io.BytesIO()
    console = io.TextIOWrapper(stream, encoding='cp1252')
    with monkeypatch.context() as patch:
        patch.setattr(sys, 'stdout', console)
        _print_report(encoded)
        console.flush()
    assert json.loads(stream.getvalue().decode('cp1252')) == {'case': '2→1'}


def test_ordinary_spectrum_can_select_hermitian(document):
    from pathlib import Path
    from rydberg_aoa.config.profile_document import profile_document
    from rydberg_aoa.physics.hamiltonian.create_sensor_model import create_sensor_model
    from rydberg_aoa.simulation.steady_state import _steady_state_solve

    old = json.loads((Path(__file__).resolve().parents[1] / 'examples/lab007/prescribed_full.json').read_text(encoding='utf-8'))
    old['spectrum']['steady_state_backend'] = 'hermitian'
    profile = parse_run_profile(old)
    assert profile.spectrum.steady_state_backend == 'hermitian'
    assert profile_document(profile)['spectrum']['steady_state_backend'] == 'hermitian'
    H, collapse, _ = create_sensor_model(.01, 3., 1., 0., 0., 0., [6., .2, .1], [0., 0., 0.])
    expected = _steady_state_solve(H, collapse, 'direct').full()
    np.testing.assert_allclose(_steady_state_solve(H, collapse, 'hermitian').full(), expected, atol=1e-12, rtol=0.)

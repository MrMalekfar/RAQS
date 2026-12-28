"""Literature model declarations are strict, explicit, and ARC-independent."""

import copy
import json
import subprocess
import sys

import pytest

from rydberg_aoa.config.literature_profile import LiteratureProfile, PopulationJump
from rydberg_aoa.config.profile_document import profile_document
from rydberg_aoa.config.run_profile import load_run_profile, parse_run_profile
from rydberg_aoa.exceptions import PhysicsConfigurationError


def document():
    # Synthetic declaration for parser tests, with no external scientific claim.
    return {
        'schema_version': 2,
        'mode': 'literature',
        'source': {'title': 'Synthetic parser fixture', 'doi': '10.0000/example',
                   'url': 'https://example.invalid', 'locations': ['test declaration'],
                   'assumptions': ['four effective states']},
        'model': {
            'state_labels': ['g', 'e', 'r1', 'r2'],
            'rabi_rad_per_us': {'probe': 0.1, 'coupling': 5., 'rf': 3.},
            'detunings_rad_per_us': {'probe': 0., 'coupling': 2., 'rf': -1.},
            'population_jumps': [{'source': 2, 'target': 1, 'rate_per_us': 6.},
                                 {'source': 3, 'target': 4, 'rate_per_us': 0.01}],
            'dephasing_rates_per_us': [0.2, 0.03, 0.04],
            'transit_rate_per_us': 0., 'rf_detuning_sign': -1,
        },
        'analyses': [
            {'name': 'rf_on', 'kind': 'spectrum', 'axis': 'probe_detuning',
             'scan_rad_per_us': {'start': -5., 'stop': 5., 'count': 5},
             'overrides_rad_per_us': {'rf_rabi': 3.}, 'backend': 'hermitian'},
            {'name': 'poles', 'kind': 'poles', 'axis': 'rf_rabi',
             'values_rad_per_us': [0., 1., 3.], 'overrides_rad_per_us': {'probe_detuning': -1.},
             'pole_axis': 'coupling_detuning'},
        ],
    }


def test_public_round_trip_preserves_effective_model_and_grid():
    raw = document()
    original = copy.deepcopy(raw)
    profile = parse_run_profile(raw)
    assert isinstance(profile, LiteratureProfile)
    assert raw == original
    assert profile.model.population_jumps[1] == PopulationJump(3, 4, 0.01)
    assert profile.model.rf_detuning_sign == -1
    assert profile.model.rabi_rad_per_us['probe'] == 0.1
    assert profile.analyses[0].values_rad_per_us == (-5., -2.5, 0., 2.5, 5.)
    assert profile.analyses[1].pole_axis == 'coupling_detuning'
    raw['model']['rabi_rad_per_us']['probe'] = 999.
    assert profile.model.rabi_rad_per_us['probe'] == 0.1
    with pytest.raises(TypeError):
        profile.model.rabi_rad_per_us['probe'] = 2.
    with pytest.raises(TypeError):
        profile.analyses[0].overrides_rad_per_us['rf_rabi'] = 4.
    encoded = profile_document(profile)
    assert encoded['analyses'][0]['values_rad_per_us'] == [-5., -2.5, 0., 2.5, 5.]
    assert 'scan_rad_per_us' not in encoded['analyses'][0]
    assert 'pole_axis' not in encoded['analyses'][0]
    assert 'backend' not in encoded['analyses'][1]
    assert parse_run_profile(json.loads(json.dumps(encoded))) == profile


def test_parsing_and_serialization_need_no_arc_or_atomic_config_import():
    script = (
        'import sys,json; '
        'from rydberg_aoa.config.run_profile import parse_run_profile; '
        'from rydberg_aoa.config.profile_document import profile_document; '
        'profile_document(parse_run_profile(json.load(sys.stdin))); '
        'assert "arc" not in sys.modules; '
        'assert "rydberg_aoa.config.atomic_config" not in sys.modules'
    )
    result = subprocess.run([sys.executable, '-B', '-c', script],
                            input=json.dumps(document()), text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('bad', [True, '2', 2.0, 1, 3])
def test_literature_requires_exact_schema_version_2(bad):
    data = document()
    data['schema_version'] = bad
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(data)


@pytest.mark.parametrize('bad', [True, '0.1', float('nan'), float('inf'), -1., 10**1000])
def test_model_rabi_has_strict_numeric_contract(bad):
    data = document()
    data['model']['rabi_rad_per_us']['rf'] = bad
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(data)


@pytest.mark.parametrize('mutation', [
    lambda d: d.update(fields={}),
    lambda d: d['source'].update(locations=[]),
    lambda d: d['model'].update(state_labels=['g', 'e', 'r', 'r']),
    lambda d: d['model'].update(rf_detuning_sign=True),
    lambda d: d['model'].update(rf_detuning_sign=0),
    lambda d: d['model'].update(transit_rate_per_us=-0.1),
    lambda d: d['model'].update(dephasing_rates_per_us=[0., 0.]),
    lambda d: d['model'].update(dephasing_rates_per_us=[0., -0.01, 0.]),
    lambda d: d['model']['population_jumps'][0].update(source=1),
    lambda d: d['model']['population_jumps'][0].update(source=True),
    lambda d: d['model']['population_jumps'][0].update(target=5),
    lambda d: d['model']['population_jumps'][0].update(rate_per_us=False),
    lambda d: d['model']['population_jumps'].append({'source': 2, 'target': 1, 'rate_per_us': 1.}),
    lambda d: d['analyses'][0].update(name='../escape'),
    lambda d: d['analyses'][0].update(name='CON'),
    lambda d: d['analyses'][1].update(name='RF_ON'),
    lambda d: d['analyses'][0].update(backend='automatic'),
    lambda d: d['analyses'][0].update(values_rad_per_us=[0., 1.]),
    lambda d: d['analyses'][0].update(overrides_rad_per_us={'probe_detuning': 1.}),
    lambda d: d['analyses'][0].update(overrides_rad_per_us={'rf_Rabi': 1.}),
    lambda d: d['analyses'][0].update(overrides_rad_per_us={'rf_rabi': -1.}),
    lambda d: d['analyses'][1].update(values_rad_per_us=[0., -1.]),
    lambda d: d['analyses'][1].update(values_rad_per_us=[1., 1.]),
    lambda d: d['analyses'][1].update(values_rad_per_us=[True]),
    lambda d: d['analyses'][1].update(axis='probe_detuning'),
    lambda d: d['analyses'][1].update(pole_axis='rf_detuning'),
    lambda d: d['analyses'][1].update(backend='qutip'),
    lambda d: d['analyses'][1].update(overrides_rad_per_us={'coupling_detuning': 2.}),
    lambda d: d['analyses'][0]['scan_rad_per_us'].update(count=10**1000),
    lambda d: d['analyses'][0]['scan_rad_per_us'].update(count=False),
    lambda d: d['analyses'][0]['scan_rad_per_us'].update(stop=-5.),
    lambda d: d['analyses'][0]['scan_rad_per_us'].update(start=1e16, stop=1e16+2, count=3),
])
def test_reject_ambiguous_or_invalid_declarations(mutation):
    data = document()
    mutation(data)
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(data)


def test_probe_rabi_is_checked_for_effective_spectrum_values_only():
    data = document()
    data['model']['rabi_rad_per_us']['probe'] = 0.
    assert parse_run_profile({**data, 'analyses': [data['analyses'][1]]}).model.rabi_rad_per_us['probe'] == 0.
    with pytest.raises(PhysicsConfigurationError, match='positive effective probe Rabi'):
        parse_run_profile(data)
    data['analyses'][0]['overrides_rad_per_us']['probe_rabi'] = 1.
    parse_run_profile(data)
    data['analyses'][0]['axis'] = 'probe_rabi'
    data['analyses'][0]['overrides_rad_per_us'].pop('probe_rabi')
    data['analyses'][0].pop('scan_rad_per_us')
    data['analyses'][0]['values_rad_per_us'] = [0., 1.]
    with pytest.raises(PhysicsConfigurationError, match='positive effective probe Rabi'):
        parse_run_profile(data)
    data['analyses'][0]['values_rad_per_us'] = [1., 2.]
    assert parse_run_profile(data).analyses[0].values_rad_per_us == (1., 2.)


def test_duplicate_nested_json_key_is_rejected_at_public_boundary(tmp_path):
    data = json.dumps(document()).replace('"state_labels":', '"state_labels":[],"state_labels":')
    path = tmp_path / 'duplicate.json'
    path.write_text(data)
    with pytest.raises(PhysicsConfigurationError, match='duplicate JSON key'):
        load_run_profile(path)

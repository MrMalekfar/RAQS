"""Public Literature profile, CLI and serialization contracts."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rydberg_aoa.config.profile_document import profile_document
from rydberg_aoa.config.run_profile import load_run_profile, parse_run_profile
from rydberg_aoa.exceptions import PhysicsConfigurationError
from rydberg_aoa.simulation.profile_execution import execute_profile, save_profile_results

ROOT = Path(__file__).resolve().parents[1]
SHI = ROOT / 'examples/literature002/shi2021.json'
SU = ROOT / 'examples/literature003/su2025_main_peak.json'
BRANCH = ROOT / 'examples/literature003/su2025_branched_candidate.json'
JING = ROOT / 'examples/literature004/jing2020_resonant_lo.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.mark.parametrize('path', [SHI, SU, BRANCH, JING])
def test_real_profiles_round_trip(path):
    original = load_run_profile(path)
    encoded = json.loads(json.dumps(profile_document(original), allow_nan=False))
    assert parse_run_profile(encoded) == original


@pytest.mark.parametrize('path,mutate', [
    (JING, lambda d: d['model'].update(state_labels=['g', 'g', 'r', 's'])),
    (JING, lambda d: d['model']['population_jumps'][0].update(target=5)),
    (JING, lambda d: d['model']['population_jumps'][0].update(rate_per_us=-1)),
    (JING, lambda d: d['model'].update(frame='time_dependent')),
    (SU, lambda d: d['model']['state_labels'].__setitem__(1, d['model']['state_labels'][0])),
    (SU, lambda d: d['model']['population_jumps'][0].update(target=99)),
    (SU, lambda d: d['model']['population_jumps'][0].update(rate_per_us=-1)),
    (SU, lambda d: d['model'].update(frame='time_dependent')),
    (SU, lambda d: d['model']['drives'][0].update(field='unknown')),
    (SU, lambda d: d['model']['drives'].append(copy.deepcopy(d['model']['drives'][0]))),
])
def test_invalid_declarations_rejected(path, mutate):
    doc = read(path)
    mutate(doc)
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


def small_document(case):
    if case == 'jing':
        return read(JING)
    if case == 'shi':
        doc = read(SHI)
        rows = {a['name']: a for a in doc['analyses']}
        rows['fig2_probe']['scan_rad_per_us']['count'] = 5
        doc['analyses'] = [rows['fig2_probe'], rows['probe_threshold_checks']]
        return doc
    doc = read(SU)
    analysis = doc['analyses'][0]
    analysis['angles_deg'] = [0., 2., 4.]
    analysis['scan_rad_per_us'] = {'start': -60, 'stop': 60, 'count': 121}
    analysis['peak_window_rad_per_us'] = [-40, 40]
    analysis['quadrature'].update(temperature_k=0, initial_nodes=3, max_refinements=3)
    doc['model']['optical_readout']['density_m3'] = 1e14
    doc['model']['drives'][0]['rabi_rad_per_us'] = .1
    doc['model']['drives'][1]['rabi_rad_per_us'] = 12.
    doc['model']['optical_readout']['overlap'] = {'kind': 'none'}
    return doc


def run_cli(profile, output):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return subprocess.run([sys.executable, '-B', 'main.py', '--profile', str(profile),
                           '--output-dir', str(output), '--no-plots'], cwd=ROOT, env=env,
                          capture_output=True, text=True, errors='replace', timeout=180)


@pytest.mark.parametrize('case', ['jing', 'shi', 'su'])
def test_public_cli_matches_profile_api(case, tmp_path):
    doc = small_document(case)
    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps(doc), encoding='utf-8')
    report, result = execute_profile(load_run_profile(profile))
    expected = tmp_path / 'api'
    expected.mkdir()
    save_profile_results(expected, result)
    out = tmp_path / 'cli'
    process = run_cli(profile, out)
    assert process.returncode == 0, process.stderr
    actual_report = read(out / 'run_report.json')
    assert actual_report['mode'] == report['mode'] == 'literature'
    assert [a['name'] for a in actual_report['analyses']] == [a['name'] for a in report['analyses']]
    assert (out / 'profile.json').read_bytes() == profile.read_bytes()
    with np.load(out / 'simulation_arrays.npz', allow_pickle=False) as actual, \
         np.load(expected / 'simulation_arrays.npz', allow_pickle=False) as reference:
        assert set(actual.files) == set(reference.files)
        for name in actual.files:
            np.testing.assert_allclose(actual[name], reference[name], rtol=1e-12, atol=1e-12, err_msg=name)


@pytest.mark.parametrize('name', ['reference.json', 'benchmark.json'])
def test_comparison_inputs_are_not_run_profiles(name, tmp_path):
    source = ROOT / 'examples/literature004' / name
    with pytest.raises(PhysicsConfigurationError):
        load_run_profile(source)
    output = tmp_path / 'run'
    process = run_cli(source, output)
    assert process.returncode != 0
    assert not output.exists()


def test_real_literature_profiles_parse_without_arc_initialization():
    script = """import sys
from rydberg_aoa.config.run_profile import load_run_profile
from rydberg_aoa.config.profile_document import profile_document
for path in sys.argv[1:]:
    profile_document(load_run_profile(path))
assert 'arc' not in sys.modules
assert 'rydberg_aoa.config.atomic_config' not in sys.modules
"""
    process = subprocess.run([sys.executable, '-B', '-c', script, *map(str, (SHI, SU, BRANCH, JING))],
                             cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert process.returncode == 0, process.stderr

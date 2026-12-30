"""Jing (2020) Eq. (5) benchmark of the finite-probe resonant LO response."""

import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from rydberg_aoa.config.literature_profile import literature_profile_document
from rydberg_aoa.config.run_profile import load_run_profile, parse_run_profile
from rydberg_aoa.exceptions import PhysicsCalculationError
from rydberg_aoa.simulation.literature_comparison import compare_reference_data
from rydberg_aoa.simulation.profile_execution import execute_profile, save_profile_results
from rydberg_aoa.simulation.run_receipt import digest, write_json, write_run_receipt


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'examples/literature004'
PROFILE = FOLDER / 'jing2020_resonant_lo.json'
REFERENCE = FOLDER / 'reference.json'
POLICY = FOLDER / 'benchmark.json'
MANIFEST = FOLDER / 'manifest.json'

# Jing et al. reported cyclic MHz for the optical Rabi rates and decay.
# Rabi rates convert to rad/us, whereas the decay is a population rate in 1/us.
PROBE_RABI = 2 * np.pi * 5.7
COUPLING_RABI = 2 * np.pi * 0.97
DECAY_RATE = 2 * np.pi * 5.2
LO_WIDTH = PROBE_RABI * np.sqrt(
    2 * (COUPLING_RABI**2 + PROBE_RABI**2) / (2 * PROBE_RABI**2 + DECAY_RATE**2)
)
LO_RATIOS = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 1 / np.sqrt(3),
                      0.65, 0.75, 1., 1.25, 1.5, 2., 3., 4., 6., 8., 10.])
SATURATION_ABSORPTION = DECAY_RATE / (DECAY_RATE**2 + 2 * PROBE_RABI**2)
ATOL = 1e-12


def test_jing2020_reference_and_registry():
    registry = json.loads((ROOT / 'docs/benchmark-registry.json').read_text(encoding='utf-8'))
    entry = next(row for row in registry['benchmarks'] if row['id'] == 'jing2020')
    for key, path in (('reference_data', REFERENCE), ('benchmark_policy', POLICY)):
        assert ROOT / entry[key]['path'] == path
        assert entry[key]['sha256'] == digest(path)
    assert ROOT / entry['source_manifest'] == MANIFEST
    assert entry['source_manifest_sha256'] == digest(MANIFEST)
    profile_asset = next(asset for asset in entry['profiles'] if ROOT / asset['path'] == PROFILE)
    assert profile_asset['sha256'] == digest(PROFILE)

    policy = json.loads(POLICY.read_text(encoding='utf-8'))
    assert policy['profile_sha256'] == digest(PROFILE)
    assert policy['reference_sha256'] == digest(REFERENCE)
    assert policy['alignment'] == {'method': 'exact'}
    assert policy['atol'] == ATOL
    assert policy['rtol'] == 0.

    profile = load_run_profile(PROFILE)
    analysis = next(row for row in profile.analyses if row.name == 'resonant_lo')
    assert analysis.kind == 'spectrum'
    assert analysis.axis == 'rf_rabi'
    assert analysis.backend == 'direct'
    assert profile.model.rabi_rad_per_us['probe'] == pytest.approx(PROBE_RABI, abs=ATOL, rel=0.)
    assert profile.model.rabi_rad_per_us['coupling'] == pytest.approx(COUPLING_RABI, abs=ATOL, rel=0.)
    assert list(profile.model.detunings_rad_per_us.values()) == [0., 0., 0.]
    assert len(profile.model.population_jumps) == 1
    jump = profile.model.population_jumps[0]
    assert (jump.source, jump.target) == (2, 1)
    assert jump.rate_per_us == pytest.approx(DECAY_RATE, abs=ATOL, rel=0.)
    assert tuple(profile.model.dephasing_rates_per_us) == (0., 0., 0.)
    assert profile.model.transit_rate_per_us == 0.

    reference = json.loads(REFERENCE.read_text(encoding='utf-8'))
    assert reference['schema_version'] == 3
    assert reference['source']['kind'] == 'theory'
    assert reference['analysis'] == 'resonant_lo'
    assert reference['observable'] == 'absorption_per_rabi'
    assert reference['value_units'] == 'us/rad'
    assert reference['axis']['name'] == 'rf_rabi'
    assert reference['axis']['units'] == 'rad/us'
    assert reference['normalization'] == {'kind': 'probe_rabi'}
    assert reference['uncertainty']['kind'] == 'none'
    axis = np.asarray(reference['axis']['values'])
    np.testing.assert_array_equal(axis, analysis.values_rad_per_us)
    assert np.all(axis > 0) and np.all(np.diff(axis) > 0)
    np.testing.assert_allclose(axis / LO_WIDTH, LO_RATIOS, atol=ATOL, rtol=0.)
    expected = SATURATION_ABSORPTION * LO_RATIOS**2 / (1 + LO_RATIOS**2)
    np.testing.assert_allclose(reference['values'], expected, atol=ATOL, rtol=0.)


def test_jing2020_completed_run_and_independent_controls(tmp_path):
    profile = load_run_profile(PROFILE)
    report, result = execute_profile(profile)
    copyfile(PROFILE, tmp_path / 'profile.json')
    write_json(tmp_path / 'run_report.json', report)
    save_profile_results(tmp_path, result)
    write_run_receipt(tmp_path, ['profile.json', 'run_report.json', 'simulation_arrays.npz'], {})
    comparison = compare_reference_data(tmp_path, REFERENCE, benchmark_path=POLICY)
    assert comparison['comparison_kind'] == 'theoretical_reference'
    assert comparison['numerical_evidence']['stationary_states_certified'] == len(LO_RATIOS)
    assert comparison['numerical_evidence']['backend'] == 'direct'
    assert comparison['comparison']['passes']
    assert comparison['comparison']['accepted'] == [True] * len(LO_RATIOS)
    assert comparison['comparison']['max_abs_error'] <= ATOL

    direct = result['analyses']['resonant_lo']
    absorption = direct['absorption_per_rabi']
    # The half-saturation width and its 1/sqrt(3) fraction are actual grid knots.
    np.testing.assert_allclose(absorption[[6, 9]], SATURATION_ABSORPTION * np.array([0.25, 0.5]),
                               atol=ATOL, rtol=0.)
    rho = direct['density_matrices']
    # At exact resonance the optical coherence is purely imaginary and the
    # excited population balances its sole loss against the probe drive.
    np.testing.assert_allclose(rho[:, 0, 1].real, 0., atol=ATOL, rtol=0.)
    np.testing.assert_allclose(rho[:, 1, 1], PROBE_RABI**2 * absorption / DECAY_RATE,
                               atol=ATOL, rtol=0.)

    # Independent project-derived solution of stationarity and trace (see the
    # benchmark evidence_review.md), extending the paper's Eq. (5) to the full density.
    p, c, g = PROBE_RABI, COUPLING_RABI, DECAY_RATE
    for state, lo in zip(rho, LO_WIDTH * LO_RATIOS):
        b = p**2 / (g**2 + 2*p**2 + 2*p**2*(p**2 + c**2)/lo**2)
        d, e = b*p**2/lo**2, b*(p**2 + c**2)/lo**2
        expected = np.diag([1-b-d-e, b, d, e]).astype(complex)
        expected[0, 1] = -1j*g*b/p
        expected[0, 2] = -p*c*b/lo**2
        expected[0, 3] = 1j*c*g*b/(lo*p)
        expected[1, 3] = -c*b/lo
        expected += np.triu(expected, 1).conj().T
        np.testing.assert_allclose(state, expected, atol=ATOL, rtol=0.)

    document = literature_profile_document(profile)
    analysis = next(row for row in document['analyses'] if row['name'] == 'resonant_lo')
    analysis['backend'] = 'hermitian'
    hermitian_report, hermitian_result = execute_profile(parse_run_profile(document))
    assert hermitian_report['analyses'][0]['backend'] == 'hermitian'
    assert hermitian_report['analyses'][0]['stationary_states_certified'] == len(LO_RATIOS)
    hermitian = hermitian_result['analyses']['resonant_lo']
    for key in ('density_matrices', 'absorption_per_rabi'):
        np.testing.assert_allclose(hermitian[key], direct[key], atol=ATOL, rtol=0.)


def test_jing2020_zero_lo_is_nonunique():
    document = literature_profile_document(load_run_profile(PROFILE))
    analysis = next(row for row in document['analyses'] if row['name'] == 'resonant_lo')
    analysis['values_rad_per_us'] = [0.]
    # State 4 is uncoupled and does not decay in the declared idealized model.
    with pytest.raises(PhysicsCalculationError, match='uniqueness unresolved'):
        execute_profile(parse_run_profile(document))

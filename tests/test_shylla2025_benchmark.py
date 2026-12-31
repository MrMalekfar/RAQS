"""Measured Shylla et al. Fig. 4(a) comparison, distinct from a fit to the experiment."""

import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from rydberg_aoa.scripts import compare_shylla2025 as bench


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'examples/literature005'


def test_nist_source_and_declared_apparatus():
    doc, rows, provenance = bench.load_benchmark()
    assert provenance['registry_checked']
    source = provenance['manifest']['measurement']
    assert source['identifier'] == 'ark:/88434/mds2-3951'
    assert source['sha256'] == '10a39ce31e8aeae652eff09e564e46b2fd8928eb1f3dd7544140499646875d79'
    # Independent transcription of the three Fig. 4(a) EIT columns, in MHz.
    values = [[row[k] for k in ('coupling_rabi_mhz', 'eit_fwhm_mhz', 'fit_sd_mhz')] for row in rows]
    np.testing.assert_array_equal(values, [
        [.54, 4.1294, .309], [1.045, 4.188, .369], [1.539, 4.8385, .223],
        [2.091, 5.8067, .263], [2.525, 6.0668, .272], [2.831, 7.5822, .367],
    ])
    m = doc['model']
    assert 'population_reservoir' not in m
    assert m['fields']['probe']['direction_deg'] == 0
    assert m['fields']['coupling']['direction_deg'] == 180
    assert m['fields']['probe']['detuning_rad_per_us'] == 0
    assert m['fields']['probe']['wavelength_m'] == 852e-9
    assert m['fields']['coupling']['wavelength_m'] == 510e-9
    assert m['drives'][0]['rabi_rad_per_us'] == pytest.approx(6*np.pi)
    np.testing.assert_allclose([j['rate_per_us'] for j in m['population_jumps']],
                               np.array([5.2, .0051])*2*np.pi, rtol=1e-14)
    readout = m['optical_readout']
    assert readout['path_length_m'] == .05
    assert readout['overlap']['probe_waist_m'] == readout['overlap']['field_waist_m'] == .001
    q = doc['analyses'][0]['quadrature']
    assert q['temperature_k'] == 298.15
    kT = 1.380649e-23*298.15
    pressure_pa = 10**(7.592-3999/298.15)*101325/760
    assert readout['density_m3'] == pytest.approx(pressure_pa/kT, rel=1e-12)
    speed = np.sqrt(np.pi*kT/(2*2.20694695096e-25))
    assert m['transit_rate_per_us'] == pytest.approx(speed/2e3, rel=1e-12)
    assert readout['dipole_c_m'] == pytest.approx(2.0214*8.47835362e-30, rel=1e-8, abs=0)


def test_exact_settings_without_retuning():
    doc, rows, _ = bench.load_benchmark()
    original = copy.deepcopy(doc)
    assert bench.case_document(doc, rows[0]['coupling_rabi_mhz']) == doc
    for row in rows:
        expected = copy.deepcopy(original)
        mhz = row['coupling_rabi_mhz']
        expected['model']['drives'][1]['rabi_rad_per_us'] = 2*np.pi*mhz
        assert bench.case_document(doc, mhz) == expected
    assert original == doc


@pytest.mark.parametrize('terminal,first', [(97, 193), (193, 193), (385, 385)])
def test_second_solve_starts_at_actual_resolution_without_retuning(terminal, first):
    doc, rows, _ = bench.load_benchmark()
    case = bench.case_document(doc, rows[3]['coupling_rabi_mhz'])
    expected = copy.deepcopy(case)
    history = [[dict(nodes=129, spectral_points=49), dict(nodes=1025, spectral_points=terminal)]]
    repeat = bench.refined_case_document(case, {'numerical': {'quadrature_history': history}})
    assert case == expected
    expected['analyses'][0]['scan_rad_per_us']['count'] = first
    expected['analyses'][0]['quadrature']['initial_nodes'] = 1025
    assert repeat == expected


def test_refined_report_keeps_measurement_and_signed_shifts_separate(monkeypatch):
    doc, rows, _ = bench.load_benchmark()
    calls = []

    def analytic_solve(profile):
        a = profile.document()['analyses'][0]
        calls.append((a['quadrature']['initial_nodes'], a['scan_rad_per_us']['count']))
        x = np.linspace(-12., 12., 97)
        width = 4.5 if len(calls) == 1 else 4.
        result = dict(angle_0_refined_detuning_rad_per_us=x*2*np.pi,
                      angle_0_refined_contrast=1/(1+(2*x/width)**2),
                      fwhm_mhz=[width+.05])
        receipt = dict(quadrature_history=[[dict(nodes=513, spectral_points=len(x))]])
        return {'analyses': [receipt]}, {'analyses': {'main_peak': result}}

    monkeypatch.setattr(bench, 'execute_profile', analytic_solve)
    base = bench.compare_case(doc, rows[0], refine=True)
    assert calls == [(129, 49), (513, 193)]
    refined = base['refinement']
    assert base['fit_residual_mhz'] == pytest.approx(4.5-4.1294)
    assert refined['fit_residual_mhz'] == pytest.approx(4.-4.1294)
    assert refined['residual_over_fit_sd'] == pytest.approx((4.-4.1294)/.309)
    assert refined['crossing_fwhm_shift_mhz'] == pytest.approx(-.5)
    assert refined['fit_fwhm_shift_mhz'] == pytest.approx(-.5)


@pytest.mark.parametrize('name', ['manifest.json', 'reference.csv', 'shylla2025_cs_eit.json'])
def test_changed_byte_rejected_before_solving(tmp_path, name):
    folder = tmp_path / 'examples/literature005'
    shutil.copytree(BUNDLE, folder)
    (tmp_path/'docs').mkdir()
    shutil.copyfile(ROOT/'docs/benchmark-registry.json', tmp_path/'docs/benchmark-registry.json')
    path = folder / name
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError, match='checksum|registry'):
        bench.load_benchmark(tmp_path)


@pytest.mark.parametrize('replacement', [b'0.54,4.1294,0', b'0.54,NaN,0.1', b'1.045,4.1294,0.1'])
def test_bad_measurement_rejected_even_with_matching_local_hash(tmp_path, replacement):
    folder = tmp_path/'examples/literature005'
    shutil.copytree(BUNDLE, folder)
    csv = folder/'reference.csv'
    raw = csv.read_bytes().replace(b'0.54,4.1294,0.309', replacement)
    csv.write_bytes(raw)
    manifest = folder/'manifest.json'
    data = json.loads(manifest.read_bytes())
    data['reference_sha256'] = hashlib.sha256(raw).hexdigest()
    manifest.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='positive|increase'):
        bench.load_benchmark(tmp_path)


def test_fit_uses_full_width_and_ignores_samples_outside_window():
    x = np.linspace(-12, 12, 97)
    y = 1e-6*(.15 + .6/(1+(x/2.75)**2))
    y[abs(x) > 10] = 1000.
    fit = bench.fit_lorentzian(x, y)
    assert fit['sample_count'] == 81
    assert fit['fwhm_mhz'] == pytest.approx(5.5, abs=1e-10)
    assert fit['background'] == pytest.approx(.15e-6, abs=1e-16)
    assert fit['amplitude'] == pytest.approx(.6e-6, abs=1e-16)
    assert fit['rms_residual'] < 1e-16


@pytest.mark.parametrize('x,y', [
    ([-2, -1, 0, 1, 2], [1]*5),
    ([-2, -1, 0, 0, 2], [1, 2, 3, 2, 1]),
    ([-2, -1, 0, 1, 2], [1, 2, np.inf, 2, 1]),
    ([0, 1, 2, 3, 4], [5, 4, 3, 2, 1]),
])
def test_unresolved_fit_is_not_reported(x, y):
    with pytest.raises(ValueError):
        bench.fit_lorentzian(x, y)


def test_measured_case_with_real_thermal_solver():
    doc, rows, _ = bench.load_benchmark()
    case = bench.compare_case(doc, rows[0])
    assert case['numerical']['stationary_states_certified'] > 0
    assert case['numerical']['overlap_fraction'] == pytest.approx([.5])
    final = case['numerical']['quadrature_history'][0][-1]
    assert final['nodes'] > 129 and final['spectral_points'] > 49
    for axis in ('velocity', 'spectral'):
        assert final['max_'+axis+'_coherence_change'] <= final['coherence_bound']
        assert final[axis+'_metric_relative_change'] <= doc['analyses'][0]['quadrature']['metric_rtol']
    assert case['crossing_fwhm_mhz'] == final['fwhm_mhz']
    assert case['fit_residual_mhz'] == pytest.approx(case['fit']['fwhm_mhz']-4.1294)
    assert case['residual_over_fit_sd'] == pytest.approx(case['fit_residual_mhz']/.309)
    assert 'refinement' not in case

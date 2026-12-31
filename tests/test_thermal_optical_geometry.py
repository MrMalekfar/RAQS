"""A02. Independent geometry and Doppler limits for stationary Literature scans."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import Boltzmann, epsilon_0, hbar

from rydberg_aoa.config.profile_document import profile_document
from rydberg_aoa.config.run_profile import parse_run_profile
from rydberg_aoa.exceptions import PhysicsCalculationError, PhysicsConfigurationError
from rydberg_aoa.simulation.graph_literature_execution import (
    GraphStationarySolver, gaussian_overlap_fraction, optical_response,
    thermal_response, wavevectors,
)
from rydberg_aoa.simulation.profile_execution import execute_profile


SU = Path(__file__).resolve().parents[1] / 'examples/literature003/su2025_main_peak.json'


def control():
    """Small synthetic EIT scan using the same level topology as the Su example."""
    doc = json.loads(SU.read_bytes())
    doc['source']['assumptions'].append('Synthetic A02 geometry control with modified drive strengths.')
    model = doc['model']
    model['fields']['probe']['direction_deg'] = 31.
    model['fields']['coupling']['direction_deg'] = 211.
    model['drives'][0]['rabi_rad_per_us'] = .1
    model['drives'][1]['rabi_rad_per_us'] = 12.
    model['optical_readout'].update(
        density_m3=1e14,
        overlap=dict(kind='gaussian_beams', field='coupling', probe_waist_m=.0003,
                     field_waist_m=.00045, offset_m=.00005, application='interaction_path'),
    )
    analysis = doc['analyses'][0]
    analysis.update(angles_deg=[0., 5., 180.], peak_window_rad_per_us=[-40., 40.],
                    scan_rad_per_us=dict(start=-60., stop=60., count=121))
    analysis['quadrature'].update(velocity_axis_field='probe', temperature_k=0.,
                                  initial_nodes=3, max_refinements=3)
    return doc


@pytest.mark.parametrize('angle', [0., 1e-9, 27., 90., 153., 180., -27.])
def test_gaussian_fraction_against_direct_irradiance_integral(angle):
    # Integrate in physical x,y,z coordinates, without the analytic reduction.
    wp, wf, d, length = 3e-4, 4.5e-4, 7e-5, .0018
    theta = math.radians(angle)
    t, w = np.polynomial.hermite.hermgauss(32)
    u, v = np.polynomial.legendre.leggauss(32)
    x = t[:, None, None] * wp / math.sqrt(2)
    y = t[None, :, None] * wp / math.sqrt(2)
    z = u[None, None, :] * length / 2
    r2 = (x*math.cos(theta) - z*math.sin(theta))**2 + (y-d)**2
    intensity = np.exp(-2*r2/wf**2)
    expected = np.einsum('i,j,k,ijk->', w, w, v, intensity) / (2*math.pi)
    actual = gaussian_overlap_fraction(angle, wp, wf, d, length)
    assert actual == pytest.approx(expected, abs=2e-13, rel=0)


def test_gaussian_absolute_normalization_and_units():
    for angle in (0., 180.):
        assert gaussian_overlap_fraction(angle, .001, .001, 0., .02) == pytest.approx(.5)
        assert gaussian_overlap_fraction(angle, 1., 2., 1., 20.) == pytest.approx(.8 * math.exp(-.4))
    assert gaussian_overlap_fraction(42., 3., 4., 1., 50.) == pytest.approx(
        gaussian_overlap_fraction(42., .003, .004, .001, .05))
    with pytest.raises(PhysicsCalculationError):
        gaussian_overlap_fraction(0., .001, .001, 1., .02)


@pytest.mark.parametrize('application', ['density', 'interaction_path'])
def test_weight_before_beer_lambert(application):
    model = control()['model']
    read = model['optical_readout']
    read['overlap'].update(application=application, offset_m=0., field_waist_m=.0003)
    wavelength = model['fields']['probe']['wavelength_m']
    depth = 2*np.pi*read['path_length_m']/wavelength
    scale = -2*read['density_m3']*read['dipole_c_m']**2/(epsilon_0*hbar*1e6)
    on, off = np.array([.01-.02j]), np.array([-.02-.04j])
    chi, transmission, reference, fraction = optical_response(model, 0., on, off)
    expected = .5 * scale * (on if application == 'density' else on + off)
    expected_off = scale * off * (.5 if application == 'density' else 1.)
    assert fraction == pytest.approx(.5)
    np.testing.assert_allclose(chi, expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(transmission, np.exp(-depth*expected.imag), rtol=1e-13, atol=0)
    np.testing.assert_allclose(reference, np.exp(-depth*expected_off.imag), rtol=1e-13, atol=0)


@pytest.mark.parametrize('key,value', [
    ('probe_waist_m', 0.), ('field_waist_m', -1.), ('probe_waist_m', True),
    ('offset_m', -1.), ('offset_m', float('nan')), ('diameter_m', .001),
    ('field', 'probe'), ('field', 'unknown'), ('application', 'rabi'), ('kind', 'diffracting'),
])
def test_reject_bad_geometry(key, value):
    doc = control()
    doc['model']['optical_readout']['overlap'][key] = value
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


@pytest.mark.parametrize('axis', ['missing', None, False, 'coupling'])
def test_reject_unknown_axis_or_unscanned_transverse_shift(axis):
    # The coupling axis is collinear at both endpoints, but fails at 5 degrees.
    doc = control()
    doc['analyses'][0]['quadrature']['velocity_axis_field'] = axis
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


@pytest.mark.parametrize('method', ['tensor', 'convolution'])
def test_cold_rotated_geometry_matches_motionless_solver(method):
    doc = control()
    doc['analyses'][0]['quadrature']['method'] = method
    parsed = parse_run_profile(doc)
    model = parsed.document()['model']
    analysis = parsed.document()['analyses'][0]
    solver = GraphStationarySolver(model)
    grid = np.linspace(-.7, .7, 7)
    # Field order follows the parsed document, independent of the original JSON order.
    values = np.zeros((len(grid), len(model['fields'])))
    values[:, list(model['fields']).index('coupling')] = grid
    expected = solver.response(values)
    for angle in analysis['angles_deg']:
        actual = thermal_response(solver, model, analysis, angle, grid, 3)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)


@pytest.mark.parametrize('angle,sign', [(0., -1), (180., 1)])
def test_warm_collinear_against_independent_velocity_integral(angle, sign):
    doc = control()
    analysis = doc['analyses'][0]
    q = analysis['quadrature']
    q.update(temperature_k=1e-5, velocity_scale_ms=.03, n_sigma=8.)
    model = doc['model']
    solver = GraphStationarySolver(model)
    grid = np.linspace(-3., 3., 7)
    # Independent Gauss–Legendre rule in units of the axial thermal speed.
    t, w = np.polynomial.legendre.leggauss(96)
    t *= q['n_sigma']
    w *= np.exp(-t**2/2)
    v = t * math.sqrt(Boltzmann*q['temperature_k']/q['atom_mass_kg'])
    kp, kc = 2*np.pi*1e-6 / np.array([780e-9, 480e-9])
    expected = [np.average(solver.response(np.column_stack((-kp*v, delta-sign*kc*v))), weights=w)
                for delta in grid]
    for method in ('tensor', 'convolution'):
        q['method'] = method
        actual = thermal_response(solver, model, analysis, angle, grid, 129)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_rotating_input_and_axis_preserves_warm_oblique_response():
    doc = control()
    model, analysis = doc['model'], doc['analyses'][0]
    analysis['quadrature'].update(temperature_k=.001, velocity_scale_ms=.1)
    solver = GraphStationarySolver(model)
    grid = np.linspace(-10, 10, 51)
    expected = thermal_response(solver, model, analysis, 5., grid, 33)
    for field in model['fields'].values():
        field['direction_deg'] -= 31.
        field['angle_multiplier'] += .25
    np.testing.assert_allclose(thermal_response(solver, model, analysis, 5., grid, 33),
                               expected, rtol=0, atol=1e-13)
    rotated = wavevectors(model, 5., 'probe')
    assert rotated[0, 1] == pytest.approx(0., abs=1e-15)
    assert rotated[1, 1] > 0


def test_public_run_records_geometry_and_separate_convergence_checks():
    doc = control()
    profile = parse_run_profile(doc)
    assert profile_document(profile) == doc
    report, result = execute_profile(profile)
    record = report['analyses'][0]
    data = result['analyses'][record['name']]
    assert record['quadrature'] == doc['analyses'][0]['quadrature']
    assert record['velocity_axis_field'] == 'probe'
    assert record['velocity_axis_directions_deg'] == [31.] * 3
    assert record['field_directions_deg']['coupling'] == [211., 206., 31.]
    assert record['velocity_sigma_ms'] == record['gaussian_tail_probability_1d'] == 0.
    assert record['overlap'] == doc['model']['optical_readout']['overlap']
    assert record['overlap_relative_angles_deg'] == [180., 175., 0.]
    np.testing.assert_array_equal(record['overlap_fraction'], data['overlap_fraction'])
    assert data['overlap_fraction'][0] == data['overlap_fraction'][2] > data['overlap_fraction'][1]
    for history in record['quadrature_history']:
        final = history[-1]
        for axis in ('velocity', 'spectral'):
            assert final[f'max_{axis}_coherence_change'] <= final['coherence_bound']
            assert final[f'{axis}_metric_relative_change'] <= record['quadrature']['metric_rtol']


def test_underresolved_spectrum_is_rejected():
    doc = control()
    analysis = doc['analyses'][0]
    analysis['angles_deg'] = [0.]
    analysis['quadrature'].update(max_refinements=1, metric_rtol=1e-13)
    with pytest.raises(PhysicsCalculationError, match='spectral grid did not converge'):
        execute_profile(parse_run_profile(doc))


def test_underresolved_velocity_average_is_rejected():
    doc = control()
    analysis = doc['analyses'][0]
    analysis['angles_deg'] = [0.]
    analysis['quadrature'].update(temperature_k=1e-4, velocity_scale_ms=.1,
                                  max_refinements=1, coherence_atol=1e-14, coherence_rtol=0.)
    with pytest.raises(PhysicsCalculationError, match='velocity quadrature did not converge'):
        execute_profile(parse_run_profile(doc))


def test_velocity_axis_alone_and_warm_convergence_receipt():
    doc = control()
    doc['model']['optical_readout']['overlap'] = {'kind': 'none'}
    analysis = doc['analyses'][0]
    analysis['angles_deg'] = [0.]
    q = analysis['quadrature']
    q.update(temperature_k=1e-5, velocity_scale_ms=.03, initial_nodes=17)
    report, _ = execute_profile(parse_run_profile(doc))
    row = report['analyses'][0]
    assert row['overlap_relative_angles_deg'] is None
    assert row['overlap_fraction'] == [1.]
    assert row['velocity_sigma_ms'] == pytest.approx(math.sqrt(Boltzmann*1e-5/q['atom_mass_kg']))
    assert row['gaussian_tail_probability_1d'] == pytest.approx(math.erfc(q['n_sigma']/math.sqrt(2)))
    history = row['quadrature_history'][0]
    assert history[-1]['velocity_level'] > 0 and history[-1]['spectral_level'] > 0


def test_gaussian_only_and_legacy_receipts():
    doc = control()
    analysis = doc['analyses'][0]
    analysis['angles_deg'] = [0.]
    del analysis['quadrature']['velocity_axis_field']
    doc['model']['fields']['probe']['direction_deg'] = 0.
    doc['model']['fields']['coupling']['direction_deg'] = 180.
    report, _ = execute_profile(parse_run_profile(doc))
    assert report['analyses'][0]['velocity_axis_field'] is None
    assert report['analyses'][0]['velocity_axis_directions_deg'] == [0.]
    doc['model']['optical_readout']['overlap'] = {'kind': 'none'}
    legacy, _ = execute_profile(parse_run_profile(doc))
    assert 'velocity_axis_field' not in legacy['analyses'][0]
    assert 'overlap_fraction' not in legacy['analyses'][0]


def test_zero_drive_cannot_define_gaussian_illumination():
    doc = control()
    doc['model']['drives'][1]['rabi_rad_per_us'] = 0.
    with pytest.raises(PhysicsConfigurationError):
        parse_run_profile(doc)


def test_oblique_warm_tensor_against_lab_frame_gauss_hermite():
    # Use lab-frame velocities to check the rotated frame without calling
    # wavevectors or velocity_rule for the reference. Angles are 31 and 151 deg.
    doc = control()
    analysis = doc['analyses'][0]
    analysis['angles_deg'] = [60.]
    q = analysis['quadrature']
    q.update(method='tensor', temperature_k=1e-5, velocity_scale_ms=.03, n_sigma=8.)
    model = parse_run_profile(doc).document()['model']
    solver = GraphStationarySolver(model)
    grid = np.array([-1., 0., 1.])
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    v = nodes * math.sqrt(2*Boltzmann*q['temperature_k']/q['atom_mass_kg'])
    vz, vx = np.meshgrid(v, v)
    shifts = {}
    for name, direction, wavelength in (('probe', 31, 780e-9), ('coupling', 151, 480e-9)):
        theta = math.radians(direction)
        speed = vz*math.cos(theta) + vx*math.sin(theta)
        shifts[name] = -2*math.pi*1e-6 * speed.ravel()/wavelength
    detunings = np.column_stack([shifts[name] for name in model['fields']])
    coupling = list(model['fields']).index('coupling')
    expected = []
    for delta in grid:
        point = detunings.copy()
        point[:, coupling] += delta
        expected.append(np.dot(np.outer(weights, weights).ravel(), solver.response(point))/math.pi)
    actual = thermal_response(solver, model, analysis, 60., grid, 65)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)

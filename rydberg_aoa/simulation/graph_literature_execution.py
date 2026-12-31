"""Stationary graph model and certified thermal optical spectra (schema 3)."""

import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, epsilon_0, hbar
from scipy.special import ndtr
from scipy.signal import fftconvolve
from scipy.integrate import quad

from ..exceptions import PhysicsCalculationError
from ..config.graph_literature import field_directions_deg, parse_graph_literature
from ..config.laboratory import _real
from ..physics.hamiltonian.resolved_operators import resolved_hamiltonian, resolved_collapse_ops
from ..physics.lindblad.solve_steady_state_direct import AffineHermitianSteadyState
from ..physics.lindblad.create_transit_reset_collapse_ops import create_prepared_transit_reset_ops
from ..utils.validation import (
    STEADY_STATE_POSITIVITY_TOLERANCE, STEADY_STATE_TRACE_TOLERANCE,
    STEADY_STATE_STATIONARITY_ABS_TOLERANCE,
)
from .run_receipt import digest


def graph_operators(model, disabled=()):
    """H = H0 + sum(delta_field * H_field), with ordered tree ancestry."""
    n = len(model['state_labels'])
    fields = list(model['fields'])
    couplings = []
    offsets = np.zeros(n)
    coefficients = np.zeros((n, len(fields)))
    probe = None
    for edge in sorted(model['drives'], key=lambda row: row['target']):
        i, j = edge['source']-1, edge['target']-1
        offsets[j] = offsets[i] + edge['detuning_offset_rad_per_us']
        coefficients[j] = coefficients[i]
        coefficients[j, fields.index(edge['field'])] += 1
        if edge['name'] not in disabled:
            rabi = edge['rabi_rad_per_us'] * np.exp(1j * edge['phase_rad'])
            couplings.append((i, j, rabi))
        if edge['name'] == model['probe_drive']:
            probe = edge
    jumps = [(row['source'] - 1, row['target'] - 1, row['rate_per_us'])
             for row in model['population_jumps']]
    reservoir = model.get('population_reservoir')
    exchange = reservoir is not None and any(reservoir['loss_rates_per_us'])
    if exchange:
        offsets = np.append(offsets, 0.)
        coefficients = np.vstack((coefficients, np.zeros(len(fields))))
        jumps.extend((i, n, float(rate)) for i, rate in enumerate(reservoir['loss_rates_per_us']))
        jumps.extend((n, i, float(rate)) for i, rate in enumerate(reservoir['return_rates_per_us']))
        # Transit acts only on retained populations, with the ground self-jump.
        jumps.extend((i, 0, model['transit_rate_per_us']) for i in range(n))
    h = resolved_hamiltonian(offsets, couplings, dtype='dense')
    collapse = resolved_collapse_ops(len(offsets), jumps, model['dephasing_rates_per_us'])
    if not exchange:
        collapse += create_prepared_transit_reset_ops(model['transit_rate_per_us'], n, 0)
    return h, coefficients, collapse, probe


class GraphStationarySolver(AffineHermitianSteadyState):
    """Graph route adapter for the shared affine stationary solver."""

    def __init__(self, model, disabled=()):
        h, coefficients, collapse, self.probe = graph_operators(model, disabled)
        super().__init__(h, collapse, coefficients, context='LIT-003')
        self.retained_count = len(model['state_labels'])
        self.reservoir = model.get('population_reservoir')
        self.population_budget = None if self.reservoir is None else {'states_checked': 0}
        self.inactive_fields = {name for name in model['fields'] if not any(
            edge['field'] == name and edge['name'] not in disabled and edge['rabi_rad_per_us'] > 0
            for edge in model['drives'])}

    def solve(self, detunings):
        rho = super().solve(detunings)
        if self.reservoir is not None:
            populations = np.diagonal(rho, axis1=1, axis2=2).real
            retained = populations[:, :self.retained_count]
            external = (populations[:, self.retained_count] if self.n > self.retained_count
                        else np.zeros(len(rho)))
            retained_total = retained.sum(axis=1)
            loss = retained @ np.asarray(self.reservoir['loss_rates_per_us'], dtype=float)
            returned = external * math.fsum(self.reservoir['return_rates_per_us'])
            imbalance = abs(loss-returned)
            budget_error = abs(retained_total+external-1.)
            quantities = (retained_total, external, loss, returned, imbalance, budget_error)
            if (not all(np.isfinite(value).all() for value in quantities)
                    or retained.min() < -STEADY_STATE_POSITIVITY_TOLERANCE
                    or external.min() < -STEADY_STATE_POSITIVITY_TOLERANCE
                    or budget_error.max() > STEADY_STATE_TRACE_TOLERANCE
                    or imbalance.max() > STEADY_STATE_STATIONARITY_ABS_TOLERANCE):
                raise PhysicsCalculationError('LIT-003: NUM-SS-001 rejected stationary population budget.')
            extrema = {
                'min_retained_population': float(retained_total.min()),
                'max_external_population': float(external.max()),
                'max_loss_flux_per_us': float(loss.max()),
                'max_return_flux_per_us': float(returned.max()),
                'max_flux_imbalance_per_us': float(imbalance.max()),
                'max_budget_error': float(budget_error.max()),
            }
            for name, value in extrema.items():
                previous = self.population_budget.get(name, value)
                self.population_budget[name] = (min(previous, value) if name.startswith('min')
                                                else max(previous, value))
            self.population_budget['states_checked'] += len(rho)
        return rho

    def response(self, detunings):
        p = self.probe
        rho = self.solve(detunings)
        return rho[:, p['source']-1, p['target']-1] * np.exp(1j*p['phase_rad']) / p['rabi_rad_per_us']


def wavevectors(model, angle, velocity_axis_field=None):
    """Columns are longitudinal and transverse k in rad/us per (m/s)."""
    magnitude = 2*np.pi*1e-6 / np.array([f['wavelength_m'] for f in model['fields'].values()])
    if velocity_axis_field is None:
        directions = np.deg2rad([f['direction_deg']+f['angle_multiplier']*angle for f in model['fields'].values()])
        return magnitude[:, None]*np.stack((np.cos(directions), np.sin(directions)), axis=1)

    directions = field_directions_deg(model, angle)
    reference = directions[velocity_axis_field]
    relative = np.array([_real(value-reference, 'relative velocity direction') % 360.
                         for value in directions.values()])
    radians = np.deg2rad(relative)
    longitudinal, transverse = np.cos(radians), np.sin(radians)
    transverse[np.isin(relative, (0., 180.))] = 0.
    longitudinal[np.isin(relative, (90., 270.))] = 0.
    return magnitude[:, None]*np.stack((longitudinal, transverse), axis=1)


def velocity_rule(q, count):
    sigma = math.sqrt(Boltzmann*q['temperature_k']/q['atom_mass_kg'])
    if sigma == 0:
        return np.array([0.]), np.array([1.]), sigma
    # Composite trapezoid on a sinh map; resolution is refined explicitly.
    extent = np.arcsinh(q['n_sigma']*sigma/q['velocity_scale_ms'])
    u = np.linspace(-extent, extent, count)
    v = q['velocity_scale_ms']*np.sinh(u)
    w = np.exp(-0.5*(v/sigma)**2)*q['velocity_scale_ms']*np.cosh(u)
    w[[0, -1]] *= 0.5
    return v, w/w.sum(), sigma


def _average(solver, base, scan_index, grid, shifts, weights):
    result = np.empty(len(grid), complex)
    # Chunk both axes to bound the number of dense N^2 systems held in memory.
    batch = max(1, min(1024, 2_000_000 // solver.n**4))
    for i, delta in enumerate(grid):
        value = base.copy()
        value[scan_index] = delta
        response = 0j
        for j in range(0, len(weights), batch):
            section = slice(j, j+batch)
            response += np.dot(weights[section], solver.response(value + shifts[section]))
        result[i] = response
    return result


def thermal_response(solver, model, analysis, angle, grid, nodes):
    q = analysis['quadrature']
    v, w, sigma = velocity_rule(q, nodes)
    k = wavevectors(model, angle, q.get('velocity_axis_field'))
    index = list(model['fields']).index(analysis['scan_field'])
    base = np.array([f['detuning_rad_per_us'] for f in model['fields'].values()])
    if analysis['scan_field'] in solver.inactive_fields:
        # Removing the field edges partitions the tree into coherent blocks.
        # Their common energy shifts do not change populations or the probe
        # coherence under the declared independent jump/projector dissipators.
        # This is exact only when the probe field itself is active (schema gate).
        constant = _average(solver, base, index, grid[:1], -v[:, None]*k[:, 0], w)
        if np.all(abs(k[[i for i, name in enumerate(model['fields']) if name not in solver.inactive_fields], 1]) < 1e-12):
            return np.repeat(constant, len(grid))
    if q['method'] == 'tensor':
        if np.all(abs(k[:, 1]) < 1e-12) or sigma == 0:
            return _average(solver, base, index, grid, -v[:, None]*k[:, 0], w)
        shift = -(v[:, None, None]*k[:, 0] + v[None, :, None]*k[:, 1]).reshape(-1, len(base))
        return _average(solver, base, index, grid, shift, np.outer(w, w).ravel())
    width = abs(k[index, 1])*sigma
    if (q.get('velocity_axis_field') is not None or model['optical_readout']['overlap']['kind'] == 'gaussian_beams') and width <= 1e-12:
        return _average(solver, base, index, grid, -v[:, None]*k[:, 0], w)
    step = grid[1]-grid[0]
    padding = int(np.ceil(q['n_sigma']*width/step)) if width > 1e-12 else 0
    expanded = grid[0] + np.arange(-padding, len(grid)+padding)*step
    response = _average(solver, base, index, expanded, -v[:, None]*k[:, 0], w)
    if not padding:
        return response
    # The transverse integral is a Gaussian convolution of the complex
    # longitudinal response. Integrate each kernel bin's Gaussian probability.
    offsets = np.arange(-padding, padding+1)
    weights = ndtr((offsets+0.5)*step/width)-ndtr((offsets-0.5)*step/width)
    weights /= weights.sum()
    return fftconvolve(response, weights, mode='valid')


def cylinder_overlap_fraction(angle_deg, diameter, length):
    """Intersection of two equal finite cylinders whose axes cross centrally."""
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    if abs(s) < 1e-12:
        return 1.0
    radius = diameter/2
    half = length/2

    def clip(poly, normal, bound):
        out = []
        for a, b in zip(poly, poly[1:]+poly[:1]):
            da, db = np.dot(normal, a)-bound, np.dot(normal, b)-bound
            if da <= 0:
                out.append(a)
            if (da <= 0) != (db <= 0):
                out.append(a+(b-a)*da/(da-db))
        return out

    def section(t):
        # t=arcsin(y/r) removes the endpoint square-root singularity.
        a = radius*np.cos(t)
        polygon = [np.array(p) for p in [(-half,-a),(half,-a),(half,a),(-half,a)]]
        for normal, bound in (((c,s),half),((-c,-s),half),((-s,c),a),((s,-c),a)):
            polygon = clip(polygon, normal, bound)
        if len(polygon) < 3:
            return 0.
        p = np.array(polygon)
        area = abs(np.dot(p[:,0], np.roll(p[:,1], -1))-np.dot(p[:,1], np.roll(p[:,0], -1)))/2
        return area*radius*np.cos(t)
    volume, error = quad(section, 0, np.pi/2, epsabs=1e-12*np.pi*radius**2*length, epsrel=1e-9, limit=200)
    fraction = 2*volume/(np.pi*radius**2*length)
    if not np.isfinite(fraction) or not 0 < fraction <= 1+1e-10 or error > 1e-8*np.pi*radius**2*length:
        raise PhysicsCalculationError('LIT-003: unresolved overlap volume.')
    return fraction


def gaussian_overlap_fraction(angle_deg, probe_waist_m, field_waist_m, offset_m, length):
    """Probe-intensity-weighted mean field intensity, relative to its peak."""
    angle = _real(angle_deg, 'Gaussian relative angle')
    wp = _real(probe_waist_m, 'probe waist [m]', positive=True)
    wf = _real(field_waist_m, 'field waist [m]', positive=True)
    offset = _real(offset_m, 'beam offset [m]', nonnegative=True)
    length = _real(length, 'probe path length [m]', positive=True)
    reduced = angle % 180.
    if reduced == 0.:
        sine, cosine = 0., 1.
    elif reduced == 90.:
        sine, cosine = 1., 0.
    else:
        sine = abs(math.sin(math.radians(reduced)))
        cosine = abs(math.cos(math.radians(reduced)))

    # Scaled hypotenuses avoid overflowing A or B even for very large waists.
    a_scale = max(wf, wp*cosine)
    a = math.hypot(wf/a_scale, (wp*cosine)/a_scale)
    b_scale = max(wf, wp)
    b = math.hypot(wf/b_scale, wp/b_scale)
    try:
        attenuation = math.exp(-2*((offset/b_scale)/b)**2)
        if sine == 0.:
            longitudinal = 1.
        else:
            log_u = (math.log(sine) + math.log(length) - math.log(a_scale)
                     - math.log(a) - math.log(2.)/2)
            if log_u > math.log(27.):
                # erf(u) rounds to one. Evaluate its ratio without forming
                # an unrepresentably large u.
                longitudinal = math.exp(math.log(math.sqrt(math.pi)/2) - log_u)
            else:
                u = math.exp(log_u)
                # The quadratic correction is below floating-point precision
                # in the small-u limit.
                longitudinal = (math.sqrt(math.pi)/2 * (math.erf(u)/u)
                                if u*u > np.finfo(float).eps else 1.)
        fraction = ((wf/a_scale)/a) * ((wf/b_scale)/b) * attenuation * longitudinal
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise PhysicsCalculationError('LIT-003: unresolved Gaussian overlap fraction.') from exc
    if not math.isfinite(fraction) or not 0. < fraction <= 1.:
        raise PhysicsCalculationError('LIT-003: unresolved Gaussian overlap fraction.')
    return fraction


def optical_response(model, angle, coherence, background):
    read = model['optical_readout']
    probe = next(e for e in model['drives'] if e['name'] == model['probe_drive'])
    wavelength = model['fields'][probe['field']]['wavelength_m']
    factor = -2*read['density_m3']*read['dipole_c_m']**2/(epsilon_0*hbar*1e6)
    chi, chi0 = factor*coherence, factor*background
    depth = 2*np.pi*read['path_length_m']/wavelength
    overlap = read['overlap']
    fraction = 1.
    if overlap['kind'] in ('equal_cylinders', 'gaussian_beams'):
        if overlap['kind'] == 'gaussian_beams':
            directions = field_directions_deg(model, angle)
            relative = _real(directions[overlap['field']]-directions[probe['field']], 'relative overlap direction')
            fraction = gaussian_overlap_fraction(
                relative, overlap['probe_waist_m'], overlap['field_waist_m'],
                overlap['offset_m'], read['path_length_m'])
        else:
            field = model['fields'][overlap['field']]
            p = model['fields'][probe['field']]
            relative = field['direction_deg']-p['direction_deg']+(field['angle_multiplier']-p['angle_multiplier'])*angle
            fraction = cylinder_overlap_fraction(relative, overlap['diameter_m'], read['path_length_m'])
        if overlap['application'] == 'density':
            chi, chi0 = fraction*chi, fraction*chi0
        else:
            chi = fraction*chi+(1-fraction)*chi0
    transmitted, reference = np.exp(-depth*chi.imag), np.exp(-depth*chi0.imag)
    if not np.isfinite(transmitted).all() or not np.isfinite(reference).all():
        raise PhysicsCalculationError('LIT-003: nonfinite transmission.')
    return chi, transmitted, reference, fraction


def peak_metrics(grid, contrast, window):
    candidates = np.flatnonzero((grid >= window[0]) & (grid <= window[1]))
    if not len(candidates):
        raise PhysicsCalculationError('LIT-003: peak window has no grid samples.')
    i = candidates[np.argmax(contrast[candidates])]
    height = contrast[i]
    if height <= 0 or i in (0, len(grid)-1) or i in (candidates[0], candidates[-1]):
        raise PhysicsCalculationError('LIT-003: positive interior EIT maximum required.')
    half = height/2
    left = np.flatnonzero(contrast[:i] <= half)
    right = np.flatnonzero(contrast[i+1:] <= half)+i+1
    if not len(left) or not len(right):
        raise PhysicsCalculationError('LIT-003: EIT half-height crossings outside grid.')
    a, b = left[-1], right[0]
    lo = np.interp(half, contrast[a:a+2], grid[a:a+2])
    hi = np.interp(half, contrast[b-1:b+1][::-1], grid[b-1:b+1][::-1])
    return np.array([height, (hi-lo)/(2*np.pi), grid[i]/(2*np.pi)])


def _angle_analysis(model, analysis):
    solver = GraphStationarySolver(model)
    background = GraphStationarySolver(model, analysis['reference_drives_off'])
    scan = analysis['scan_rad_per_us']
    q = analysis['quadrature']
    angles = np.asarray(analysis['angles_deg'])
    original_grid = np.linspace(scan['start'], scan['stop'], scan['count'])
    rows, histories = [], []
    refined = {}
    for angle in angles:
        history = []
        previous_grid = None
        velocity_level = 0
        for spectral_level in range(q['max_refinements']+1):
            factor = 2**spectral_level
            grid = np.linspace(scan['start'], scan['stop'], (scan['count']-1)*factor+1)
            previous = None
            # Reuse the last converged velocity resolution as the next starting
            # estimate, but check it against its coarser predecessor on this grid.
            for level in range(max(0, velocity_level-1), q['max_refinements']+1):
                nodes = (q['initial_nodes']-1)*2**level+1
                coherence = thermal_response(solver, model, analysis, angle, grid, nodes)
                base = thermal_response(background, model, analysis, angle, grid, nodes)
                chi, transmission, reference, fraction = optical_response(model, angle, coherence, base)
                contrast = transmission-reference
                metrics = peak_metrics(grid, contrast, analysis['peak_window_rad_per_us'])
                observed = np.stack((coherence, base))
                check = {'spectral_level': spectral_level, 'velocity_level': level, 'nodes': nodes,
                         'spectral_points': len(grid), 'peak_height': float(metrics[0]), 'fwhm_mhz': float(metrics[1])}
                history.append(check)
                bound = q['coherence_atol']+q['coherence_rtol']*np.max(abs(observed))
                if previous is not None:
                    difference = np.max(abs(observed-previous[0]))
                    metric_error = np.max(abs(metrics[:2]-previous[1][:2])/abs(metrics[:2]))
                    check.update(max_velocity_coherence_change=float(difference), coherence_bound=float(bound),
                                 velocity_metric_relative_change=float(metric_error))
                    if difference <= bound and metric_error <= q['metric_rtol']:
                        velocity_level = level
                        break
                previous = observed, metrics
            else:
                raise PhysicsCalculationError(f'LIT-003: angle {angle} velocity quadrature did not converge: {history!r}')
            if previous_grid is not None:
                difference = np.max(abs(observed[:, ::2]-previous_grid[0]))
                metric_error = np.max(abs(metrics[:2]-previous_grid[1][:2])/abs(metrics[:2]))
                check.update(max_spectral_coherence_change=float(difference), spectral_metric_relative_change=float(metric_error))
                if difference <= bound and metric_error <= q['metric_rtol']:
                    rows.append((coherence[::factor], base[::factor], chi[::factor], transmission[::factor], reference[::factor], contrast[::factor], fraction, *metrics))
                    index = len(rows)-1
                    refined.update({f'angle_{index}_refined_{key}': value for key, value in {
                        'detuning_rad_per_us': grid, 'normalized_coherence': coherence,
                        'background_normalized_coherence': base, 'susceptibility': chi,
                        'transmission': transmission, 'reference_transmission': reference, 'contrast': contrast}.items()})
                    break
            previous_grid = observed, metrics
        else:
            raise PhysicsCalculationError(f'LIT-003: angle {angle} spectral grid did not converge: {history!r}')
        histories.append(history)
    keys = ('normalized_coherence', 'background_normalized_coherence', 'susceptibility', 'transmission', 'reference_transmission',
            'contrast', 'overlap_fraction', 'peak_height', 'fwhm_mhz', 'peak_center_mhz')
    result = {key: np.asarray(column) for key, column in zip(keys, zip(*rows))}
    result.update(refined)
    result.update(axis_deg=angles, detuning_rad_per_us=original_grid,
                  relative_peak_height=result['peak_height']/result['peak_height'][0],
                  spectral_merit_per_mhz=result['peak_height']/result['peak_height'][0]/result['fwhm_mhz'])
    receipt = {'name': analysis['name'], 'kind': analysis['kind'], 'axis': 'crossing_angle', 'point_count': len(angles),
               'normalization_angle_deg': float(angles[0]), 'quadrature_history': histories,
               'stationary_states_certified': solver.count+background.count}
    receipt.update({k: min(v, background.metrics[k]) if k.startswith('min') else max(v, background.metrics[k]) for k,v in solver.metrics.items()})
    if solver.population_budget is not None:
        receipt['population_budget'] = {'signal': solver.population_budget,
                                        'reference': background.population_budget}
    overlap = model['optical_readout']['overlap']
    axis = q.get('velocity_axis_field')
    if overlap['kind'] == 'gaussian_beams' or axis is not None:
        directions = [field_directions_deg(model, angle) for angle in angles]
        probe_field = solver.probe['field']
        sigma = math.sqrt(Boltzmann*q['temperature_k']/q['atom_mass_kg'])
        receipt.update(
            quadrature=dict(q), velocity_axis_field=axis,
            velocity_axis_directions_deg=[row[axis] if axis is not None else 0. for row in directions],
            field_directions_deg={field: [row[field] for row in directions] for field in model['fields']},
            velocity_sigma_ms=sigma,
            gaussian_tail_probability_1d=(math.erfc(q['n_sigma']/math.sqrt(2.)) if sigma else 0.),
            overlap=dict(overlap), overlap_fraction=result['overlap_fraction'].tolist(),
            overlap_relative_angles_deg=([row[overlap['field']]-row[probe_field] for row in directions]
                                         if overlap['kind'] != 'none' else None))
    return receipt, result


def execute_graph_literature(profile, diagnostics_only=False):
    doc = parse_graph_literature(profile.document()).document()
    root = Path(__file__).resolve().parents[1]
    paths = ('config/graph_literature.py', 'simulation/graph_literature_execution.py', 'utils/validation.py',
             'physics/lindblad/solve_steady_state_direct.py', 'physics/lindblad/create_transit_reset_collapse_ops.py',
             'physics/hamiltonian/resolved_operators.py')
    report = {'schema_version': 3, 'input_schema_version': 3, 'mode': 'literature', 'diagnostics_only': diagnostics_only,
              'measurement': {'mode': 'literature'}, 'source': doc['source'], 'model': doc['model'],
              'scope': 'Declared stationary rotating-frame tree, thermal Maxwell average, lumped optical transmission.',
              'implementation_sha256': {name: digest(root/name) for name in paths}, 'analyses': []}
    if diagnostics_only:
        report['declared_analyses'] = doc['analyses']
        return report, None
    result = {'measurement_mode': 'literature', 'analyses': {}}
    for analysis in doc['analyses']:
        receipt, arrays = _angle_analysis(doc['model'], analysis)
        report['analyses'].append(receipt)
        result['analyses'][analysis['name']] = arrays
    return report, result

"""Stationary graph model and certified thermal optical spectra (schema 3)."""

import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, epsilon_0, hbar
from scipy.special import ndtr
from scipy.signal import fftconvolve
from scipy.integrate import quad

from ..exceptions import PhysicsCalculationError
from ..config.graph_literature import parse_graph_literature
from ..physics.lindblad.solve_steady_state_direct import _hermitian_basis
from ..physics.lindblad.create_transit_reset_collapse_ops import create_prepared_transit_reset_ops
from ..utils import validation as gate
from .run_receipt import digest


def graph_operators(model, disabled=()):
    """H = H0 + sum(delta_field * H_field), with ordered tree ancestry."""
    import qutip
    n = len(model['state_labels'])
    fields = list(model['fields'])
    h = np.zeros((n, n), complex)
    offsets = np.zeros(n)
    coefficients = np.zeros((n, len(fields)))
    probe = None
    for edge in sorted(model['drives'], key=lambda row: row['target']):
        i, j = edge['source']-1, edge['target']-1
        offsets[j] = offsets[i] + edge['detuning_offset_rad_per_us']
        coefficients[j] = coefficients[i]
        coefficients[j, fields.index(edge['field'])] += 1
        if edge['name'] not in disabled:
            h[j, i] = -0.5 * edge['rabi_rad_per_us'] * np.exp(1j*edge['phase_rad'])
            h[i, j] = h[j, i].conjugate()
        if edge['name'] == model['probe_drive']:
            probe = edge
    h += np.diag(offsets)
    basis = [qutip.basis(n, i) for i in range(n)]
    collapse = [np.sqrt(j['rate_per_us']) * basis[j['target']-1] * basis[j['source']-1].dag()
                for j in model['population_jumps'] if j['rate_per_us'] > 0]
    collapse += [np.sqrt(rate) * basis[i].proj() for i, rate in enumerate(model['dephasing_rates_per_us'], 1) if rate > 0]
    collapse += create_prepared_transit_reset_ops(model['transit_rate_per_us'], n, 0)
    return qutip.Qobj(h), coefficients, collapse, probe


class GraphStationarySolver:
    """Batch direct solve in an orthonormal Hermitian basis, no density repair."""
    def __init__(self, model, disabled=()):
        import qutip
        h, coefficients, collapse, self.probe = graph_operators(model, disabled)
        self.n = n = h.shape[0]
        self.basis = _hermitian_basis(n)
        transform = self.basis.conj().T
        generator = qutip.liouvillian(h, collapse).full()
        self.complex_base = transform @ generator @ self.basis
        self.base = self.complex_base.real
        self.slopes = []
        self.imaginary_slopes = []
        self.inactive_fields = {name for name in model['fields'] if not any(
            edge['field'] == name and edge['name'] not in disabled and edge['rabi_rad_per_us'] > 0
            for edge in model['drives'])}
        for column in coefficients.T:
            diagonal = qutip.Qobj(np.diag(column))
            liou = qutip.liouvillian(diagonal, []).full()
            slope = transform @ liou @ self.basis
            self.slopes.append(slope.real)
            self.imaginary_slopes.append(slope.imag)
        self.slopes = np.asarray(self.slopes)
        self.imaginary_slopes = np.asarray(self.imaginary_slopes)
        self.count = 0
        self.metrics = {'max_trace_error': 0., 'max_hermiticity_error': 0., 'min_density_eigenvalue': 1.,
                        'max_stationarity_residual': 0., 'max_stationarity_residual_rel': 0., 'max_condition_number': 0.}

    def solve(self, detunings):
        n = self.n
        dim = n*n
        generator = self.base + np.einsum('bf,fij->bij', detunings, self.slopes)
        weight = np.mean(np.abs(generator), axis=(1, 2))
        if not np.all(np.isfinite(generator)) or np.any(weight <= 0):
            raise PhysicsCalculationError('LIT-003: invalid stationary generator.')
        system = generator.copy()
        system[:, 0, :] = 0
        system[:, 0, :n] = weight[:, None]
        rhs = np.zeros((len(detunings), dim, 1))
        rhs[:, 0, 0] = weight
        singular = np.linalg.svd(system, compute_uv=False)
        if np.any(singular[:, -1] <= np.finfo(float).eps * dim * singular[:, 0]):
            raise PhysicsCalculationError('LIT-003: unresolved numerical stationary rank.')
        coordinates = np.linalg.solve(system, rhs)[..., 0]
        rho = (coordinates @ self.basis.T).reshape((-1, n, n)).transpose(0, 2, 1)
        trace = abs(np.trace(rho, axis1=1, axis2=2)-1)
        herm = np.max(abs(rho-rho.conj().transpose(0, 2, 1)), axis=(1, 2))
        eig = np.linalg.eigvalsh((rho+rho.conj().transpose(0, 2, 1))/2)[:, 0]
        imaginary = self.complex_base.imag + np.einsum('bf,fij->bij', detunings, self.imaginary_slopes)
        real_residual = np.einsum('bij,bj->bi', generator, coordinates)
        imag_residual = np.einsum('bij,bj->bi', imaginary, coordinates)
        residual = np.sqrt(np.sum(real_residual**2 + imag_residual**2, axis=1))
        relative = residual / np.sqrt(np.sum(generator**2 + imaginary**2, axis=(1, 2)))
        metrics = (trace, herm, eig, residual, relative, singular[:, 0]/singular[:, -1])
        if not all(np.isfinite(v).all() for v in metrics) or (
            trace.max() > gate.STEADY_STATE_TRACE_TOLERANCE or
            herm.max() > gate.STEADY_STATE_HERMITICITY_TOLERANCE or
            eig.min() < -gate.STEADY_STATE_POSITIVITY_TOLERANCE or
            residual.max() > gate.STEADY_STATE_STATIONARITY_ABS_TOLERANCE or
            relative.max() > gate.STEADY_STATE_STATIONARITY_REL_TOLERANCE):
            raise PhysicsCalculationError('LIT-003: NUM-SS-001 rejected graph density state.')
        for name, value in zip(self.metrics, metrics):
            self.metrics[name] = min(self.metrics[name], float(value.min())) if name.startswith('min') else max(self.metrics[name], float(value.max()))
        self.count += len(detunings)
        return rho

    def response(self, detunings):
        p = self.probe
        rho = self.solve(detunings)
        return rho[:, p['source']-1, p['target']-1] * np.exp(1j*p['phase_rad']) / p['rabi_rad_per_us']


def wavevectors(model, angle):
    """Columns are longitudinal and transverse k in rad/us per (m/s)."""
    directions = np.deg2rad([f['direction_deg']+f['angle_multiplier']*angle for f in model['fields'].values()])
    magnitude = 2*np.pi*1e-6 / np.array([f['wavelength_m'] for f in model['fields'].values()])
    return magnitude[:, None]*np.stack((np.cos(directions), np.sin(directions)), axis=1)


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
    k = wavevectors(model, angle)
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


def optical_response(model, angle, coherence, background):
    read = model['optical_readout']
    probe = next(e for e in model['drives'] if e['name'] == model['probe_drive'])
    wavelength = model['fields'][probe['field']]['wavelength_m']
    factor = -2*read['density_m3']*read['dipole_c_m']**2/(epsilon_0*hbar*1e6)
    chi, chi0 = factor*coherence, factor*background
    depth = 2*np.pi*read['path_length_m']/wavelength
    overlap = read['overlap']
    fraction = 1.
    if overlap['kind'] == 'equal_cylinders':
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
    return receipt, result


def execute_graph_literature(profile, diagnostics_only=False):
    doc = parse_graph_literature(profile.document()).document()
    root = Path(__file__).resolve().parents[1]
    paths = ('config/graph_literature.py', 'simulation/graph_literature_execution.py', 'utils/validation.py',
             'physics/lindblad/solve_steady_state_direct.py', 'physics/lindblad/create_transit_reset_collapse_ops.py')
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

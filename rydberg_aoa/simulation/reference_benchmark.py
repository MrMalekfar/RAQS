"""Versioned reference data and comparison policies for completed Literature runs."""

import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from ..config.run_profile import _reject_constant, _unique_object


LADDER_OBSERVABLES = {
    'coherence_rho12': ('spectrum', 'dimensionless', True),
    'normalized_coherence_rho12': ('spectrum', 'us/rad', True),
    'absorption_per_rabi': ('spectrum', 'us/rad', False),
    'poles_rad_per_us': ('poles', 'rad/us', True),
}


ANGLE_UNITS = {
    'peak_height': 'dimensionless', 'relative_peak_height': 'dimensionless',
    'fwhm_mhz': 'MHz', 'peak_center_mhz': 'MHz', 'overlap_fraction': 'dimensionless',
    'spectral_merit_per_mhz': '1/MHz',
}

_GRAPH_SPECTRA = {
    'normalized_coherence': ('us/rad', True),
    'background_normalized_coherence': ('us/rad', True),
    'susceptibility': ('dimensionless', True),
    'transmission': ('dimensionless', False),
    'reference_transmission': ('dimensionless', False),
    'contrast': ('dimensionless', False),
}


def match_unordered_roots(observed, reference):
    """Align unordered roots by minimum maximum matching distance per grid point."""
    observed, reference = np.asarray(observed), np.asarray(reference)
    if (observed.shape != reference.shape or observed.ndim != 2 or
            observed.shape[1] not in (2, 3) or not np.isfinite(observed).all() or not np.isfinite(reference).all()):
        raise ValueError('Pole comparison requires aligned finite arrays with two or three roots per point.')
    candidates = tuple(permutations(range(observed.shape[1])))
    matched = []
    for values, roots in zip(observed, reference):
        order = min(candidates, key=lambda permutation: np.max(np.abs(values - roots[list(permutation)])))
        matched.append(roots[list(order)])
    return np.asarray(matched)


def _fields(obj, names, context):
    expected = set(names.split())
    if not isinstance(obj, dict) or set(obj) != expected:
        raise ValueError(f'{context} requires exactly {", ".join(sorted(expected))}.')


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty string.')


def _number(value, label):
    if type(value) not in (int, float) or not np.isfinite(float(value)) or value < 0:
        raise ValueError(f'{label} must be a finite nonnegative number.')
    return float(value)


def _array(values, shape, label):
    # Check before float conversion so mixed booleans/strings cannot become numbers.
    raw = np.asarray(values, dtype=object)
    if raw.shape != shape or any(type(v) not in (float, int) for v in raw.flat):
        raise ValueError(f'{label} requires a numeric array of shape {shape}.')
    result = raw.astype(float)
    if not np.isfinite(result).all():
        raise ValueError(f'{label} must be finite.')
    return result


def _policy(path, reference_sha256, profile_sha256):
    raw = Path(path).read_bytes()
    plan = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object,
                      parse_constant=_reject_constant)
    _fields(plan, 'schema_version id revision profile_sha256 reference_sha256 alignment atol rtol',
            'Benchmark')
    if type(plan['schema_version']) is not int or plan['schema_version'] != 1:
        raise ValueError('Unsupported benchmark schema_version.')
    for field in ('id', 'revision'):
        _text(plan[field], field)
    if plan['profile_sha256'] != profile_sha256:
        raise ValueError('Benchmark profile SHA-256 mismatch.')
    if plan['reference_sha256'] != reference_sha256:
        raise ValueError('Benchmark reference SHA-256 mismatch.')
    for field in ('atol', 'rtol'):
        _number(plan[field], field)
    alignment = plan['alignment']
    if alignment != {'method': 'exact'}:
        _fields(alignment, 'method max_gap', 'Linear alignment')
        if alignment['method'] != 'linear' or _number(alignment['max_gap'], 'max_gap') == 0:
            raise ValueError('Expected exact or linear alignment with positive max_gap.')
    return plan, hashlib.sha256(raw).hexdigest()


def _uncertainty(data, source_kind, grid, values, poles):
    if not isinstance(data, dict):
        raise ValueError('Missing uncertainty declaration.')
    _text(data.get('basis'), 'uncertainty basis')
    if data.get('kind') == 'none':
        _fields(data, 'kind basis', 'No uncertainty')
        if source_kind != 'theory':
            raise ValueError('Measured and digitized data require explicit uncertainty bounds.')
        return np.zeros_like(grid), np.zeros(values.shape)
    _fields(data, 'kind basis axis value', 'Uncertainty bounds')
    if data['kind'] != 'bounds' or poles:
        raise ValueError('Only absolute bounds are supported, and poles require none.')
    dx = _array(data['axis'], grid.shape, 'Axis uncertainty')
    dy = _array(data['value'], values.shape, 'Value uncertainty')
    if np.any(dx < 0) or np.any(dy < 0):
        raise ValueError('Uncertainty bounds must be nonnegative.')
    if np.iscomplexobj(values) and np.any(dx):
        raise ValueError('Complex observations do not support axis uncertainty.')
    return dx, dy


def _align(x, y, grid, dx, alignment):
    """Sample the saved curve and bound it over each horizontal reading interval."""
    if alignment['method'] == 'exact':
        if np.any(dx) or not np.array_equal(grid, x):
            raise ValueError('Exact alignment requires the full ordered grid and zero axis uncertainty.')
        return y, None
    if y.ndim != 1:
        raise ValueError('Unordered poles require exact alignment.')
    order = np.argsort(x)
    x, y = x[order], y[order]
    low, high = grid - dx, grid + dx
    if np.any(low < x[0]) or np.any(high > x[-1]):
        raise ValueError('Extrapolation of points or uncertainty intervals is forbidden.')
    # An interval touching a gap only at an endpoint does not use that gap.
    left = np.searchsorted(x, low, side='right') - 1
    right = np.searchsorted(x, high, side='left')
    large_gaps = np.r_[0, np.cumsum(np.diff(x) > alignment['max_gap'])]
    if np.any(large_gaps[right] != large_gaps[left]):
        raise ValueError('Reference interval crosses a gap larger than max_gap.')
    predicted = np.interp(grid, x, y)
    if not np.any(dx):
        return predicted, None
    minimum, maximum = np.interp(low, x, y), np.interp(high, x, y)
    for i, (start, stop) in enumerate(zip(left, right)):
        # Piecewise linear extrema occur at the endpoints or interior knots.
        knots = y[start + 1:stop]
        lo, hi = sorted((minimum[i], maximum[i]))
        minimum[i] = knots.min(initial=lo)
        maximum[i] = knots.max(initial=hi)
    return predicted, (minimum, maximum)


def _json_values(values):
    if np.iscomplexobj(values):
        return {'real': values.real.tolist(), 'imag': values.imag.tolist()}
    return values.tolist()


def _residuals(predicted, reference, envelope, dy, plan):
    residual = predicted - reference
    absolute = np.abs(residual)
    distance = absolute
    band = {}
    if envelope is not None:
        lower, upper = envelope
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError('Nonfinite interpolation envelope.')
        distance = np.maximum(0., np.maximum(lower - reference, reference - upper))
        band = {'predicted_min': lower.tolist(), 'predicted_max': upper.tolist()}
    tolerance = plan['atol'] + plan['rtol'] * np.abs(reference)
    allowed = tolerance + dy
    if not all(np.isfinite(a).all() for a in (absolute, distance, allowed)):
        raise ValueError('Nonfinite comparison residual or error budget.')
    accepted = distance <= allowed
    peak = float(absolute.max())
    rmse = peak * np.sqrt(np.mean((absolute / peak) ** 2)) if peak else 0.
    return {'passes': bool(accepted.all()), 'point_count': len(reference),
            'predicted': _json_values(predicted), 'reference': _json_values(reference),
            'residual': _json_values(residual), 'absolute_error': absolute.tolist(),
            'max_abs_error': peak, 'rmse': float(rmse), **band,
            'distance_to_band': distance.tolist(), 'comparison_tolerance': tolerance.tolist(),
            'allowed_value_error': allowed.tolist(), 'accepted': accepted.tolist()}


def _saved_curve(arrays, analysis, ref):
    """Bind the observable to the declared grid, normalization and array shape."""
    axis, name = ref['axis'], ref['observable']
    prefix = analysis['name'] + '__'
    normalization = {'kind': 'none'}
    graph = analysis['kind'] == 'angle_spectrum'
    index = None
    if graph and name in ANGLE_UNITS:
        units, complex_data = ANGLE_UNITS[name], False
        identity = {'name': 'crossing_angle', 'units': 'deg'}
        grid_key, grid = 'axis_deg', analysis['angles_deg']
        if name in ('relative_peak_height', 'spectral_merit_per_mhz'):
            normalization = {'kind': 'first_peak', 'angle_deg': grid[0]}
    elif graph and name in _GRAPH_SPECTRA:
        units, complex_data = _GRAPH_SPECTRA[name]
        angle = axis.get('angle_deg')
        if type(angle) not in (int, float) or angle not in analysis['angles_deg']:
            raise ValueError('Graph spectrum requires an exact declared angle_deg.')
        index = analysis['angles_deg'].index(angle)
        identity = {'name': 'field_detuning', 'units': 'rad/us',
                    'scan_field': analysis['scan_field'], 'angle_deg': angle}
        scan = analysis['scan_rad_per_us']
        grid_key = 'detuning_rad_per_us'
        grid = np.linspace(scan['start'], scan['stop'], scan['count'])
    elif not graph and name in LADDER_OBSERVABLES:
        kind, units, complex_data = LADDER_OBSERVABLES[name]
        if kind != analysis['kind']:
            raise ValueError('Reference observable and analysis kind disagree.')
        identity = {'name': analysis['axis'], 'units': 'rad/us'}
        if kind == 'poles':
            identity['pole_axis'] = analysis['pole_axis']
        grid_key, grid = 'axis_rad_per_us', analysis['values_rad_per_us']
    else:
        raise ValueError('Unsupported observable for this analysis.')
    if name in ('normalized_coherence_rho12', 'absorption_per_rabi',
                'normalized_coherence', 'background_normalized_coherence'):
        normalization = {'kind': 'probe_rabi'}
    if ref['value_units'] != units or {k: v for k, v in axis.items() if k != 'values'} != identity:
        raise ValueError('Observable units or axis identity disagree with the run.')
    if (ref['normalization'] != normalization or
            ('angle_deg' in normalization and type(ref['normalization']['angle_deg']) not in (int, float))):
        raise ValueError('Reference normalization does not match the run.')
    if index is not None and not np.array_equal(arrays[prefix + 'axis_deg'], analysis['angles_deg']):
        raise ValueError('Saved angle order differs from the profile.')
    x, y = arrays[prefix + grid_key], arrays[prefix + name]
    if x.dtype.kind not in 'iuf' or not np.array_equal(x, grid):
        raise ValueError('Saved grid differs from the profile.')
    if index is not None:
        if y.shape != (len(analysis['angles_deg']), len(grid)):
            raise ValueError('Invalid saved graph spectrum shape.')
        y = y[index]
    shape = x.shape
    if analysis['kind'] == 'poles':
        shape = (len(x), 2 if analysis['pole_axis'] == 'coupling_detuning' else 3)
    allowed_types = 'c' if complex_data else 'iuf'
    if y.shape != shape or y.dtype.kind not in allowed_types or not np.isfinite(y).all():
        raise ValueError('Invalid saved observable shape, type or values.')
    return x, y


def _numerical_evidence(row, analysis):
    """Surface evidence from the original run, without re-certifying densities."""
    evidence = dict(row)
    if analysis['kind'] == 'angle_spectrum':
        if row.get('normalization_angle_deg') != analysis['angles_deg'][0]:
            raise ValueError('Run normalization angle differs from the profile.')
        histories = evidence.pop('quadrature_history', None)
        if (not isinstance(histories, list) or len(histories) != row['point_count'] or
                not all(isinstance(h, list) and h and isinstance(h[-1], dict) for h in histories)):
            raise ValueError('Missing quadrature evidence.')
        evidence['quadrature'] = analysis['quadrature']
        evidence['final_refinements'] = [
            {'angle_deg': angle, **history[-1]}
            for angle, history in zip(analysis['angles_deg'], histories)]
    elif analysis['kind'] == 'poles':
        if row.get('pole_axis') != analysis['pole_axis']:
            raise ValueError('Run pole axis differs from the profile.')
    elif row.get('backend') != analysis['backend'] or row.get('stationary_states_certified') != row['point_count']:
        raise ValueError('Missing or inconsistent spectrum certification.')
    return evidence


def compare_benchmark(directory, ref, raw, benchmark_path, declaration, report, receipt):
    """Compare schema-3 data with a separately pinned benchmark and verified run."""
    if (report.get('input_schema_version') != declaration['schema_version'] or
            not isinstance(report.get('scope'), str)):
        raise ValueError('Run report lacks matching profile version or model scope.')
    sha = hashlib.sha256(raw).hexdigest()
    plan, plan_sha = _policy(benchmark_path, sha, receipt['files']['profile.json'])
    _fields(ref, 'schema_version source analysis observable value_units axis normalization values uncertainty',
            'Reference schema 3')
    source = ref['source']
    _fields(source, 'kind title location method limitations', 'Reference source')
    for key, value in source.items():
        _text(value, key)
    if source['kind'] not in ('theory', 'measured', 'digitized'):
        raise ValueError('Unsupported reference source kind.')
    _text(ref['observable'], 'observable')
    analysis = next((a for a in declaration['analyses'] if a['name'] == ref['analysis']), None)
    if analysis is None:
        raise ValueError('Unknown reference analysis.')
    row = next(a for a in report['analyses'] if a['name'] == analysis['name'])
    evidence = _numerical_evidence(row, analysis)
    axis = ref['axis']
    if not isinstance(axis, dict) or not isinstance(axis.get('values'), list) or not axis['values']:
        raise ValueError('A nonempty reference axis is required.')
    grid = _array(axis['values'], (len(axis['values']),), 'Reference grid')
    if np.unique(grid).size != len(grid):
        raise ValueError('Duplicate reference grid coordinates.')
    with np.load(Path(directory) / 'simulation_arrays.npz', allow_pickle=False) as arrays:
        try:
            x, y = _saved_curve(arrays, analysis, ref)
        except KeyError as exc:
            raise ValueError(f'Missing saved array {exc}') from exc
    shape = (len(grid), *y.shape[1:])
    values = ref['values']
    if np.iscomplexobj(y):
        _fields(values, 'real imag', 'Complex values')
        values = _array(values['real'], shape, 'real') + 1j * _array(values['imag'], shape, 'imag')
    else:
        values = _array(values, shape, 'Reference values')
    poles = analysis['kind'] == 'poles'
    dx, dy = _uncertainty(ref['uncertainty'], source['kind'], grid, values, poles)
    with np.errstate(over='raise', invalid='raise'):
        predicted, band = _align(x, y, grid, dx, plan['alignment'])
        if poles:
            # Keep the reference order, with no assumed branch identity between rows.
            predicted = match_unordered_roots(values, predicted)
        comparison = _residuals(predicted, values, band, dy, plan)
    kind = 'theoretical_reference' if source['kind'] == 'theory' else 'exploratory_experimental_comparison'
    return {
        'comparison_kind': kind,
        'benchmark': plan, 'benchmark_sha256': plan_sha, 'reference_sha256': sha,
        'reference_schema_version': 3, 'run_file_hashes': receipt['files'],
        'run_git_commit': receipt.get('git_commit'), 'source': source, 'axis': axis,
        'analysis': analysis['name'], 'observable': ref['observable'], 'value_units': ref['value_units'],
        'normalization': ref['normalization'], 'uncertainty': ref['uncertainty'],
        'numerical_evidence': evidence, 'model_scope': report['scope'],
        'model_assumptions': declaration['source']['assumptions'],
        'decision_scope': 'Pointwise agreement under the declared comparison budget only. '
                          'Run diagnostics are separate. No experimental validation or error attribution.',
        'comparison': comparison,
    }

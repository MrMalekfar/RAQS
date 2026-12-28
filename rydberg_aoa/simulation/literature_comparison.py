"""Receipt verification and aligned reference-data comparison for literature runs."""

from itertools import permutations
import json
from pathlib import Path

import numpy as np

from ..config.run_profile import load_run_profile, _reject_constant, _unique_object
from ..config.literature_profile import LiteratureProfile, literature_profile_document
from ..config.graph_literature import GraphLiteratureProfile
from .literature_execution import compare_aligned_values
from .run_receipt import digest


_OBSERVABLES = {
    'coherence_rho12': ('spectrum', 'dimensionless', True),
    'normalized_coherence_rho12': ('spectrum', 'us/rad', True),
    'absorption_per_rabi': ('spectrum', 'us/rad', False),
    'poles_rad_per_us': ('poles', 'rad/us', True),
}


def load_completed_literature_run(directory):
    """Verify every published file and the effective model against its snapshot."""
    directory = Path(directory)
    receipt = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if (directory / 'interrupted.json').exists() or type(receipt.get('schema_version')) is not int or receipt['schema_version'] != 1 or receipt.get('state') != 'completed':
        raise ValueError(f'Incomplete or unsupported literature run: {directory}')
    files = receipt.get('files')
    if not isinstance(files, dict) or not {'profile.json', 'run_report.json', 'simulation_arrays.npz'} <= files.keys():
        raise ValueError('Literature run has missing required artifacts.')
    for name, checksum in files.items():
        if (not isinstance(name, str) or Path(name).name != name or '/' in name or '\\' in name or name in ('.', '..')):
            raise ValueError(f'Invalid run artifact path: {name!r}')
        path = directory / name
        if path.is_symlink() or digest(path) != checksum:
            raise ValueError(f'Literature run file hash mismatch: {path}')
    profile = load_run_profile(directory / 'profile.json')
    if not isinstance(profile, (LiteratureProfile, GraphLiteratureProfile)):
        raise ValueError('Comparison requires a literature profile.')
    report = json.loads((directory / 'run_report.json').read_text(encoding='utf-8'))
    declaration = literature_profile_document(profile)
    if (report.get('mode') != 'literature' or report.get('diagnostics_only') is not False or
            report.get('source') != declaration['source'] or report.get('model') != declaration['model']):
        raise ValueError('Run report and source/model declaration differ.')
    if isinstance(profile, GraphLiteratureProfile):
        expected = [(a['name'], a['kind'], 'crossing_angle', len(a['angles_deg'])) for a in declaration['analyses']]
    else:
        expected = [(a.name, a.kind, a.axis, len(a.values_rad_per_us)) for a in profile.analyses]
    actual = [(a['name'], a['kind'], a['axis'], a['point_count']) for a in report.get('analyses', [])]
    if actual != expected:
        raise ValueError('Run report analyses differ from the profile declaration.')
    return profile, report, receipt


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


def _read_numeric_array(values):
    array = np.asarray(values)
    if array.dtype.kind not in ('i', 'u', 'f') or not array.size or not np.isfinite(array).all():
        raise ValueError('Reference data must be finite real numeric arrays.')
    return array


def compare_reference_data(run_directory, reference_path):
    """Compare a declared reference JSON to an exactly aligned saved analysis.

    The reference file retains its own source, extraction information and units.
    Complex values use separate real and imaginary arrays. There is no implicit
    interpolation, peak normalization, sign change or conversion of observables.
    """
    reference_path = Path(reference_path)
    raw = reference_path.read_bytes()
    reference = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_unique_object,
                           parse_constant=_reject_constant)
    if isinstance(reference, dict) and type(reference.get('schema_version')) is int and reference['schema_version'] == 2:
        return compare_angle_reference(run_directory, reference, raw)
    keys = {'schema_version', 'source', 'analysis', 'observable', 'axis_rad_per_us',
            'value_units', 'values', 'atol', 'rtol'}
    if not isinstance(reference, dict) or set(reference) != keys or type(reference['schema_version']) is not int or reference['schema_version'] != 1:
        raise ValueError('Reference JSON requires the complete version-1 comparison declaration.')
    source = reference['source']
    if not isinstance(source, dict) or set(source) != {'title', 'location', 'method'} or any(
            not isinstance(value, str) or not value.strip() for value in source.values()):
        raise ValueError('Reference requires source title, location and extraction method.')
    profile, _, receipt = load_completed_literature_run(run_directory)
    if not isinstance(profile, LiteratureProfile):
        raise ValueError('Schema 1 reference requires schema 2 literature model.')
    analysis = next((row for row in profile.analyses if row.name == reference['analysis']), None)
    if analysis is None:
        raise ValueError(f'No saved analysis {reference["analysis"]!r}.')
    observable = reference['observable']
    if not isinstance(observable, str) or observable not in _OBSERVABLES:
        raise ValueError('Unsupported reference observable.')
    kind, units, is_complex = _OBSERVABLES[observable]
    if analysis.kind != kind or reference['value_units'] != units:
        raise ValueError('Reference observable, analysis kind and units must agree.')
    grid = _read_numeric_array(reference['axis_rad_per_us'])
    declared = np.asarray(analysis.values_rad_per_us)
    if not np.array_equal(grid, declared):
        raise ValueError('Reference grid must match the declared analysis exactly.')
    values = reference['values']
    if is_complex:
        if not isinstance(values, dict) or set(values) != {'real', 'imag'}:
            raise ValueError('Complex references require real and imag arrays.')
        real, imag = _read_numeric_array(values['real']), _read_numeric_array(values['imag'])
        if real.shape != imag.shape:
            raise ValueError('Reference real and imaginary arrays must have the same shape.')
        values = real + 1j * imag
    else:
        values = _read_numeric_array(values)
    path = Path(run_directory) / 'simulation_arrays.npz'
    prefix = f'{analysis.name}__'
    with np.load(path, allow_pickle=False) as arrays:
        if not np.array_equal(arrays[prefix + 'axis_rad_per_us'], grid):
            raise ValueError('Saved spectrum grid differs from the declared grid.')
        observed = arrays[prefix + observable]
    if kind == 'poles':
        values = match_unordered_roots(observed, values)
    comparison = compare_aligned_values(observed, values, atol=reference['atol'], rtol=reference['rtol'])
    import hashlib
    return {'comparison_kind': 'aligned_reference_data', 'source': source,
            'reference_sha256': hashlib.sha256(raw).hexdigest(),
            'run_file_hashes': receipt['files'], 'analysis': analysis.name,
            'axis': analysis.axis, 'observable': observable, 'value_units': units,
            'comparison': comparison}


def compare_angle_reference(run_directory, reference, raw):
    """Interpolate within the simulated angle domain; use declared uncertainty bands."""
    import hashlib
    keys = {'schema_version', 'source', 'analysis', 'observable', 'axis_deg', 'value_units',
            'values', 'value_uncertainty', 'angle_uncertainty_deg', 'normalization_angle_deg', 'max_interpolation_gap_deg', 'uncertainty_multiplier', 'atol', 'rtol'}
    if set(reference) != keys:
        raise ValueError('Angle reference requires complete version-2 declaration.')
    source = reference['source']
    if not isinstance(source, dict) or set(source) != {'title', 'location', 'method'} or any(
            not isinstance(value, str) or not value.strip() for value in source.values()):
        raise ValueError('Reference requires source title, location and extraction method.')
    profile, report, receipt = load_completed_literature_run(run_directory)
    if not isinstance(profile, GraphLiteratureProfile):
        raise ValueError('Angle reference requires schema 3 literature model.')
    analysis = next((a for a in profile.document()['analyses'] if a['name'] == reference['analysis']), None)
    if analysis is None:
        raise ValueError('Unknown angle analysis.')
    units = {'peak_height': 'dimensionless', 'relative_peak_height': 'dimensionless', 'fwhm_mhz': 'MHz',
             'peak_center_mhz': 'MHz', 'overlap_fraction': 'dimensionless', 'spectral_merit_per_mhz': '1/MHz'}
    observable = reference['observable']
    if not isinstance(observable, str) or observable not in units or units[observable] != reference['value_units']:
        raise ValueError('Unsupported observable or units.')
    grid, values, dy, dx = (_read_numeric_array(reference[k]) for k in ('axis_deg','values','value_uncertainty','angle_uncertainty_deg'))
    if not (grid.ndim == 1 and grid.shape == values.shape == dy.shape == dx.shape and
            len(set(grid)) == len(grid) and np.all(dy >= 0) and np.all(dx >= 0)):
        raise ValueError('Reference requires aligned one-dimensional arrays and nonnegative uncertainties.')
    for key in ('atol', 'rtol', 'uncertainty_multiplier'):
        if type(reference[key]) not in (int,float) or not np.isfinite(reference[key]) or reference[key] < 0:
            raise ValueError('Reference tolerances must be finite nonnegative numbers.')
    normalization = next(a['normalization_angle_deg'] for a in report['analyses'] if a['name'] == analysis['name'])
    if reference['normalization_angle_deg'] != normalization or type(reference['normalization_angle_deg']) not in (int,float):
        raise ValueError('Reference normalization angle must match the run.')
    prefix = analysis['name']+'__'
    with np.load(Path(run_directory)/'simulation_arrays.npz', allow_pickle=False) as arrays:
        x = arrays[prefix+'axis_deg']
        y = arrays[prefix+observable]
    if (not np.array_equal(x, analysis['angles_deg']) or y.shape != x.shape or not np.isfinite(y).all()):
        raise ValueError('Stored angles differ from declaration.')
    order = np.argsort(x)
    x, y = x[order], y[order]
    m = reference['uncertainty_multiplier']
    low, high = grid-m*dx, grid+m*dx
    if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low < x[0]) or np.any(high > x[-1]):
        raise ValueError('Reference uncertainty interval exceeds simulated angle domain; extrapolation forbidden.')
    max_gap = reference['max_interpolation_gap_deg']
    if type(max_gap) not in (int, float) or not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError('Reference requires a positive finite maximum interpolation gap.')
    for a, b in zip(low, high):
        if np.any((np.diff(x) > max_gap) & (x[:-1] < b) & (x[1:] > a)):
            raise ValueError('Reference interval crosses an unsampled angular gap beyond the declared interpolation limit.')
    predicted = np.interp(grid, x, y)
    distance = []
    for a,b,v in zip(low,high,values):
        candidates = np.r_[np.interp([a,b],x,y), y[(x>a)&(x<b)]]
        distance.append(max(0., float(candidates.min()-v), float(v-candidates.max())))
    distance = np.asarray(distance)
    bound = reference['atol'] + reference['rtol']*abs(values) + m*dy
    if not np.isfinite(bound).all() or not np.isfinite(distance).all():
        raise ValueError('Reference comparison error budget is nonfinite.')
    return {'comparison_kind': 'angle_reference_with_uncertainty', 'source': source,
            'analysis': analysis['name'], 'observable': observable, 'value_units': units[observable],
            'normalization_angle_deg': normalization, 'max_interpolation_gap_deg': max_gap,
            'reference_sha256': hashlib.sha256(raw).hexdigest(), 'run_file_hashes': receipt['files'],
            'comparison': {'passes': bool(np.all(distance <= bound)), 'point_count': len(grid),
                           'predicted': predicted.tolist(), 'reference': values.tolist(), 'distance_to_angle_band': distance.tolist(),
                           'allowed_value_error': bound.tolist(), 'max_abs_error_at_nominal_angles': float(np.max(abs(predicted-values))),
                           'rmse_at_nominal_angles': float(np.sqrt(np.mean((predicted-values)**2)))}}

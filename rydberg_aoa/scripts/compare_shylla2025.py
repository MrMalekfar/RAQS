"""Offline descriptive comparison of the Shylla (2025) Cs EIT linewidths."""

import argparse
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

from ..config.run_profile import parse_run_profile
from ..exceptions import PhysicsError
from ..simulation.profile_execution import execute_profile


BENCHMARK_ID = 'shylla2025'
BUNDLE = Path('examples/literature005')
PROFILE = 'shylla2025_cs_eit.json'
REFERENCE = 'reference.csv'
COLUMNS = ('coupling_rabi_mhz', 'eit_fwhm_mhz', 'fit_sd_mhz')
FIT_WINDOW_MHZ = 10.
FIT_BOUNDARY_MHZ = FIT_WINDOW_MHZ*(1+8*np.finfo(float).eps)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _checked_bytes(directory, name, expected):
    path = directory / name
    if path.resolve() != path.absolute():
        raise ValueError(f'Unexpected linked benchmark path: {name}')
    raw = path.read_bytes()
    if _digest(raw) != expected:
        raise ValueError(f'Benchmark checksum mismatch: {name}')
    return raw


def _validate_document(document):
    parse_run_profile(document)
    if document['schema_version'] != 3 or document['mode'] != 'literature':
        raise ValueError('Shylla comparison requires a schema-3 Literature profile.')
    analyses = document['analyses']
    if len(analyses) != 1:
        raise ValueError('Expected exactly one main_peak analysis.')
    analysis = analyses[0]
    if (analysis['name'] != 'main_peak' or analysis['angles_deg'] != [0]
            or analysis['scan_field'] != 'coupling'
            or analysis['reference_drives_off'] != ['coupling_main']):
        raise ValueError('Unexpected Shylla analysis or reference declaration.')
    edges = [row for row in document['model']['drives'] if row['name'] == 'coupling_main']
    if len(edges) != 1 or edges[0]['field'] != 'coupling':
        raise ValueError('Expected exactly one coupling_main drive on the coupling field.')


def load_benchmark(root=None):
    """Load only the bundled fixed filenames, validating exact bytes first."""
    root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
    directory = root / BUNDLE
    manifest_path = directory / 'manifest.json'
    if manifest_path.resolve() != manifest_path.absolute():
        raise ValueError('Unexpected linked benchmark manifest path.')
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    if (type(manifest['schema_version']) is not int or manifest['schema_version'] != 1
            or manifest['profile'] != PROFILE or manifest['reference_data'] != REFERENCE):
        raise ValueError('Unexpected Shylla manifest schema or filenames.')
    profile_raw = _checked_bytes(directory, PROFILE, manifest['profile_sha256'])
    reference_raw = _checked_bytes(directory, REFERENCE, manifest['reference_sha256'])
    manifest_sha = _digest(manifest_raw)
    registry_path = root / 'docs/benchmark-registry.json'
    registry_checked = False
    if registry_path.exists():
        registry = json.loads(registry_path.read_bytes())
        entries = [row for row in registry['benchmarks'] if row['id'] == BENCHMARK_ID]
        if len(entries) != 1:
            raise ValueError('Expected exactly one Shylla benchmark registry entry.')
        entry = entries[0]
        if (entry['source_manifest'] != (BUNDLE / 'manifest.json').as_posix()
                or entry['source_manifest_sha256'] != manifest_sha
                or entry['profiles'] != [{'path': (BUNDLE / PROFILE).as_posix(),
                                          'sha256': _digest(profile_raw)}]
                or entry['reference_data'] != {'path': (BUNDLE / REFERENCE).as_posix(),
                                              'sha256': _digest(reference_raw)}):
            raise ValueError('Shylla manifest and benchmark registry disagree.')
        registry_checked = True

    document = json.loads(profile_raw)
    _validate_document(document)
    reader = csv.reader(io.StringIO(reference_raw.decode('utf-8'), newline=''))
    if next(reader, None) != list(COLUMNS):
        raise ValueError('Unexpected Shylla reference CSV header.')
    rows = []
    for cells in reader:
        if len(cells) != len(COLUMNS):
            raise ValueError('Invalid Shylla reference CSV row.')
        values = [float(cell) for cell in cells]
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError('Reference coupling, linewidth and fit SD must be finite and positive.')
        row = dict(zip(COLUMNS, values))
        if rows and row['coupling_rabi_mhz'] <= rows[-1]['coupling_rabi_mhz']:
            raise ValueError('Reference coupling Rabi frequencies must strictly increase.')
        rows.append(row)
    if len(rows) != 6:
        raise ValueError('Expected exactly six measured reference points.')
    provenance = dict(manifest_sha256=manifest_sha, profile_sha256=_digest(profile_raw),
                      reference_sha256=_digest(reference_raw), registry_checked=registry_checked,
                      manifest=manifest, source=document['source'])
    return document, rows, provenance


def fit_lorentzian(detuning_mhz, contrast):
    """Unweighted centered Lorentzian + free constant on inclusive ±10 MHz."""
    x, y = np.asarray(detuning_mhz, dtype=float), np.asarray(contrast, dtype=float)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 5 or not np.isfinite(x).all()
            or not np.isfinite(y).all() or not np.all(np.diff(x) > 0)):
        raise ValueError('Expected finite ordered linewidth samples.')
    selected = abs(x) <= FIT_BOUNDARY_MHZ
    x, y = x[selected], y[selected]
    if len(x) < 5 or not x[0] < 0 < x[-1] or not np.any(x == 0):
        raise ValueError('The centered fit needs a resolved window on both sides of zero.')
    scale = float(np.max(abs(y)))
    if scale <= 0 or np.ptp(y) <= 0:
        raise ValueError('Degenerate linewidth contrast.')
    normalized = y/scale

    def residual(parameters):
        background, amplitude, width = parameters
        return background + amplitude/(1+(2*x/width)**2) - normalized

    result = least_squares(residual, [float(normalized.min()), float(np.ptp(normalized)), 4.],
                           bounds=([-np.inf, 0., np.finfo(float).tiny], [np.inf, np.inf, np.inf]),
                           ftol=1e-12, xtol=1e-12, gtol=1e-12)
    background, amplitude, width = result.x
    if (not result.success or not np.isfinite(result.x).all()
            or amplitude <= 0 or width <= 0 or not np.isfinite(result.fun).all()
            or np.linalg.matrix_rank(result.jac) != 3):
        raise ValueError('Unresolved positive centered Lorentzian fit.')
    metrics = dict(fwhm_mhz=float(width), amplitude=float(amplitude*scale),
                   background=float(background*scale),
                   rms_residual=float(np.sqrt(np.mean(result.fun**2))*scale),
                   sample_count=int(len(x)))
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError('Nonfinite Lorentzian fit diagnostics.')
    return metrics


def case_document(document, coupling_rabi_mhz):
    """Copy the profile and change only the intended coupling drive."""
    _validate_document(document)
    if (isinstance(coupling_rabi_mhz, bool) or not math.isfinite(coupling_rabi_mhz)
            or coupling_rabi_mhz <= 0):
        raise ValueError('Coupling Rabi frequency must be finite and positive.')
    result = copy.deepcopy(document)
    drive = next(row for row in result['model']['drives'] if row['name'] == 'coupling_main')
    drive['rabi_rad_per_us'] = 2*math.pi*coupling_rabi_mhz
    return result


def refined_case_document(nominal_document, nominal_result):
    """Start independent refinement from the actual certified nominal grids."""
    modified = copy.deepcopy(nominal_document)
    terminal = nominal_result['numerical']['quadrature_history'][0][-1]
    analysis = modified['analyses'][0]
    q, scan = analysis['quadrature'], analysis['scan_rad_per_us']
    q['initial_nodes'] = terminal['nodes']
    scan['count'] = max(terminal['spectral_points'], 4*(scan['count']-1)+1)
    return modified


def _run_case(modified, row):
    report, result = execute_profile(parse_run_profile(modified))
    analysis = report['analyses'][0]
    arrays = result['analyses']['main_peak']
    fit = fit_lorentzian(arrays['angle_0_refined_detuning_rad_per_us']/(2*math.pi),
                         arrays['angle_0_refined_contrast'])
    crossing = float(arrays['fwhm_mhz'][0])
    if not math.isfinite(crossing) or crossing <= 0:
        raise ValueError('Invalid direct half-height crossing width.')
    residual = fit['fwhm_mhz']-row['eit_fwhm_mhz']
    return dict(crossing_fwhm_mhz=crossing, fit=fit, fit_residual_mhz=residual,
                residual_over_fit_sd=residual/row['fit_sd_mhz'],
                initial_nodes=modified['analyses'][0]['quadrature']['initial_nodes'],
                initial_spectral_points=modified['analyses'][0]['scan_rad_per_us']['count'],
                numerical=analysis)


def compare_case(document, row, *, refine=False):
    """Solve one nominal reference point; optional second independent full run."""
    nominal_document = case_document(document, row['coupling_rabi_mhz'])
    base = _run_case(nominal_document, row)
    case = dict(row, **base)
    if refine:
        refined = _run_case(refined_case_document(nominal_document, base), row)
        case['refinement'] = dict(refined,
            crossing_fwhm_shift_mhz=refined['crossing_fwhm_mhz']-base['crossing_fwhm_mhz'],
            fit_fwhm_shift_mhz=refined['fit']['fwhm_mhz']-base['fit']['fwhm_mhz'])
    return case


def compare(root=None, *, refine=False):
    document, rows, provenance = load_benchmark(root)
    cases = []
    for row in rows:
        print(f"Coupling Rabi {row['coupling_rabi_mhz']} MHz", file=sys.stderr, flush=True)
        cases.append(compare_case(document, row, refine=refine))
    return dict(schema_version=1, benchmark_id=BENCHMARK_ID, provenance=provenance,
                refined=refine, fit_method='Unweighted centered Lorentzian plus free constant',
                fit_window_mhz=[-FIT_WINDOW_MHZ, FIT_WINDOW_MHZ],
                fit_boundary_relative_roundoff=8*np.finfo(float).eps,
                uncertainty='Reported fit SD is used descriptively; it is not an experimental acceptance threshold.',
                cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refine', action='store_true',
                        help='Repeat each complete calculation from its certified grids, with a finer spectral starting floor.')
    args = parser.parse_args(argv)
    try:
        report = compare(refine=args.refine)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, PhysicsError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

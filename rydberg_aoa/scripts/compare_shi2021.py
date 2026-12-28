"""Compare a completed Shi (2021) literature run with the paper's equations.

Run with ``python -m rydberg_aoa.scripts.compare_shi2021 RUN_DIRECTORY``.
This program reads the receipt and saved raw arrays. It neither re-solves the
Lindblad model nor digitizes the published figures.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..analytical.shi2021 import (
    raqs_normalized_coherence, raqs_poles, resonant_coupling_coalescence_rabi,
)
from ..simulation.literature_execution import compare_aligned_values
from ..simulation.literature_comparison import load_completed_literature_run, match_unordered_roots
from ..config.literature_profile import literature_profile_document
from ..simulation.run_receipt import digest, write_json
from ..utils.validation import (
    STEADY_STATE_HERMITICITY_TOLERANCE, STEADY_STATE_POSITIVITY_TOLERANCE,
    STEADY_STATE_STATIONARITY_ABS_TOLERANCE, STEADY_STATE_STATIONARITY_REL_TOLERANCE,
    STEADY_STATE_TRACE_TOLERANCE,
)


BASE_PROBE_RAD_PER_US = 2 * np.pi * 0.0001
BASE_COHERENCE_ATOL = 5e-9  # µs/rad, finite-probe comparison to Eq. (4)
POLE_ATOL_RAD_PER_US = 2e-6  # root conditioning includes a double pole
SOURCE_DOI = '10.1364/OE.440103'


def load_completed_run(directory):
    profile, _, receipt = load_completed_literature_run(directory)
    if profile.source.doi != SOURCE_DOI:
        raise ValueError('This reference requires a Shi (2021) literature profile.')
    return literature_profile_document(profile), receipt


def _validate_model(model):
    if model['rf_detuning_sign'] != 1 or model['transit_rate_per_us'] != 0:
        raise ValueError('Shi Eq. (4) requires the paper RF convention and no transit.')
    if any(model['dephasing_rates_per_us']):
        raise ValueError('Shi Eq. (4) has no additional pure dephasing.')
    jumps = {(jump['source'], jump['target']): jump['rate_per_us']
             for jump in model['population_jumps']}
    if set(jumps) != {(2, 1), (3, 2), (4, 3)} or len(jumps) != len(model['population_jumps']):
        raise ValueError('Shi Eq. (3) requires the three ladder-index effective jumps.')
    rates = np.array([jumps[(2, 1)], jumps[(3, 2)], jumps[(4, 3)]])
    np.testing.assert_allclose(rates, 2 * np.pi * np.array([6., 0.003, 0.002]), rtol=1e-14, atol=1e-14)
    return rates


def _expected_inputs(model, analysis):
    if 'values_rad_per_us' in analysis:
        axis = np.asarray(analysis['values_rad_per_us'])
    else:
        scan = analysis['scan_rad_per_us']
        axis = np.linspace(scan['start'], scan['stop'], scan['count'])
    base = {f'{name}_rabi': model['rabi_rad_per_us'][name]
            for name in ('probe', 'coupling', 'rf')}
    base.update({f'{name}_detuning': model['detunings_rad_per_us'][name]
                 for name in ('probe', 'coupling', 'rf')})
    base.update(analysis['overrides_rad_per_us'])
    if analysis['kind'] == 'poles':
        # Eq. (5) poles are those of the exact linear-response limit.
        base['probe_rabi'] = 0.
        base[analysis['pole_axis']] = 0.
    inputs = {name: np.full_like(axis, base[name], dtype=float) for name in base}
    inputs[analysis['axis']] = axis
    rabi = np.column_stack([inputs[f'{name}_rabi'] for name in ('probe', 'coupling', 'rf')])
    detuning = np.column_stack([inputs[f'{name}_detuning'] for name in ('probe', 'coupling', 'rf')])
    return axis, rabi, detuning


def _check_density_matrices(rho, rabi, detunings, rates):
    """Independently apply the declared Eq.(3) master equation in matrix form."""
    adjoint = rho.conj().transpose(0, 2, 1)
    trace = float(np.max(np.abs(np.trace(rho, axis1=1, axis2=2) - 1.)))
    hermiticity = float(np.max(np.abs(rho - adjoint)))
    minimum = float(np.min(np.linalg.eigvalsh((rho + adjoint) / 2.)))
    residuals, relative = [], []
    identity = np.eye(4)
    for state, drive, delta in zip(rho, rabi, detunings):
        hamiltonian = np.diag(np.r_[0., np.cumsum(delta)])
        hamiltonian += np.diag(-drive / 2., k=1) + np.diag(-drive / 2., k=-1)
        derivative = -1j * (hamiltonian @ state - state @ hamiltonian)
        generator = -1j * (np.kron(identity, hamiltonian) - np.kron(hamiltonian.T, identity))
        for index, rate in enumerate(rates):
            jump = np.zeros((4, 4))
            jump[index, index + 1] = np.sqrt(rate)
            loss = jump.T @ jump
            derivative += jump @ state @ jump.T - 0.5 * (loss @ state + state @ loss)
            generator += np.kron(jump, jump) - 0.5 * (np.kron(identity, loss) + np.kron(loss.T, identity))
        residual = float(np.linalg.norm(derivative))
        residuals.append(residual)
        relative.append(residual / np.linalg.norm(generator))
    metrics = {'max_trace_error': trace, 'max_hermiticity_error': hermiticity,
               'min_density_eigenvalue': minimum, 'max_stationarity_residual': max(residuals),
               'max_stationarity_residual_rel': max(relative)}
    metrics['passes'] = bool(trace <= STEADY_STATE_TRACE_TOLERANCE and
                             hermiticity <= STEADY_STATE_HERMITICITY_TOLERANCE and
                             minimum >= -STEADY_STATE_POSITIVITY_TOLERANCE and
                             max(residuals) <= STEADY_STATE_STATIONARITY_ABS_TOLERANCE and
                             max(relative) <= STEADY_STATE_STATIONARITY_REL_TOLERANCE)
    return metrics


def compare_run(directory):
    directory = Path(directory)
    profile, receipt = load_completed_run(directory)
    rates = _validate_model(profile['model'])
    metrics = {}
    with np.load(directory / 'simulation_arrays.npz', allow_pickle=False) as arrays:
        for analysis in profile['analyses']:
            name, kind = analysis['name'], analysis['kind']

            def saved(key):
                values = arrays[f'{name}__{key}']
                if not np.isfinite(values).all():
                    raise ValueError(f'Nonfinite saved array: {name}__{key}')
                return values

            axis, rabi, detuning = _expected_inputs(profile['model'], analysis)
            for actual, expected in ((saved('axis_rad_per_us'), axis),
                                     (saved('rabi_rad_per_us'), rabi),
                                     (saved('detunings_rad_per_us'), detuning)):
                np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
            wp, wc, wrf = rabi.T
            dp, dc, drf = detuning.T
            if kind == 'spectrum':
                observed = saved('normalized_coherence_rho12')
                rho = saved('density_matrices')
                if rho.shape != (len(axis), 4, 4) or np.any(wp <= 0):
                    raise ValueError(f'Unexpected density matrix or probe amplitude: {name}')
                np.testing.assert_allclose(saved('coherence_rho12'), rho[:, 0, 1], atol=1e-13, rtol=0.)
                np.testing.assert_allclose(observed, rho[:, 0, 1] / wp, atol=1e-13, rtol=0.)
                np.testing.assert_allclose(saved('absorption_per_rabi'), -observed.imag, atol=1e-13, rtol=0.)
                reference = raqs_normalized_coherence(wc, wrf, dp, dc, drf, rates)
                # The leading finite-probe correction is quadratic in the
                # probe amplitude after normalization. The explicit controls
                # below measure that scaling as well as a pointwise error.
                scale = float(np.max(wp) / BASE_PROBE_RAD_PER_US)
                atol = BASE_COHERENCE_ATOL * max(1., scale**2)
                metrics[name] = {
                    'kind': kind,
                    'max_probe_rabi_rad_per_us': float(np.max(wp)),
                    'comparison': compare_aligned_values(observed, reference, atol=atol, rtol=0.),
                    'independent_density_checks': _check_density_matrices(rho, rabi, detuning, rates),
                }
            elif kind == 'poles':
                observed = saved('poles_rad_per_us')
                reference = np.array([
                    raqs_poles(analysis['pole_axis'], c, rf, p_det, c_det, rf_det, rates)
                    for c, rf, p_det, c_det, rf_det in zip(wc, wrf, dp, dc, drf)
                ])
                matched = match_unordered_roots(observed, reference)
                metrics[name] = {
                    'kind': kind,
                    'comparison': compare_aligned_values(observed, matched,
                                                          atol=POLE_ATOL_RAD_PER_US, rtol=0.),
                }
            else:
                raise ValueError(f'Unsupported comparison: {kind!r}')

    control_names = ('fig2_probe', 'fig2_probe_control_001_mhz', 'fig2_probe_control_01_mhz')
    convergence = None
    if all(name in metrics for name in control_names):
        errors = [metrics[name]['comparison']['max_abs_error'] for name in control_names]
        if any(error <= 0. for error in errors):
            raise ValueError('Weak-probe control error is unresolved at the stored precision.')
        ratios = [errors[i + 1] / errors[i] for i in range(2)]
        # A tenfold probe reduction should reduce its leading squared error
        # about a hundredfold. The interval accommodates higher-order terms.
        convergence = {'cases': list(control_names), 'max_abs_errors': errors,
                       'error_factors_per_decade': ratios,
                       'passes': bool(all(50. <= factor <= 150. for factor in ratios))}
    equation_threshold = resonant_coupling_coalescence_rabi(2 * np.pi * 6., rates) / (2 * np.pi)
    return {
        'comparison_kind': 'weak_probe_equation_verification',
        'source_doi': SOURCE_DOI,
        'reference_implementation_sha256': digest(Path(__file__).resolve().parents[1] / 'analytical' / 'shi2021.py'),
        'run_file_hashes': receipt['files'],
        'units': {'coherence_per_rabi': 'us/rad', 'poles': 'rad/us', 'threshold': 'cyclic MHz'},
        'analyses': metrics,
        'weak_probe_convergence': convergence,
        'source_discrepancies': {
            'coupling_coalescence_reported_mhz': 0.86,
            'coupling_coalescence_eq10_mhz': float(equation_threshold),
            'probe_coalescence_reported_mhz': 0.88,
            'probe_coalescence_eq5': 'No purely imaginary pole pair coalescence at stated parameters.',
        },
        'passes_equation_comparison': bool(all(item['comparison']['passes'] and item.get('independent_density_checks', {}).get('passes', True) for item in metrics.values())
                                           and (convergence is None or convergence['passes'])),
    }


def plot_comparison(run_directory, figure_directory):
    """Overlay the saved EIT/AT scans and independent Eq. (4) reference."""
    import matplotlib.pyplot as plt

    profile, _ = load_completed_run(run_directory)
    rates = _validate_model(profile['model'])
    analyses = {row['name']: row for row in profile['analyses']}
    cases = (('rf_off_probe', 'fig2_probe', 'Probe detuning'),
             ('rf_off_coupling', 'fig2_coupling', 'Coupling detuning'))
    if not all(name in analyses for off, on, _ in cases for name in (off, on)):
        raise ValueError('Comparison figures require RF-off and Fig. 2 scans on both optical axes.')
    figure_directory = Path(figure_directory)
    figure_directory.mkdir(parents=True, exist_ok=False)
    figure, panels = plt.subplots(2, 2, figsize=(11, 6), sharex='col', constrained_layout=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    with np.load(Path(run_directory) / 'simulation_arrays.npz', allow_pickle=False) as arrays:
        for column, (off, on, xlabel) in enumerate(cases):
            for name, state, color in ((off, 'RF off', '#476c8e'), (on, 'ΩRF/2π = 1.6 MHz', '#b34c29')):
                axis, rabi, detuning = _expected_inputs(profile['model'], analyses[name])
                x = axis / (2 * np.pi)
                _, wc, wrf = rabi.T
                dp, dc, drf = detuning.T
                observed = arrays[f'{name}__normalized_coherence_rho12']
                reference = raqs_normalized_coherence(wc, wrf, dp, dc, drf, rates)
                panels[0, column].plot(x, -observed.imag, color=color, label=f'{state}: RAQS')
                panels[0, column].plot(x, -reference.imag, color=color, linestyle='--', linewidth=.9,
                                       label=f'{state}: Eq. (4)')
                panels[1, column].plot(x, np.abs(observed - reference), color=color)
            panels[0, column].set_title(xlabel)
            panels[1, column].set_xlabel('Detuning / 2π [MHz]')
            panels[1, column].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            for panel in panels[:, column]:
                panel.grid(alpha=.22)
        panels[0, 0].set_ylabel('Absorption per Rabi [µs/rad]')
        panels[1, 0].set_ylabel('|Complex error| [µs/rad]')
        panels[0, 0].legend(fontsize=8, loc='upper left')
    figure.suptitle('Shi et al. (2021) — effective four-state equation benchmark')
    for extension in ('png', 'pdf'):
        figure.savefig(figure_directory / f'shi2021_equation_comparison.{extension}', dpi=180)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--output', type=Path, help='Optional separate comparison JSON file.')
    parser.add_argument('--figure-dir', type=Path, help='New directory for reference comparison figures.')
    args = parser.parse_args(argv)
    for path in (args.output, args.figure_dir):
        if path is not None and path.resolve().is_relative_to(args.run_directory.resolve()):
            parser.error('Write comparisons outside the completed run directory.')
    result = compare_run(args.run_directory)
    if args.output is not None:
        write_json(args.output, result)
    if args.figure_dir is not None:
        plot_comparison(args.run_directory, args.figure_dir)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['passes_equation_comparison'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

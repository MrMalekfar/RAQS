"""Stationary spectra and linear-response poles of explicitly declared models.

This route does not initialize atomic physics, resolve an ARC channel, or
construct an optical receiver. Inputs and outputs are local to one execution.
The ordered four-state basis and the NUM-SS-001 gate are shared with the sensor.
"""

import numpy as np

from ..config.literature_profile import LiteratureProfile, literature_profile_document, parse_literature_profile
from ..exceptions import PhysicsCalculationError, PhysicsConfigurationError


_ROLES = ('probe', 'coupling', 'rf')
_AXES = {
    **{f'{role}_rabi': (0, index) for index, role in enumerate(_ROLES)},
    **{f'{role}_detuning': (1, index) for index, role in enumerate(_ROLES)},
}


def _point_parameters(model, analysis, value):
    parameters = [np.array([model.rabi_rad_per_us[role] for role in _ROLES]),
                  np.array([model.detunings_rad_per_us[role] for role in _ROLES])]
    for axis, fixed in analysis.overrides_rad_per_us.items():
        group, index = _AXES[axis]
        parameters[group][index] = fixed
    group, index = _AXES[analysis.axis]
    parameters[group][index] = value
    return tuple(parameters)


def _build_model(model, rabi, detunings):
    from ..physics.hamiltonian.create_sensor_model import create_sensor_model

    return create_sensor_model(
        *rabi, *detunings, None, model.dephasing_rates_per_us,
        transit_rate_per_us=model.transit_rate_per_us,
        population_jumps=tuple((edge.source, edge.target, edge.rate_per_us)
                               for edge in model.population_jumps),
        rf_detuning_sign=model.rf_detuning_sign,
    )


def _spectrum_point(model, rabi, detunings, backend, context):
    import qutip
    from ..physics.lindblad.solve_steady_state_direct import (
        solve_steady_state_direct, solve_steady_state_hermitian, steady_state_diagnostics,
    )
    from ..utils.validation import validate_steady_state

    H, collapse, observable = _build_model(model, rabi, detunings)
    if backend == 'hermitian':
        rho, diagnostics = solve_steady_state_hermitian(H, collapse, return_diagnostics=True)
    else:
        diagnostics = steady_state_diagnostics(H, collapse)
        if not diagnostics['numerically_unique']:
            raise PhysicsCalculationError(
                f'LITERATURE: {context}: stationary-state uniqueness unresolved; '
                f'constrained rank {diagnostics["rank"]}/{diagnostics["required_rank"]}.'
            )
        if backend == 'direct':
            rho = solve_steady_state_direct(H, collapse)
        else:
            rho = qutip.steadystate(H, collapse)

    metrics = validate_steady_state(rho, qutip.liouvillian(H, collapse),
                                    context=context, backend=backend)
    coherence = complex((observable * rho).tr())
    if not np.isfinite(coherence):
        raise PhysicsCalculationError(f'LITERATURE: {context}: nonfinite coherence.')
    return rho.full(), coherence, diagnostics, metrics


def weak_probe_poles(model, rabi, detunings, pole_axis):
    """Roots of the ground-to-excited coherence block in the linear response.

    The probe is set to zero with the atom prepared in |1><1|. For real drive
    amplitudes the upper-right row of rho evolves by a closed three-component
    equation. Its detuning dependence is affine. Generalized eigenvalues of
    that block give the denominator roots, including possible removable poles.
    The returned roots use RAQS's rho[0,j] convention (column vec indexing).
    """
    import qutip
    from scipy.linalg import eigvals

    if pole_axis not in ('probe_detuning', 'coupling_detuning'):
        raise PhysicsConfigurationError('LITERATURE: poles require a probe or coupling detuning axis.')
    rabi = np.array(rabi, dtype=float, copy=True)
    detunings = np.array(detunings, dtype=float, copy=True)
    rabi[0] = 0.0
    detunings[_AXES[pole_axis][1]] = 0.0
    H, collapse, _ = _build_model(model, rabi, detunings)
    generator = qutip.liouvillian(H, collapse).full()
    if np.any(generator[:, 0] != 0):
        raise PhysicsConfigurationError('LITERATURE: ground-prepared weak-probe poles require stationary ground population at zero probe.')
    indices = np.array([4, 8, 12])
    other = np.setdiff1d(np.arange(16), indices)
    if np.any(generator[np.ix_(indices, other)] != 0):
        raise PhysicsConfigurationError('LITERATURE: ground coherence block does not close at zero probe.')
    block = generator[np.ix_(indices, indices)]
    # H11 = 0; the cumulative detunings enter rho[0,j] via +i Hjj.
    slope = 1j * np.diag([1., 1., 1.] if pole_axis == 'probe_detuning' else [0., 1., 1.])
    roots = eigvals(-block, slope)
    count = 3 if pole_axis == 'probe_detuning' else 2
    if np.any(np.isnan(roots)) or np.count_nonzero(np.isfinite(roots)) != count:
        raise PhysicsCalculationError('LITERATURE: degenerate or nonfinite weak-probe pole polynomial.')
    roots = roots[np.isfinite(roots)]
    return roots[np.lexsort((roots.imag, roots.real))]


def _execute_analysis(model, analysis):
    values = np.asarray(analysis.values_rad_per_us)
    parameter_rows = [_point_parameters(model, analysis, value) for value in values]
    output = {
        'axis_rad_per_us': values,
        'rabi_rad_per_us': np.asarray([row[0] for row in parameter_rows]),
        'detunings_rad_per_us': np.asarray([row[1] for row in parameter_rows]),
    }
    receipt = {'name': analysis.name, 'kind': analysis.kind, 'axis': analysis.axis,
               'point_count': len(values), 'overrides_rad_per_us': dict(analysis.overrides_rad_per_us)}
    if analysis.kind == 'poles':
        output['rabi_rad_per_us'][:, 0] = 0.0
        output['detunings_rad_per_us'][:, _AXES[analysis.pole_axis][1]] = 0.0
        output['poles_rad_per_us'] = np.asarray([
            weak_probe_poles(model, rabi, detunings, analysis.pole_axis)
            for rabi, detunings in parameter_rows
        ])
        receipt.update(pole_axis=analysis.pole_axis, pole_count=output['poles_rad_per_us'].shape[1],
                       contract='Ground-prepared linear response at zero probe; denominator roots may cancel with numerator. Roots are unordered.')
        return receipt, output

    density, coherence, diagnostics, metrics = [], [], [], []
    for index, (rabi, detunings) in enumerate(parameter_rows):
        try:
            state, response, condition, validation = _spectrum_point(
                model, rabi, detunings, analysis.backend, f'{analysis.name}[{index}]')
        except Exception as exc:
            raise PhysicsCalculationError(
                f'LITERATURE: analysis {analysis.name!r}, point {index}, '
                f'{analysis.axis}={values[index]:.12g} rad/us: {exc}'
            ) from exc
        density.append(state)
        coherence.append(response)
        diagnostics.append(condition)
        metrics.append(validation)
    normalized = np.asarray(coherence) / output['rabi_rad_per_us'][:, 0]
    if not np.all(np.isfinite(normalized)):
        raise PhysicsCalculationError(f'LITERATURE: {analysis.name}: nonfinite normalized coherence.')
    output.update(density_matrices=np.asarray(density), coherence_rho12=np.asarray(coherence),
                  normalized_coherence_rho12=normalized, absorption_per_rabi=-normalized.imag)
    for name in ('rank', 'condition_number', 'smallest_singular_value', 'rank_threshold'):
        output[name] = np.asarray([row[name] for row in diagnostics])
    for name in ('trace_error', 'hermiticity_error', 'min_eigenvalue', 'stationarity_residual', 'stationarity_residual_rel'):
        output[name] = np.asarray([row[name] for row in metrics])
    receipt.update(backend=analysis.backend, stationary_states_certified=len(values),
                   min_numerical_rank=int(output['rank'].min()),
                   max_condition_number=float(output['condition_number'].max()),
                   max_trace_error=float(output['trace_error'].max()),
                   max_hermiticity_error=float(output['hermiticity_error'].max()),
                   min_density_eigenvalue=float(output['min_eigenvalue'].min()),
                   max_stationarity_residual=float(output['stationarity_residual'].max()),
                   max_stationarity_residual_rel=float(output['stationarity_residual_rel'].max()))
    return receipt, output


def execute_literature_profile(profile, *, diagnostics_only=False):
    """Execute a parsed literature profile without touching the sensor runtime."""
    if not isinstance(profile, LiteratureProfile) or type(diagnostics_only) is not bool:
        raise PhysicsConfigurationError('LITERATURE: a parsed profile and boolean diagnostics_only are required.')
    document = literature_profile_document(profile)
    # Validate direct programmatic declarations through the same public schema.
    profile = parse_literature_profile(document)
    from pathlib import Path
    from .run_receipt import digest
    root = Path(__file__).resolve().parents[1]
    implementation = ('config/literature_profile.py', 'simulation/literature_execution.py',
                      'physics/hamiltonian/create_sensor_model.py', 'physics/hamiltonian/resolved_operators.py',
                      'physics/lindblad/create_transit_reset_collapse_ops.py',
                      'physics/lindblad/solve_steady_state_direct.py', 'utils/validation.py')
    report = {
        'schema_version': 2, 'input_schema_version': profile.schema_version, 'mode': 'literature',
        'diagnostics_only': diagnostics_only, 'measurement': {'mode': 'literature'},
        'source': document['source'], 'model': document['model'],
        'implementation_sha256': {name: digest(root / name) for name in implementation},
        'scope': 'Declared effective four-state model; no ARC initialization or experimental validation inferred.',
        'array_conventions': {
            'rabi_rad_per_us': list(_ROLES), 'detunings_rad_per_us': list(_ROLES),
            'density_matrices': 'ordered basis, rho[row,column]',
            'coherence_rho12': 'rho[0,1] = Tr(|2><1| rho)',
            'normalized_coherence_rho12': 'rho[0,1] / omega_probe [us/rad]',
            'absorption_per_rabi': '-Im(rho[0,1] / omega_probe) [us/rad]',
            'poles_rad_per_us': 'complex detuning roots of RAQS upper-right coherence block',
        },
        'analyses': [],
    }
    if diagnostics_only:
        report['declared_analyses'] = document['analyses']
        return report, None
    result = {'measurement_mode': 'literature', 'analyses': {}}
    for analysis in profile.analyses:
        receipt, output = _execute_analysis(profile.model, analysis)
        report['analyses'].append(receipt)
        result['analyses'][analysis.name] = output
    return report, result


def save_literature_results(directory, result):
    """Store numerical inputs, certified density states and observables losslessly."""
    from pathlib import Path

    arrays = {f'{name}__{key}': values for name, output in result['analyses'].items()
              for key, values in output.items()}
    if not all(np.issubdtype(array.dtype, np.number) and np.all(np.isfinite(array))
               for array in arrays.values()):
        raise PhysicsCalculationError('LITERATURE: nonnumeric or nonfinite output array.')
    np.savez_compressed(Path(directory) / 'simulation_arrays.npz', **arrays)


def compare_aligned_values(observed, reference, *, atol, rtol):
    """Compare finite values on an already aligned grid, without rescaling/fit."""
    observed, reference = np.asarray(observed), np.asarray(reference)
    if (observed.shape != reference.shape or not observed.size or
            not np.all(np.isfinite(observed)) or not np.all(np.isfinite(reference))):
        raise ValueError('LITERATURE: comparison requires aligned, nonempty finite arrays.')
    for tolerance in (atol, rtol):
        if (isinstance(tolerance, (bool, np.bool_)) or
                not isinstance(tolerance, (int, float, np.integer, np.floating)) or
                not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError('LITERATURE: comparison tolerances must be finite and nonnegative.')
    errors = abs(observed - reference)
    peak = float(np.max(abs(reference)))
    maximum = float(errors.max())
    return {'passes': bool(np.all(errors <= atol + rtol * abs(reference))),
            'point_count': int(observed.size), 'max_abs_error': maximum,
            'rmse': float(np.sqrt(np.mean(errors**2))), 'reference_peak_abs': peak,
            'max_error_relative_to_reference_peak': maximum / peak if peak else None,
            'atol': float(atol), 'rtol': float(rtol)}

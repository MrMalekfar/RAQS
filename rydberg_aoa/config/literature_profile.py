"""Explicit four-level literature model inputs, independent of ARC initialization."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import re
from types import MappingProxyType

import numpy as np

from ..exceptions import PhysicsConfigurationError
from .laboratory import _integer, _real


_DRIVES = ('probe', 'coupling', 'rf')
_AXES = frozenset(f'{drive}_{quantity}' for drive in _DRIVES
                  for quantity in ('rabi', 'detuning'))
_POLE_AXES = ('probe_detuning', 'coupling_detuning')
_BACKENDS = ('direct', 'qutip', 'hermitian')
_RESERVED_NAMES = {'CON', 'PRN', 'AUX', 'NUL',
                   *(f'COM{i}' for i in range(1, 10)),
                   *(f'LPT{i}' for i in range(1, 10))}


@dataclass(frozen=True)
class LiteratureSource:
    title: str
    doi: str
    url: str
    locations: tuple[str, ...]
    assumptions: tuple[str, ...]


@dataclass(frozen=True)
class PopulationJump:
    """One directed population transition with one-based state indices."""

    source: int
    target: int
    rate_per_us: float


@dataclass(frozen=True)
class LiteratureModel:
    state_labels: tuple[str, ...]
    rabi_rad_per_us: Mapping[str, float]
    detunings_rad_per_us: Mapping[str, float]
    population_jumps: tuple[PopulationJump, ...]
    dephasing_rates_per_us: tuple[float, ...]
    transit_rate_per_us: float
    rf_detuning_sign: int


@dataclass(frozen=True)
class LiteratureAnalysis:
    name: str
    kind: str
    axis: str
    values_rad_per_us: tuple[float, ...]
    overrides_rad_per_us: Mapping[str, float]
    backend: str | None = None
    pole_axis: str | None = None


@dataclass(frozen=True)
class LiteratureProfile:
    source: LiteratureSource
    model: LiteratureModel
    analyses: tuple[LiteratureAnalysis, ...]
    schema_version: int = 2
    mode: str = 'literature'


def _object(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise PhysicsConfigurationError(f'LIT-001: {name} requires exactly {sorted(keys)}.')
    return value


def _array(value, name, *, minimum=0):
    if not isinstance(value, list) or len(value) < minimum:
        raise PhysicsConfigurationError(f'LIT-001: {name} requires an array with at least {minimum} entries.')
    return value


def _string(value, name):
    if not isinstance(value, str) or not value.strip():
        raise PhysicsConfigurationError(f'LIT-001: {name} requires a nonempty string.')
    return value


def _strings(value, name, *, minimum=0):
    return tuple(_string(item, name) for item in _array(value, name, minimum=minimum))


def _choice(value, choices, name):
    if not isinstance(value, str) or value not in choices:
        raise PhysicsConfigurationError(f'LIT-001: unsupported {name} {value!r}.')
    return value


def _parse_source(value):
    data = _object(value, ('title', 'doi', 'url', 'locations', 'assumptions'), 'source')
    return LiteratureSource(
        title=_string(data['title'], 'source.title'),
        doi=_string(data['doi'], 'source.doi'),
        url=_string(data['url'], 'source.url'),
        locations=_strings(data['locations'], 'source.locations', minimum=1),
        assumptions=_strings(data['assumptions'], 'source.assumptions'),
    )


def _parse_population_jump(value):
    data = _object(value, ('source', 'target', 'rate_per_us'), 'population jump')
    source = _integer(data['source'], 'LIT-001 population jump source', minimum=1)
    target = _integer(data['target'], 'LIT-001 population jump target', minimum=1)
    if source > 4 or target > 4 or source == target:
        raise PhysicsConfigurationError('LIT-001: population jumps require distinct source and target in states 1..4.')
    rate = _real(data['rate_per_us'], 'LIT-001 population jump rate [1/us]', nonnegative=True)
    return PopulationJump(source, target, rate)


def _parse_model(value):
    data = _object(value, ('state_labels', 'rabi_rad_per_us', 'detunings_rad_per_us',
                          'population_jumps', 'dephasing_rates_per_us',
                          'transit_rate_per_us', 'rf_detuning_sign'), 'model')
    labels = _strings(data['state_labels'], 'model.state_labels')
    if len(labels) != 4 or len(set(labels)) != 4:
        raise PhysicsConfigurationError('LIT-001: model.state_labels requires four distinct states in ladder order.')
    drive_values = {}
    for key, nonnegative in (('rabi_rad_per_us', True), ('detunings_rad_per_us', False)):
        raw = _object(data[key], _DRIVES, f'model.{key}')
        drive_values[key] = MappingProxyType({drive: _real(raw[drive], f'LIT-001 {key}.{drive}',
                                                          nonnegative=nonnegative) for drive in _DRIVES})
    jumps = tuple(_parse_population_jump(item) for item in
                  _array(data['population_jumps'], 'model.population_jumps'))
    if len({(jump.source, jump.target) for jump in jumps}) != len(jumps):
        raise PhysicsConfigurationError('LIT-001: duplicate directed population jump.')
    dephasing = tuple(_real(rate, 'LIT-001 pure dephasing [1/us]', nonnegative=True) for rate in
                     _array(data['dephasing_rates_per_us'], 'model.dephasing_rates_per_us'))
    if len(dephasing) != 3:
        raise PhysicsConfigurationError('LIT-001: three pure dephasing rates are required for states 2..4.')
    transit = _real(data['transit_rate_per_us'], 'LIT-001 transit reset [1/us]', nonnegative=True)
    sign = _integer(data['rf_detuning_sign'], 'LIT-001 RF detuning sign', minimum=-1)
    if sign not in (-1, 1):
        raise PhysicsConfigurationError('LIT-001: rf_detuning_sign must be +1 or -1.')
    return LiteratureModel(labels, drive_values['rabi_rad_per_us'],
                           drive_values['detunings_rad_per_us'], jumps, dephasing, transit, sign)


def _axis_value(value, axis):
    return _real(value, f'LIT-001 {axis} [rad/us]', nonnegative=axis.endswith('_rabi'))


def _scan_values(data, axis):
    raw = _object(data, ('start', 'stop', 'count'), 'scan_rad_per_us')
    start = _axis_value(raw['start'], axis)
    stop = _axis_value(raw['stop'], axis)
    count = _integer(raw['count'], 'LIT-001 scan count', minimum=2)
    if start == stop:
        raise PhysicsConfigurationError('LIT-001: scan start and stop must differ.')
    if count > np.iinfo(np.intp).max:
        raise PhysicsConfigurationError('LIT-001: scan count exceeds platform array-index capacity.')
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            grid = np.linspace(start, stop, count, endpoint=True)
            steps = np.diff(grid)
            if not np.isfinite(grid).all() or not (np.all(steps > 0) or np.all(steps < 0)):
                raise PhysicsConfigurationError('LIT-001: scan grid must be finite and strictly monotone.')
    except (FloatingPointError, OverflowError, TypeError, ValueError, MemoryError) as exc:
        raise PhysicsConfigurationError('LIT-001: unable to construct the declared scan grid.') from exc
    return tuple(float(value) for value in grid)


def _parse_analysis(value, model):
    if not isinstance(value, dict):
        raise PhysicsConfigurationError('LIT-001: analysis requires an object.')
    kind = _choice(value.get('kind'), ('spectrum', 'poles'), 'analysis kind')
    keys = {'name', 'kind', 'axis', 'overrides_rad_per_us',
            'backend' if kind == 'spectrum' else 'pole_axis'}
    if ('values_rad_per_us' in value) == ('scan_rad_per_us' in value):
        raise PhysicsConfigurationError('LIT-001: declare either values_rad_per_us or scan_rad_per_us.')
    grid_key = 'values_rad_per_us' if 'values_rad_per_us' in value else 'scan_rad_per_us'
    data = _object(value, keys | {grid_key}, 'analysis')
    name = _string(data['name'], 'analysis name')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', name) or name.upper() in _RESERVED_NAMES:
        raise PhysicsConfigurationError(f'LIT-001: unsafe analysis name {name!r}.')
    axis = _choice(data['axis'], _AXES, 'analysis axis')
    backend = pole_axis = None
    if kind == 'spectrum':
        backend = _choice(data['backend'], _BACKENDS, 'spectrum backend')
    else:
        if axis != 'rf_rabi':
            raise PhysicsConfigurationError('LIT-001: poles analysis requires rf_rabi sweep axis.')
        pole_axis = _choice(data['pole_axis'], _POLE_AXES, 'pole axis')
    if grid_key == 'values_rad_per_us':
        values = tuple(_axis_value(item, axis) for item in _array(data[grid_key], grid_key, minimum=1))
        if len(set(values)) != len(values):
            raise PhysicsConfigurationError('LIT-001: duplicate scan value.')
    else:
        values = _scan_values(data[grid_key], axis)
    raw_overrides = data['overrides_rad_per_us']
    if not isinstance(raw_overrides, dict) or set(raw_overrides) - (_AXES - {axis, pole_axis}):
        raise PhysicsConfigurationError('LIT-001: overrides must use declared axes other than the swept or pole axis.')
    overrides = MappingProxyType({key: _axis_value(val, key) for key, val in raw_overrides.items()})
    if kind == 'spectrum':
        probe_values = (values if axis == 'probe_rabi' else
                        (overrides.get('probe_rabi', model.rabi_rad_per_us['probe']),))
        if any(value <= 0 for value in probe_values):
            raise PhysicsConfigurationError('LIT-001: spectrum requires a positive effective probe Rabi frequency at every point.')
    return LiteratureAnalysis(name, kind, axis, values, overrides, backend, pole_axis)


def parse_literature_profile(document):
    """Validate paper inputs without querying ARC or applying any configuration."""
    if isinstance(document, dict) and type(document.get('schema_version')) is int and document['schema_version'] == 3:
        from .graph_literature import parse_graph_literature
        return parse_graph_literature(document)
    data = _object(document, ('schema_version', 'mode', 'source', 'model', 'analyses'), 'literature profile')
    if type(data['schema_version']) is not int or data['schema_version'] != 2 or data['mode'] != 'literature':
        raise PhysicsConfigurationError('LIT-001: literature mode requires integer schema_version 2.')
    source = _parse_source(data['source'])
    model = _parse_model(data['model'])
    analyses = tuple(_parse_analysis(item, model) for item in _array(data['analyses'], 'analyses', minimum=1))
    if len({analysis.name.casefold() for analysis in analyses}) != len(analyses):
        raise PhysicsConfigurationError('LIT-001: duplicate analysis name.')
    return LiteratureProfile(source, model, analyses)


def literature_profile_document(profile):
    """Export canonical JSON with an explicit grid for each analysis."""
    from .graph_literature import GraphLiteratureProfile
    if isinstance(profile, GraphLiteratureProfile):
        return profile.document()
    if not isinstance(profile, LiteratureProfile):
        raise PhysicsConfigurationError('LIT-001: LiteratureProfile required.')
    source = asdict(profile.source)
    source['locations'] = list(profile.source.locations)
    source['assumptions'] = list(profile.source.assumptions)
    model = profile.model
    analyses = []
    for analysis in profile.analyses:
        document = {'name': analysis.name, 'kind': analysis.kind, 'axis': analysis.axis,
                    'values_rad_per_us': list(analysis.values_rad_per_us),
                    'overrides_rad_per_us': dict(analysis.overrides_rad_per_us)}
        if analysis.kind == 'spectrum':
            document['backend'] = analysis.backend
        else:
            document['pole_axis'] = analysis.pole_axis
        analyses.append(document)
    return {'schema_version': profile.schema_version, 'mode': profile.mode, 'source': source,
            'model': {'state_labels': list(model.state_labels),
                      'rabi_rad_per_us': dict(model.rabi_rad_per_us),
                      'detunings_rad_per_us': dict(model.detunings_rad_per_us),
                      'population_jumps': [asdict(jump) for jump in model.population_jumps],
                      'dephasing_rates_per_us': list(model.dephasing_rates_per_us),
                      'transit_rate_per_us': model.transit_rate_per_us,
                      'rf_detuning_sign': model.rf_detuning_sign},
            'analyses': analyses}

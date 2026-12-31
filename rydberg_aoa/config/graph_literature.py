"""Schema 3 stationary rotating-frame graph with explicit optical geometry."""

from dataclasses import dataclass
import json
import math
import re

import numpy as np

from ..exceptions import PhysicsConfigurationError
from .laboratory import _integer, _real
from .literature_profile import _object, _array, _strings, _parse_source, _choice, _RESERVED_NAMES


@dataclass(frozen=True)
class GraphLiteratureProfile:
    # Store canonical JSON as an immutable snapshot. All execution inputs are
    # revalidated at the public execution boundary as with schema 2.
    canonical_json: str
    schema_version: int = 3
    mode: str = 'literature'

    def document(self):
        return json.loads(self.canonical_json)


def _require(condition, message):
    if not condition:
        raise PhysicsConfigurationError('LIT-003: ' + message)


def _name(value):
    _require(isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value)
             and value.upper() not in _RESERVED_NAMES, 'invalid identifier.')
    return value


def _range(value, name):
    raw = _array(value, name)
    _require(len(raw) == 2, name + ' requires two endpoints.')
    lo, hi = (_real(v, name) for v in raw)
    _require(lo < hi, name + ' must be increasing.')
    return lo, hi


def field_directions_deg(model, angle):
    """Actual lab directions in the common field order, for an analysis angle."""
    angle = _real(angle, 'analysis angle')
    return {name: _real(field['direction_deg'] + field['angle_multiplier']*angle,
                        'actual field direction')
            for name, field in model['fields'].items()}


def parse_graph_literature(document):
    data = _object(document, ('schema_version', 'mode', 'source', 'model', 'analyses'), 'graph literature profile')
    _require(type(data['schema_version']) is int and data['schema_version'] == 3 and data['mode'] == 'literature',
             'schema 3 literature required.')
    _parse_source(data['source'])
    raw_model = data['model']
    keys = ('state_labels', 'fields', 'drives', 'population_jumps',
            'dephasing_rates_per_us', 'transit_rate_per_us', 'probe_drive', 'optical_readout')
    if isinstance(raw_model, dict) and 'population_reservoir' in raw_model:
        keys += ('population_reservoir',)
    model = _object(raw_model, keys, 'graph model')
    labels = _strings(model['state_labels'], 'state_labels', minimum=2)
    n = len(labels)
    _require(len(set(labels)) == n, 'state labels must be distinct.')
    if 'population_reservoir' in model:
        reservoir = _object(model['population_reservoir'], ('label', 'preparation', 'initial_population',
                            'rate_source', 'loss_rates_per_us', 'return_rates_per_us'), 'population reservoir')
        label = reservoir['label']
        _require(isinstance(label, str) and bool(label.strip()) and label == label.strip()
                 and label not in {state.strip() for state in labels},
                 'reservoir label must be a distinct nonempty stripped state name.')
        _require(reservoir['preparation'] == 'ground', 'reservoir preparation must be ground.')
        _require(_real(reservoir['initial_population'], 'initial reservoir population') == 0.,
                 'initial reservoir population must be zero.')
        source = reservoir['rate_source']
        _require(isinstance(source, str) and bool(source.strip()), 'reservoir rate source is required.')
        totals = []
        for name in ('loss_rates_per_us', 'return_rates_per_us'):
            values = _array(reservoir[name], name)
            _require(len(values) == n, 'one reservoir rate per retained state is required.')
            rates = [_real(rate, name, nonnegative=True) for rate in values]
            try:
                total = math.fsum(rates)
            except OverflowError as exc:
                raise PhysicsConfigurationError('LIT-003: nonfinite total reservoir rate.') from exc
            _require(math.isfinite(total), 'nonfinite total reservoir rate.')
            totals.append(total)
        _require((totals[0] > 0 and totals[1] > 0) or totals == [0., 0.],
                 'reservoir loss and return must both be positive or both zero.')
    fields = model['fields']
    _require(isinstance(fields, dict) and bool(fields), 'fields must be a nonempty object.')
    for name, field in fields.items():
        _name(name)
        _object(field, ('detuning_rad_per_us', 'wavelength_m', 'direction_deg', 'angle_multiplier'), 'field')
        _real(field['detuning_rad_per_us'], 'field detuning')
        _real(field['wavelength_m'], 'field wavelength', positive=True)
        _real(field['direction_deg'], 'field direction')
        _real(field['angle_multiplier'], 'angle multiplier')
    drives = {}
    parents = set()
    for edge in _array(model['drives'], 'drives', minimum=1):
        _object(edge, ('name', 'source', 'target', 'field', 'rabi_rad_per_us', 'phase_rad',
                       'detuning_offset_rad_per_us'), 'drive')
        name = _name(edge['name'])
        source = _integer(edge['source'], 'drive source', minimum=1)
        target = _integer(edge['target'], 'drive target', minimum=2)
        _require(source < target <= n and target not in parents, 'each non-ground state must have one earlier parent.')
        _require(name not in drives and isinstance(edge['field'], str) and edge['field'] in fields,
                 'drive name must be unique and field must exist.')
        _real(edge['rabi_rad_per_us'], 'drive Rabi', nonnegative=True)
        _real(edge['phase_rad'], 'drive phase')
        _real(edge['detuning_offset_rad_per_us'], 'drive detuning offset')
        drives[name] = edge
        parents.add(target)
    _require(parents == set(range(2, n + 1)), 'drives must form a rooted tree in basis order.')
    _require(isinstance(model['probe_drive'], str) and model['probe_drive'] in drives, 'invalid probe drive.')
    probe = drives[model['probe_drive']]
    _require(probe['source'] == 1 and probe['rabi_rad_per_us'] > 0, 'probe must drive ground with positive Rabi.')
    jumps = set()
    for jump in _array(model['population_jumps'], 'population jumps'):
        _object(jump, ('source', 'target', 'rate_per_us'), 'population jump')
        i = _integer(jump['source'], 'jump source', minimum=1)
        j = _integer(jump['target'], 'jump target', minimum=1)
        _require(i <= n and j <= n and i != j and (i, j) not in jumps, 'invalid or duplicate jump.')
        _real(jump['rate_per_us'], 'population rate', nonnegative=True)
        jumps.add((i, j))
    rates = _array(model['dephasing_rates_per_us'], 'dephasing')
    _require(len(rates) == n - 1, 'one dephasing coefficient required per excited state.')
    for rate in rates:
        _real(rate, 'dephasing rate', nonnegative=True)
    _real(model['transit_rate_per_us'], 'transit rate', nonnegative=True)
    optical = _object(model['optical_readout'], ('density_m3', 'dipole_c_m', 'path_length_m', 'overlap'), 'optical readout')
    for key in ('density_m3', 'dipole_c_m', 'path_length_m'):
        _real(optical[key], key, positive=True)
    overlap = optical['overlap']
    _require(isinstance(overlap, dict), 'overlap requires an object.')
    kind = _choice(overlap.get('kind'), ('none', 'equal_cylinders', 'gaussian_beams'), 'overlap kind')
    if kind == 'none':
        _object(overlap, ('kind',), 'overlap')
    else:
        geometry = (('probe_waist_m', 'field_waist_m', 'offset_m') if kind == 'gaussian_beams'
                    else ('diameter_m',))
        _object(overlap, ('kind', 'field', 'application', *geometry), 'overlap')
        _require(isinstance(overlap['field'], str) and overlap['field'] in fields and overlap['field'] != probe['field'],
                 'overlap field must be a non-probe field.')
        _choice(overlap['application'], ('density', 'interaction_path'), 'overlap application')
        if kind == 'gaussian_beams':
            _require(any(edge['field'] == overlap['field'] and edge['rabi_rad_per_us'] > 0
                         for edge in drives.values()), 'Gaussian overlap field must drive a transition.')
            for key in ('probe_waist_m', 'field_waist_m'):
                _real(overlap[key], key, positive=True)
            _real(overlap['offset_m'], 'offset_m', nonnegative=True)
        else:
            _real(overlap['diameter_m'], 'beam diameter', positive=True)
    names = set()
    for analysis in _array(data['analyses'], 'analyses', minimum=1):
        _object(analysis, ('name', 'kind', 'scan_field', 'angles_deg', 'scan_rad_per_us', 'peak_window_rad_per_us',
                          'reference_drives_off', 'quadrature'), 'angle spectrum analysis')
        name = _name(analysis['name']).casefold()
        _require(name not in names and analysis['kind'] == 'angle_spectrum', 'invalid or duplicate analysis.')
        names.add(name)
        _require(isinstance(analysis['scan_field'], str) and analysis['scan_field'] in fields, 'unknown scan field.')
        angles = [_real(v, 'angle') for v in _array(analysis['angles_deg'], 'angles', minimum=1)]
        _require(len(set(angles)) == len(angles) and all(0 <= a <= 180 for a in angles), 'angles must be distinct in [0,180].')
        scan = _object(analysis['scan_rad_per_us'], ('start', 'stop', 'count'), 'scan')
        start, stop = (_real(scan[k], k) for k in ('start', 'stop'))
        count = _integer(scan['count'], 'scan count', minimum=5)
        _require(start < stop and count <= np.iinfo(np.intp).max and (stop-start)/(count-1) > 0,
                 'invalid uniform scan grid.')
        _require(np.all(np.diff(np.linspace(start, stop, count)) > 0), 'scan grid must be strictly increasing.')
        lo, hi = _range(analysis['peak_window_rad_per_us'], 'peak window')
        _require(start < lo < hi < stop, 'peak window must be strictly inside scan.')
        off = _strings(analysis['reference_drives_off'], 'reference drives off', minimum=1)
        _require(len(set(off)) == len(off) and set(off) <= drives.keys() and model['probe_drive'] not in off,
                 'reference drives must be distinct non-probe drives.')
        raw = analysis['quadrature']
        keys = ('method', 'temperature_k', 'atom_mass_kg', 'n_sigma', 'velocity_scale_ms',
                'initial_nodes', 'max_refinements', 'coherence_atol', 'coherence_rtol', 'metric_rtol')
        if isinstance(raw, dict) and 'velocity_axis_field' in raw:
            keys += ('velocity_axis_field',)
        q = _object(raw, keys, 'quadrature')
        _choice(q['method'], ('convolution', 'tensor'), 'quadrature method')
        _real(q['temperature_k'], 'temperature', nonnegative=True)
        for key in ('atom_mass_kg', 'n_sigma', 'velocity_scale_ms', 'coherence_atol', 'metric_rtol'):
            _real(q[key], key, positive=True)
        _real(q['coherence_rtol'], 'coherence rtol', nonnegative=True)
        nodes = _integer(q['initial_nodes'], 'initial nodes', minimum=3)
        _require(nodes % 2 == 1, 'initial nodes must be odd.')
        _integer(q['max_refinements'], 'max refinements', minimum=1)
        axis = q.get('velocity_axis_field')
        if 'velocity_axis_field' in q:
            _require(isinstance(axis, str) and axis in fields,
                     'velocity axis must name a declared field.')
        if kind == 'gaussian_beams' or axis is not None:
            for angle in angles:
                directions = field_directions_deg(model, angle)
                reference = directions[axis] if axis is not None else 0.
                for field_name, direction in directions.items():
                    relative = _real(direction-reference, 'relative velocity direction')
                    if q['method'] == 'convolution' and field_name != analysis['scan_field']:
                        _require(abs(np.sin(np.deg2rad(relative))) < 1e-12,
                                 'convolution requires transverse shifts only on the scanned field.')
                if kind == 'gaussian_beams':
                    _real(directions[overlap['field']]-directions[probe['field']], 'relative overlap direction')
        elif q['method'] == 'convolution':
            for field_name, field in fields.items():
                if field_name != analysis['scan_field']:
                    _require(all(abs(np.sin(np.deg2rad(field['direction_deg'] + field['angle_multiplier']*a))) < 1e-12
                                 for a in angles), 'convolution requires transverse shifts only on the scanned field.')
    return GraphLiteratureProfile(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True))

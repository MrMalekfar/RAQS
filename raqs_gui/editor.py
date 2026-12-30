"""Typed profile controls; scientific validation remains in the core parser."""
import copy
import json
import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QLabel, QLineEdit, QScrollArea,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QStackedWidget, QPushButton, QHBoxLayout, QListWidget,
)


def unit_for(path):
    name = next((part for part in reversed(path) if isinstance(part, str)), '')
    literature_units = {'coherence_atol': 'us/rad', 'atom_mass_kg': 'kg', 'velocity_scale_ms': 'm/s',
                        'density_m3': '1/m³', 'dipole_c_m': 'C m', 'phase_rad': 'rad'}
    if path and path[0] in ('model', 'analyses') and name in literature_units:
        return literature_units[name]
    if path[:2] in (('model', 'rabi_rad_per_us'), ('model', 'detunings_rad_per_us')):
        return 'rad/us'
    if len(path) == 4 and path[0] == 'analyses' and isinstance(path[1], int) and path[2] in (
            'overrides_rad_per_us', 'scan_rad_per_us'):
        return '' if name == 'count' else 'rad/us'
    for suffix, unit in (('_rad_per_us', 'rad/us'), ('_per_us', '1/us'), ('_mhz', 'MHz'), ('_hz', 'Hz'),
                         ('_nm', 'nm'), ('_mw', 'mW'), ('_mm', 'mm'),
                         ('_us', 'us'), ('_deg', 'deg'), ('_m', 'm'),
                         ('_k', 'K'), ('_vm', 'V/m')):
        if name.endswith(suffix):
            return unit
    return ''


def number(text):
    value = json.loads(text)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Enter a finite number using a decimal point or scientific notation.')
    return value


SECTION_NAMES = {'General': 'Profile contract', 'RF local oscillator': 'RF Local Oscillator', 'RF signal': 'RF Signal',
    'lo_phase_reference': 'LO phase reference', 'atom': 'Atom & isotope', 'preparation': 'Prepared channel',
    'ladder': 'Prepared atomic states', 'execution': 'Array & acquisition', 'bounds': 'Hardware search limits',
    'environment': 'Thermal & relaxation', 'spectrum': 'EIT spectrum', 'noise': 'Noise & detector',
    'numerics': 'Solver controls', 'temporal_doppler': 'Temporal Doppler', 'radiative': 'Radiative rates',
    'measurement': 'Measurement mode', 'quantization_axis': 'Quantization axis', 'provenance': 'Input provenance',
    'study': 'Parameter study (execution unavailable)', 'magnetic_core': 'Magnetic core (execution unavailable)'}


def field_label(key):
    exact = {'f': 'F', 'mf': 'mF', 'j': 'j', 'mj': 'mJ', 'n': 'n', 'l': 'l',
             'beam_waist_mm': 'Beam radius (1/e² intensity)', 'polarization': 'Polarization q',
             'rydberg1_mj': 'Rydberg 1 mJ', 'rydberg2_mj': 'Rydberg 2 mJ'}
    if key in exact:
        return exact[key]
    for suffix in ('_rad_per_us', '_per_us', '_mhz', '_hz', '_nm', '_mw', '_mm', '_us', '_deg', '_m', '_k', '_vm'):
        if key.endswith(suffix):
            key = key[:-len(suffix)]
            break
    return key.replace('_', ' ').capitalize()


LITERATURE_LABELS = {
    'source': 'Source & assumptions', 'model': 'Effective model', 'analyses': 'Stationary analyses',
    'state_labels': 'State labels (basis order)', 'population_jumps': 'Directed population jumps',
    'drives': 'Coherent drives', 'rabi_rad_per_us': 'Rabi frequency', 'detunings_rad_per_us': 'Detunings',
    'dephasing_rates_per_us': 'Pure dephasing rates (excited-state order)', 'transit_rate_per_us': 'Transit reset rate',
    'scan_rad_per_us': 'Uniform scan', 'values_rad_per_us': 'Explicit scan values',
    'overrides_rad_per_us': 'Fixed overrides', 'density_m3': 'Density', 'dipole_c_m': 'Effective probe dipole',
    'phase_rad': 'Phase', 'atom_mass_kg': 'Atom mass', 'velocity_scale_ms': 'Velocity scale',
    'coherence_atol': 'Coherence absolute tolerance', 'coherence_rtol': 'Coherence relative tolerance',
    'metric_rtol': 'Metric relative tolerance', 'rf_detuning_sign': 'RF detuning sign',
    'optical_readout': 'Optical readout', 'reference_drives_off': 'Drives off for reference',
    'peak_window_rad_per_us': 'Peak search window', 'angles_deg': 'Scan angles',
}


class ProfileEditor(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.document = None
        self.readers = {}
        self.controls = {}
        self.default_atom = None
        self.errors = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.sections = QListWidget()
        self.sections.setObjectName('configurationSections')
        self.sections.setAccessibleName('Scientific configuration sections')
        self.sections.setFixedWidth(180)
        self.sections.setWordWrap(True)
        self.pages = QStackedWidget()
        self.sections.currentRowChanged.connect(self.pages.setCurrentIndex)
        layout.addWidget(self.sections)
        layout.addWidget(self.pages, 1)

    def clear_profile(self):
        self.sections.clear()
        while self.pages.count():
            page = self.pages.widget(0)
            self.pages.removeWidget(page)
            page.deleteLater()
        self.document = None
        self.readers = {}
        self.controls = {}
        self.default_atom = None
        self.errors = {}

    def load_document(self, document):
        self.clear_profile()
        self.document = copy.deepcopy(document)
        sections = [('General', (), {key: value for key, value in document.items() if not isinstance(value, (dict, list))})]
        for key, value in document.items():
            if key == 'fields':
                sections.extend((title, ('fields', role), value[role]) for role, title in (
                    ('probe', 'Probe laser'), ('coupling', 'Coupling laser'), ('lo', 'RF local oscillator'), ('signal', 'RF signal')))
            elif isinstance(value, (dict, list)):
                sections.append((key, (key,), value))
        if 'atom' not in document and document.get('mode') != 'literature':
            from rydberg_aoa.config.atom_species import LEGACY_ATOM
            self.default_atom = {'species': LEGACY_ATOM.species, 'isotope_fraction': LEGACY_ATOM.isotope_fraction}
            sections.append(('atom', ('atom',), self.default_atom))
        for name, path, value in sections:
            page = QWidget()
            form = QFormLayout(page)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            form.setContentsMargins(12, 12, 12, 12)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            if name == 'General':
                for key, scalar in value.items():
                    form.addRow(field_label(key), self.control_row((key,), scalar))
            else:
                self.add_fields(form, path, value)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
            title = LITERATURE_LABELS.get(name) if document.get('mode') == 'literature' else None
            self.sections.addItem(title or SECTION_NAMES.get(name, name.replace('_', ' ').title()))
        if self.pages.count() > 1:
            self.sections.setCurrentRow(1)

    def literature_records(self, value):
        return (self.document.get('mode') == 'literature' and isinstance(value, list) and bool(value)
                and all(isinstance(item, dict) for item in value))

    def label_for(self, path):
        key = path[-1]
        if self.document.get('mode') == 'literature':
            if len(path) == 3 and path[:2] == ('model', 'fields'):
                return key
            if key in ('source', 'target') and path[:2] in (('model', 'drives'), ('model', 'population_jumps')):
                return f'{key.capitalize()} state (1-based)'
            return LITERATURE_LABELS.get(key, field_label(key))
        return field_label(key)

    def add_fields(self, form, path, value):
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = (*path, key)
                if isinstance(child, dict) or self.literature_records(child):
                    title = (self.label_for(child_path) if self.document.get('mode') == 'literature'
                             else key.replace('_', ' ').title())
                    group = QGroupBox(title)
                    nested = QFormLayout(group)
                    self.add_fields(nested, child_path, child)
                    form.addRow(group)
                else:
                    unit = unit_for(child_path)
                    form.addRow(self.label_for(child_path) + (f' [{unit}]' if unit else ''),
                                self.control_row(child_path, child))
        elif self.literature_records(value):
            # Large composite collections use the existing tree editor instead
            # of eagerly allocating a separate widget for every scalar field.
            if len(value) > 32:
                note = QLabel(f'{len(value)} entries. Use Advanced structure to edit this collection.')
                note.setWordWrap(True)
                form.addRow(note)
                return
            item_name = {'analyses': 'Analysis', 'drives': 'Drive', 'population_jumps': 'Jump'}.get(path[-1], 'Entry')
            for index, item in enumerate(value):
                group = QGroupBox(f'{item_name} {index + 1}')
                nested = QFormLayout(group)
                self.add_fields(nested, (*path, index), item)
                form.addRow(group)
        else:
            form.addRow(self.control_row(path, value))

    def control_row(self, path, value):
        control = self.make_control(path, value)
        wrapper = QWidget(); layout = QVBoxLayout(wrapper); layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(3)
        layout.addWidget(control)
        if isinstance(control, QTableWidget):
            row = QHBoxLayout()
            vector = bool(control.property('vector'))
            duplicate = QPushButton('Duplicate value' if vector else 'Duplicate row')
            remove = QPushButton('Remove value' if vector else 'Remove row')
            def duplicate_row():
                if vector:
                    index = control.columnCount()
                    selected = max(0, control.currentColumn())
                    text = control.item(0, selected).text() if index else '0'
                    control.blockSignals(True)
                    control.insertColumn(index)
                    control.setItem(0, index, QTableWidgetItem(text))
                    control.blockSignals(False); self.changed.emit()
                    return
                previous = max(0, control.currentRow())
                data = [control.item(previous, j).text() for j in range(control.columnCount())] if control.rowCount() else ['0'] * control.columnCount()
                control.blockSignals(True)
                index = control.rowCount(); control.insertRow(index)
                for j, text in enumerate(data): control.setItem(index, j, QTableWidgetItem(text))
                control.blockSignals(False); self.changed.emit()
            def remove_row():
                if vector:
                    if control.columnCount(): control.removeColumn(max(0, control.currentColumn())); self.changed.emit()
                elif control.rowCount(): control.removeRow(max(0, control.currentRow())); self.changed.emit()
            duplicate.clicked.connect(duplicate_row); remove.clicked.connect(remove_row)
            row.addWidget(duplicate); row.addWidget(remove); row.addStretch(); layout.addLayout(row)
        error = QLabel(); error.setObjectName('fieldError'); error.setWordWrap(True); error.hide()
        self.errors[path] = error; layout.addWidget(error)
        tooltip = '.'.join(map(str, path))
        if control.toolTip():
            tooltip += '\n' + control.toolTip()
        control.setToolTip(tooltip)
        return wrapper

    def make_control(self, path, value):
        key = path[-1]
        choices = None
        if type(value) is bool:
            choices = [('Enabled', True), ('Disabled', False)]
        elif key == 'polarization':
            choices = [('q = -1', -1), ('q = 0', 0), ('q = +1', 1)]
        elif key == 'species':
            from rydberg_aoa.config.atom_species import species_capabilities
            choices = [(name, name) for name in species_capabilities()['species']]
        elif key == 'doa_method':
            choices = [(name, name) for name in ('phase_beamforming', 'bartlett', 'mvdr', 'capon', 'music', 'esprit', 'root_music')]
        elif path == ('environment', 'rate_source'):
            choices = [('Explicit rates', 'explicit'), ('Thermal budget', 'thermal_budget')]
        elif path == ('measurement', 'mode'):
            choices = [('Angle of arrival', 'aoa'), ('IF-only', 'if_only')]
        elif self.document.get('mode') == 'literature':
            if path[0] == 'analyses' and key in ('backend', 'pole_axis', 'axis'):
                from rydberg_aoa.config.literature_profile import _AXES, _BACKENDS, _POLE_AXES
                analysis = self.document['analyses'][path[1]]
                options = {'backend': _BACKENDS, 'pole_axis': _POLE_AXES,
                           'axis': ('rf_rabi',) if analysis['kind'] == 'poles' else sorted(_AXES)}
                choices = [(name, name) for name in options[key]]
            elif key == 'method' and path[-2] == 'quadrature':
                choices = [(name, name) for name in ('convolution', 'tensor')]
            elif key == 'application' and path[-2] == 'overlap':
                choices = [(name, name) for name in ('density', 'interaction_path')]
            elif key == 'rf_detuning_sign':
                choices = [('−1', -1), ('+1', 1)]
        if choices is not None:
            control = QComboBox()
            for label, data in choices:
                control.addItem(label, data)
            index = next((i for i, (_, data) in enumerate(choices) if type(data) is type(value) and data == value), -1)
            if index < 0:
                control.addItem(str(value), value)
                index = control.count() - 1
            control.setCurrentIndex(index)
            self.readers[path] = control.currentData
            control.currentIndexChanged.connect(lambda _: self.changed.emit())
        elif isinstance(value, list) and value and all(type(v) in (int, float) for v in value):
            control = self.number_table(path, [value], vector=True)
        elif isinstance(value, list) and value and all(isinstance(row, list) and len(row) == len(value[0]) and all(type(v) in (int, float) for v in row) for row in value):
            control = self.number_table(path, value, vector=False)
        elif (self.document.get('mode') == 'literature' and isinstance(value, list) and value
              and all(isinstance(item, str) for item in value)):
            control = self.text_table(path, value)
        elif isinstance(value, (dict, list)):
            text = ('No entries. Use Advanced structure to add entries.'
                    if self.document.get('mode') == 'literature' and value == []
                    else json.dumps(value, ensure_ascii=False))
            control = QLabel(text)
            control.setWordWrap(True)
        else:
            control = QLineEdit(str(value) if value is not None else 'null')
            if path == ('noise', 'readout', 'model'):
                control.setReadOnly(True)
                control.setToolTip('Use Add / replace option or Advanced structure to change the model and its required parameters together.')
            elif self.document.get('mode') == 'literature' and key == 'kind':
                control.setReadOnly(True)
                control.setToolTip('Use Advanced structure to change the kind and its required fields together.')
            elif key in ('mode', 'schema_version') or value is None:
                control.setReadOnly(True)
                control.setToolTip('Choose a different New Profile template or import a profile to change its structure.')
            else:
                self.readers[path] = (lambda c=control: number(c.text())) if type(value) in (int, float) else control.text
                control.textChanged.connect(lambda _: self.changed.emit())
        control.setAccessibleName('.'.join(map(str, path)))
        self.controls[path] = control
        return control

    def number_table(self, path, rows, *, vector):
        table = QTableWidget(len(rows), len(rows[0]))
        table.setProperty('vector', vector)
        table.setMinimumHeight(100)
        table.setMaximumHeight(200)
        table.horizontalHeader().setStretchLastSection(True)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table.setItem(i, j, QTableWidgetItem(str(value)))
        def read():
            values = [[number(table.item(i, j).text()) for j in range(table.columnCount())]
                      for i in range(table.rowCount())]
            return values[0] if vector and values else values
        self.readers[path] = read
        table.cellChanged.connect(lambda *_: self.changed.emit())
        return table

    def text_table(self, path, values):
        table = QTableWidget(len(values), 1)
        table.setHorizontalHeaderLabels(['State label' if path[-1] == 'state_labels' else 'Value'])
        table.setMinimumHeight(100)
        table.setMaximumHeight(200)
        table.horizontalHeader().setStretchLastSection(True)
        for index, value in enumerate(values):
            table.setItem(index, 0, QTableWidgetItem(value))
        self.readers[path] = lambda: [table.item(i, 0).text() for i in range(table.rowCount())]
        table.cellChanged.connect(lambda *_: self.changed.emit())
        return table

    def snapshot(self):
        if self.document is None:
            raise ValueError('Open a profile or choose New Profile first.')
        result = copy.deepcopy(self.document)
        values = {}
        failures = []
        for path, reader in self.readers.items():
            self.errors[path].hide()
            self.controls[path].setProperty('invalid', False)
            try:
                values[path] = reader()
            except (ValueError, OverflowError) as exc:
                failures.append(f'{".".join(map(str, path))}: {exc}')
                self.errors[path].setText('Enter a finite number; use a decimal point or scientific notation.')
                self.errors[path].show()
                self.controls[path].setProperty('invalid', True)
            self.controls[path].style().unpolish(self.controls[path]); self.controls[path].style().polish(self.controls[path])
        if failures:
            raise ValueError(failures[0])
        if self.default_atom is not None:
            atom = {key: values[('atom', key)] for key in self.default_atom}
            if atom != self.default_atom:
                result['atom'] = atom
        for path, value in values.items():
            if path[0] == 'atom' and 'atom' not in result:
                continue
            parent = result
            for key in path[:-1]:
                parent = parent[key]
            parent[path[-1]] = value
        return (json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')

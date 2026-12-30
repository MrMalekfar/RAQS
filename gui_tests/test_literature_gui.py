"""Edit and execute the Shi, Jing, and Su Literature models in the Qt workbench."""

import json
import os
import subprocess
import sys

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QFileDialog, QGroupBox

from gui_tests.test_live import wait_for_worker
from raqs_gui.editor import unit_for
from raqs_gui.jobs import read_result
from rydberg_aoa.simulation.literature_comparison import compare_reference_data
from raqs_gui.window import MainWindow, ROOT


SHI_PROFILE = ROOT / 'examples/literature002/shi2021.json'
SU_PROFILE = ROOT / 'examples/literature003/su2025_main_peak.json'
JING_PROFILE = ROOT / 'examples/literature004/jing2020_resonant_lo.json'


def test_shi_import_and_edit_do_not_inject_hardware_inputs(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.show()
        app.processEvents()
        assert window.sensing_button.text() == 'Start Calculation'
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(SHI_PROFILE), ''))
        QTest.mouseClick(window.open_button, Qt.MouseButton.LeftButton)
        declared = json.loads(SHI_PROFILE.read_bytes())
        assert window.profile.mode == 'literature'
        assert json.loads(window.editor.snapshot()) == declared
        assert window.editor.default_atom is None
        assert ('atom', 'species') not in window.editor.controls
        assert 'effective model' in window.profile_label.text()
        assert window.sensing_button.text() == 'Run Spectrum'
        assert window.sensing_button.isEnabled() and window.diagnostic_button.isEnabled()
        assert 'stationary literature analyses' in window.eligibility.text()

        control = window.editor.controls[('model', 'rabi_rad_per_us', 'probe')]
        control.setText('-1')
        assert window.profile is None and not window.sensing_button.isEnabled()
        control.setText('0.001')
        assert window.profile.mode == 'literature' and window.sensing_button.isEnabled()
        expected = declared
        expected['model']['rabi_rad_per_us']['probe'] = .001
        assert json.loads(window.raw) == expected == json.loads(window.profile_text.toPlainText())
        assert json.loads(SHI_PROFILE.read_bytes())['model']['rabi_rad_per_us']['probe'] != .001
    finally:
        window.dirty = False
        window.close()


def test_short_shi_worker_displays_certified_spectrum_and_poles(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        shortened = json.loads(SHI_PROFILE.read_bytes())
        analyses = {row['name']: row for row in shortened['analyses']}
        spectrum = analyses['fig2_probe']
        spectrum['scan_rad_per_us']['count'] = 5
        poles = analyses['probe_threshold_checks']
        shortened['analyses'] = [spectrum, poles]
        source = tmp_path / 'shortened_shi.json'
        source.write_text(json.dumps(shortened, ensure_ascii=False), encoding='utf-8')
        assert window.load_profile(source)
        window.output.setText(str(tmp_path / 'results'))
        window.show()
        app.processEvents()
        QTest.mouseClick(window.sensing_button, Qt.MouseButton.LeftButton)
        assert window.active and not window.editor.isEnabled()
        wait_for_worker(app, window)
        assert window.editor.isEnabled() and window.sensing_button.isEnabled()
        report, images = read_result(window.result_directory)
        assert report['mode'] == 'literature' and not report['diagnostics_only']
        assert report['source']['doi'] == shortened['source']['doi']
        assert report['measurement'] == {'mode': 'literature'}
        assert 'atom' not in report and 'sensing' not in report and 'signed_if_mhz' not in report
        assert report['analyses'][0]['stationary_states_certified'] == 5
        assert report['analyses'][1]['pole_count'] == 3
        assert '2 stationary analyses' in window.result_label.text()
        rows = {window.summary_table.item(i, 0).text(): window.summary_table.item(i, 1).text()
                for i in range(window.summary_table.rowCount())}
        assert rows['Mode'] == 'Literature' and rows['Completed analyses'] == '2'
        assert rows['Certified stationary states'] == '5'
        assert rows['Source'] == shortened['source']['title']
        assert not any(term in row.lower() for row in rows for term in ('aoa', 'azimuth', 'signed if', 'atomic species'))
        assert 'AoA' not in window.result_label.text()
        assert len(images) == 2 and not window.image.pixmap().isNull()
        assert (window.result_directory / 'profile.json').read_bytes() == source.read_bytes()
        with np.load(window.result_directory / 'simulation_arrays.npz', allow_pickle=False) as arrays:
            assert arrays['fig2_probe__density_matrices'].shape == (5, 4, 4)
            assert arrays['probe_threshold_checks__poles_rad_per_us'].shape == (3, 3)
            assert np.all(np.isfinite(arrays['fig2_probe__absorption_per_rabi']))
            assert not {'if_snapshots', 'sample_covariance', 'time_traces'} & set(arrays.files)
    finally:
        window.dirty = False
        if not window.active:
            window.close()


def assert_draft_blocked(window):
    assert window.raw is None and window.profile is None
    assert not window.sensing_button.isEnabled() and not window.diagnostic_button.isEnabled()
    assert not window.copy_button.isEnabled()


def test_ladder_records_scan_and_enum_edits_round_trip(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        source = tmp_path / 'shi.json'
        source.write_bytes(SHI_PROFILE.read_bytes())
        original = source.read_bytes()
        assert window.load_profile(source)
        expected = json.loads(original)
        controls = window.editor.controls
        sections = [window.editor.sections.item(i).text() for i in range(window.editor.sections.count())]
        assert {'Source & assumptions', 'Effective model', 'Stationary analyses'} <= set(sections)
        assert window.editor.label_for(('model', 'population_jumps', 0, 'target')) == 'Target state (1-based)'
        assert unit_for(('model', 'population_jumps', 0, 'rate_per_us')) == '1/us'
        assert unit_for(('analyses', 2, 'scan_rad_per_us', 'start')) == 'rad/us'
        assert unit_for(('analyses', 2, 'scan_rad_per_us', 'count')) == ''

        jump = controls[('model', 'population_jumps', 0, 'rate_per_us')]
        jump.setText('-1')
        assert_draft_blocked(window)
        jump.setText('38')
        expected['model']['population_jumps'][0]['rate_per_us'] = 38
        target = controls[('model', 'population_jumps', 0, 'target')]
        target.setText('2')
        assert_draft_blocked(window)
        target.setText('1')
        count = controls[('analyses', 2, 'scan_rad_per_us', 'count')]
        count.setText('1')
        assert_draft_blocked(window)
        count.setText('5')
        expected['analyses'][2]['scan_rad_per_us']['count'] = 5
        backend = controls[('analyses', 2, 'backend')]
        assert isinstance(backend, QComboBox) and backend.findData('hermitian') >= 0
        backend.setCurrentIndex(backend.findData('hermitian'))
        expected['analyses'][2]['backend'] = 'hermitian'
        pole_axis = controls[('analyses', 8, 'pole_axis')]
        assert isinstance(pole_axis, QComboBox) and pole_axis.count() == 2
        pole_axis.setCurrentIndex(pole_axis.findData('coupling_detuning'))
        expected['analyses'][8]['pole_axis'] = 'coupling_detuning'
        labels = controls[('model', 'state_labels')]
        labels.item(2, 0).setText('3: R1 — declared label')
        expected['model']['state_labels'][2] = '3: R1 — declared label'

        assert window.sensing_button.isEnabled() and window.copy_button.isEnabled()
        assert json.loads(window.raw) == json.loads(window.editor.snapshot()) == expected
        assert 'scan_rad_per_us' in expected['analyses'][2]
        assert window.editor.default_atom is None and 'atom' not in expected
        saved = tmp_path / 'edited.json'
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(saved), ''))
        window.save_copy()
        assert saved.read_bytes() == window.raw and source.read_bytes() == original
        assert window.load_profile(saved)
        assert json.loads(window.editor.snapshot()) == expected
    finally:
        window.dirty = False
        window.close()


def test_graph_records_thermal_optical_and_angle_edits(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        # Arbitrary field IDs must remain literal and must not affect units.
        expected = json.loads(SU_PROFILE.read_bytes())
        model = expected['model']
        model['fields']['source'] = model['fields'].pop('probe')
        model['fields']['scan_rad_per_us'] = model['fields'].pop('coupling')
        model['drives'][0]['field'] = 'source'
        model['drives'][1]['field'] = 'scan_rad_per_us'
        model['optical_readout']['overlap']['field'] = 'scan_rad_per_us'
        expected['analyses'][0]['scan_field'] = 'scan_rad_per_us'
        source = tmp_path / 'graph.json'
        source.write_text(json.dumps(expected, ensure_ascii=False), encoding='utf-8')
        original = source.read_bytes()
        assert window.load_profile(source)
        assert json.loads(window.editor.snapshot()) == expected
        controls = window.editor.controls
        groups = {group.title() for group in window.editor.findChildren(QGroupBox)}
        assert {'source', 'scan_rad_per_us'} <= groups
        for path, unit in (
                (('model', 'fields', 'scan_rad_per_us', 'wavelength_m'), 'm'),
                (('model', 'fields', 'scan_rad_per_us', 'direction_deg'), 'deg'),
                (('model', 'drives', 1, 'phase_rad'), 'rad'),
                (('model', 'drives', 1, 'rabi_rad_per_us'), 'rad/us'),
                (('model', 'optical_readout', 'density_m3'), '1/m³'),
                (('model', 'optical_readout', 'dipole_c_m'), 'C m'),
                (('analyses', 0, 'quadrature', 'atom_mass_kg'), 'kg'),
                (('analyses', 0, 'quadrature', 'velocity_scale_ms'), 'm/s'),
                (('analyses', 0, 'quadrature', 'coherence_atol'), 'us/rad'),
                (('analyses', 0, 'angles_deg'), 'deg')):
            assert path in controls and unit_for(path) == unit

        target = controls[('model', 'drives', 1, 'target')]
        target.setText('2')
        assert_draft_blocked(window)
        target.setText('3')
        controls[('model', 'drives', 1, 'phase_rad')].setText('0.125')
        model['drives'][1]['phase_rad'] = 0.125
        angle = controls[('analyses', 0, 'angles_deg')].item(0, 0)
        angle.setText('181')
        assert_draft_blocked(window)
        angle.setText('1.5')
        expected['analyses'][0]['angles_deg'][0] = 1.5
        nodes = controls[('analyses', 0, 'quadrature', 'initial_nodes')]
        nodes.setText('128')
        assert_draft_blocked(window)
        nodes.setText('131')
        expected['analyses'][0]['quadrature']['initial_nodes'] = 131
        method = controls[('analyses', 0, 'quadrature', 'method')]
        assert isinstance(method, QComboBox)
        method.setCurrentIndex(method.findData('tensor'))
        expected['analyses'][0]['quadrature']['method'] = 'tensor'
        application = controls[('model', 'optical_readout', 'overlap', 'application')]
        application.setCurrentIndex(application.findData('interaction_path'))
        model['optical_readout']['overlap']['application'] = 'interaction_path'
        off = controls[('analyses', 0, 'reference_drives_off')].item(0, 0)
        off.setText('probe')
        assert_draft_blocked(window)
        off.setText('coupling_main')
        assert window.sensing_button.isEnabled() and window.copy_button.isEnabled()
        assert json.loads(window.raw) == json.loads(window.editor.snapshot()) == expected
        assert source.read_bytes() == original and 'atom' not in expected and 'fields' not in expected
    finally:
        window.dirty = False
        window.close()


def test_long_analysis_collection_is_preserved_in_advanced_structure(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        document = json.loads(JING_PROFILE.read_bytes())
        analysis = document['analyses'][0]
        document['analyses'] = [dict(analysis, name=f'lo_scan_{i}') for i in range(40)]
        source = tmp_path / 'many_analyses.json'
        source.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
        assert window.load_profile(source)
        assert window.structure_button.isEnabled() and window.sensing_button.isEnabled()
        assert all(path[0] != 'analyses' for path in window.editor.controls)
        assert json.loads(window.editor.snapshot()) == document
    finally:
        window.dirty = False
        window.close()


def run_gui_and_cli(app, window, tmp_path):
    raw = window.raw
    window.output.setText(str(tmp_path / 'gui'))
    window.show()
    app.processEvents()
    QTest.mouseClick(window.sensing_button, Qt.MouseButton.LeftButton)
    assert window.active and not window.editor.isEnabled()
    wait_for_worker(app, window)
    assert window.editor.isEnabled() and window.sensing_button.isEnabled()
    directory = window.result_directory
    assert (directory / 'profile.json').read_bytes() == raw
    gui_report, images = read_result(directory)
    assert images and gui_report['mode'] == 'literature' and not gui_report['diagnostics_only']

    cli_directory = tmp_path / 'cli'
    completed = subprocess.run([sys.executable, '-B', 'main.py', '--profile', str(directory / 'profile.json'),
                                '--no-plots', '--output-dir', str(cli_directory)], cwd=ROOT, capture_output=True,
                               text=True, timeout=180)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    cli_report, _ = read_result(cli_directory)
    assert (cli_directory / 'profile.json').read_bytes() == raw
    for key in ('source', 'model', 'scope', 'analyses'):
        assert gui_report[key] == cli_report[key]
    with np.load(directory / 'simulation_arrays.npz', allow_pickle=False) as gui_arrays, np.load(
            cli_directory / 'simulation_arrays.npz', allow_pickle=False) as cli_arrays:
        assert set(gui_arrays.files) == set(cli_arrays.files)
        for key in gui_arrays.files:
            np.testing.assert_array_equal(gui_arrays[key], cli_arrays[key])
    return directory, gui_report


def test_untouched_jing_template_worker_and_cli_pass_pinned_benchmark(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        index = window.template_choice.findData('literature004/jing2020_resonant_lo.json')
        assert index >= 0
        window.template_choice.setCurrentIndex(index)
        window.new_profile()
        source = JING_PROFILE.read_bytes()
        assert window.raw == source and json.loads(window.editor.snapshot()) == json.loads(source)
        directory, report = run_gui_and_cli(app, window, tmp_path)
        assert report['analyses'][0]['stationary_states_certified'] == 18
        comparison = compare_reference_data(directory, JING_PROFILE.parent / 'reference.json',
                                            benchmark_path=JING_PROFILE.parent / 'benchmark.json')
        assert comparison['comparison']['passes']
        assert comparison['comparison']['accepted'] == [True] * 18
        assert JING_PROFILE.read_bytes() == source
    finally:
        window.dirty = False
        if not window.active:
            window.close()


def test_short_su_graph_worker_and_cli_agree(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        # Use the existing zero-temperature synthetic control for the Su topology.
        document = json.loads(SU_PROFILE.read_bytes())
        analysis = document['analyses'][0]
        analysis.update(angles_deg=[2., 0.], scan_rad_per_us={'start': -60, 'stop': 60, 'count': 121},
                        peak_window_rad_per_us=[-40, 40])
        analysis['quadrature'].update(temperature_k=0, initial_nodes=3, max_refinements=3)
        model = document['model']
        model['optical_readout'].update(density_m3=1e14, overlap={'kind': 'none'})
        model['drives'][0]['rabi_rad_per_us'] = 0.1
        model['drives'][1]['rabi_rad_per_us'] = 12.
        source = tmp_path / 'shortened_su.json'
        source.write_text(json.dumps(document, ensure_ascii=False), encoding='utf-8')
        assert window.load_profile(source)
        directory, report = run_gui_and_cli(app, window, tmp_path)
        assert report['input_schema_version'] == 3
        assert report['analyses'][0]['point_count'] == 2
        assert (directory / 'profile.json').read_bytes() == source.read_bytes()
    finally:
        window.dirty = False
        if not window.active:
            window.close()

"""Import, edit, and execute the effective Shi model in the Qt workbench."""

import json
import os

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from gui_tests.test_live import wait_for_worker
from raqs_gui.jobs import read_result
from raqs_gui.window import MainWindow, ROOT


SHI_PROFILE = ROOT / 'examples/literature002/shi2021.json'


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

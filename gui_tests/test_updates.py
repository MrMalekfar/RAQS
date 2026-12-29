import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from raqs_gui import update_dialog as ui
from raqs_gui.window import MainWindow


def prepare(tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(ui, "QSettings", lambda *_: settings)
    monkeypatch.setattr(ui.updates, "supported", lambda: True)
    return MainWindow()


def wait(app, dialog):
    deadline = time.monotonic() + 5
    while dialog.task and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert dialog.task is None


def test_manual_offline_retry_and_daily_cache(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = prepare(tmp_path, monkeypatch)
    dialog = window.updates

    def offline(*args):
        raise TimeoutError()

    assert not dialog.auto.isChecked() and not dialog.preview.isChecked()
    monkeypatch.setattr(ui.updates, "discover", offline)
    dialog.check_button.click()
    wait(app, dialog)
    assert "retry" in dialog.status.text() and window.sensing_button.isEnabled()
    monkeypatch.setattr(ui.updates, "discover", lambda *_: None)
    dialog.auto.setChecked(True)
    dialog.scheduled_check()
    wait(app, dialog)
    assert "up to date" in dialog.status.text()
    dialog.scheduled_check()
    assert dialog.task is None
    dialog.preview.setChecked(True)
    assert not dialog.settings.contains("lastSuccess")
    window.close()

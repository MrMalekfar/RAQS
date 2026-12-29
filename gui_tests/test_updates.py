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


def test_install_consent_and_failure(tmp_path, monkeypatch):
    from raqs_gui.release import Release
    from types import SimpleNamespace

    app = QApplication.instance() or QApplication([])
    window = prepare(tmp_path, monkeypatch)
    dialog = window.updates
    offer = Release("1.0.0", 10, "a" * 64, "b" * 40)
    dialog.checked((offer, "<b>release notes</b>"))
    assert dialog.notes.toPlainText() == "<b>release notes</b>"
    calls = []

    def launch(*args):
        calls.append(args)
        return SimpleNamespace(poll=lambda: 1)

    monkeypatch.setattr(ui.updates, "handoff", launch)
    monkeypatch.setattr(ui.updates, "download", lambda r, d, *_: d / "RAQS-Setup.exe")
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *_: ui.QMessageBox.StandardButton.No)
    dialog.download_button.click()
    wait(app, dialog)
    assert not calls and dialog.staging is None
    monkeypatch.setattr(ui.QMessageBox, "question", lambda *_: ui.QMessageBox.StandardButton.Yes)
    for flag in ("dirty", "active", "reading"):
        setattr(window, flag, True)
        dialog.install(tmp_path / "setup")
        setattr(window, flag, False)
        assert not calls
    dialog.download_button.click()
    wait(app, dialog)
    assert len(calls) == 1
    dialog.poll_install()
    assert window.isEnabled() and dialog.installing is None and dialog.staging is None
    window.close()

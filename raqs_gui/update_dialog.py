"""Opt-in background checks and the workbench update dialog."""
from pathlib import Path
import tempfile
import threading
import time

from PySide6.QtCore import QSettings, QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
                               QPlainTextEdit, QPushButton, QVBoxLayout)

from rydberg_aoa.version import __version__
from . import updates
from .release import UpdateError


class Task(QThread):
    progress = Signal(int)

    def __init__(self, parent, operation):
        super().__init__(parent)
        self.operation = operation
        self.cancel = threading.Event()
        self.result = None
        self.error = ""

    def run(self):
        try:
            self.result = self.operation(self)
        except UpdateError as exc:
            self.error = str(exc)
        except Exception:
            self.error = "Update unavailable. Check your connection and retry."


class UpdateDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("RAQS updates")
        self.resize(500, 360)
        self.settings = QSettings("RAQS", "Updates")
        self.task = None
        self.release = None
        self.installing = None
        self.staging = None
        self.install_timer = QTimer(self)
        self.install_timer.timeout.connect(self.poll_install)
        self.preview = QCheckBox("Include preview releases")
        self.auto = QCheckBox("Check automatically once a day")
        self.preview.setChecked(self.settings.value("preview", False, type=bool))
        self.auto.setChecked(self.settings.value("daily", False, type=bool))
        self.preview.toggled.connect(self.change_channel)
        self.auto.toggled.connect(lambda value: self.settings.setValue("daily", value))
        self.status = QLabel("Choose Check now to contact GitHub Releases.")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        self.notes.setPlaceholderText("Release notes will appear here.")
        self.check_button = QPushButton("Check now")
        self.check_button.clicked.connect(self.check)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>RAQS {__version__}</b> · Windows x64 updates"))
        for widget in (self.preview, self.auto, self.status, self.notes):
            layout.addWidget(widget)
        self.buttons = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.download_button = QPushButton("Download and install…")
        self.download_button.setEnabled(False)
        self.download_button.clicked.connect(self.download)
        self.buttons.addWidget(self.download_button)
        self.buttons.addWidget(self.check_button)
        self.buttons.addWidget(self.cancel_button)
        layout.addLayout(self.buttons)
        if not updates.supported():
            self.status.setText("In-app installation requires Windows x64.")
            for widget in (self.preview, self.auto, self.check_button):
                widget.setEnabled(False)
        else:
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.scheduled_check)
            self.timer.start(3600000)
            QTimer.singleShot(1500, self.scheduled_check)

    def scheduled_check(self):
        if not self.auto.isChecked() or self.task or self.installing or self.isVisible():
            return
        try:
            age = time.time() - float(self.settings.value("lastSuccess", 0))
        except (ValueError, TypeError):
            age = -1
        if age < 0 or age >= 86400:
            self.check()

    def change_channel(self, preview):
        self.settings.setValue("preview", preview)
        self.settings.remove("lastSuccess")
        self.reset_offer()
        self.status.setText("Channel changed. Check again to see available releases.")

    def reset_offer(self):
        self.download_button.setEnabled(False)
        self.release = None
        self.notes.clear()

    def start(self, operation, done):
        self.check_button.setEnabled(False)
        self.preview.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.done_callback = done
        self.task = Task(self, operation)
        self.task.progress.connect(self.progress.setValue)
        self.task.finished.connect(self.finish)
        self.task.start()

    def finish(self):
        task, self.task = self.task, None
        self.check_button.setEnabled(True)
        self.preview.setEnabled(True)
        self.cancel_button.setEnabled(False)
        task.deleteLater()
        self.progress.hide()
        self.download_button.setEnabled(self.release is not None)
        if task.cancel.is_set() or task.error:
            self.cleanup()
        if task.cancel.is_set():
            self.status.setText("Cancelled. You can retry.")
        elif task.error:
            self.status.setText(task.error)
        else:
            self.done_callback(task.result)

    def check(self):
        if self.task or self.installing or not updates.supported():
            return
        self.reset_offer()
        self.status.setText("Checking GitHub Releases…")
        preview = self.preview.isChecked()
        self.start(lambda task: updates.discover(preview, task.cancel), self.checked)

    def checked(self, result):
        self.settings.setValue("lastSuccess", int(time.time()))
        if result is None:
            self.status.setText("RAQS is up to date for this channel.")
            return
        self.release, notes = result
        self.download_button.setEnabled(True)
        self.status.setText(f"RAQS {self.release.version} is available · "
                            f"{self.release.size / 1024**2:.1f} MiB · Verified manifest")
        self.notes.setPlainText(notes or "No release notes supplied.")
        if not self.isVisible():
            self.parent().message(f"RAQS {self.release.version} is available. See Help → Check for Updates.")

    def cleanup(self):
        if self.staging:
            self.staging.cleanup()
            self.staging = None

    def download(self):
        if self.task or self.installing or not self.release:
            return
        self.cleanup()
        try:
            self.staging = tempfile.TemporaryDirectory(prefix="raqs-update-", ignore_cleanup_errors=True)
        except OSError:
            self.status.setText("Cannot create the temporary download folder.")
            return
        directory = Path(self.staging.name)
        self.download_button.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText("Downloading and verifying the installer…")
        self.start(lambda task: updates.download(self.release, directory, task.cancel,
                                                  task.progress.emit), self.install)

    def install(self, path):
        window = self.parent()
        if window.active or window.reading or window.dirty:
            self.status.setText("Finish running work and save edits before installing. Retry when ready.")
            self.cleanup()
            return
        choice = QMessageBox.question(
            self, "Install RAQS", f"Install RAQS {self.release.version} for Windows x64?\n"
            "Setup will open. RAQS will close after a successful installation.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if choice != QMessageBox.StandardButton.Yes or window.active or window.reading or window.dirty:
            self.status.setText("Installation postponed.")
            self.cleanup()
            return
        try:
            self.installing = updates.handoff(self.release, path.parent)
        except (OSError, UpdateError):
            self.status.setText("Could not start verified Setup. Download again to retry.")
            self.cleanup()
            return
        self.status.setText("Finish the installation in Setup.")
        self.setEnabled(False)
        window.setEnabled(False)
        self.install_timer.start(500)

    def poll_install(self):
        code = self.installing.poll()
        if code is None:
            return
        self.install_timer.stop()
        self.installing = None
        self.cleanup()
        self.parent().setEnabled(True)
        self.setEnabled(True)
        if code:
            self.status.setText("Setup stopped or failed. The current version remains available.")
        else:
            self.accept()
            self.parent().close()

    def cancel(self):
        if self.task:
            self.task.cancel.set()
            self.status.setText("Cancelling…")

    def reject(self):
        if self.installing:
            return
        self.cancel()
        super().reject()


def add_update_menu(window):
    window.updates = UpdateDialog(window)
    menu = window.menuBar().addMenu("&Help")
    menu.addAction("About RAQS", lambda: QMessageBox.about(
        window, "About RAQS", f"RAQS {__version__}\nRydberg RF sensing and array research workbench"))

    def open_updates():
        dialog = window.updates
        dialog.show()
        dialog.raise_()
        if not dialog.release:
            dialog.check()

    menu.addAction("Check for Updates…", open_updates)

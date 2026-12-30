"""Check the installed GUI, bundled default profile, and isolated worker."""

from pathlib import Path
import sys
import time
import traceback


def check_install():
    from PySide6.QtCore import QLibraryInfo
    from PySide6.QtWidgets import QApplication
    from raqs_gui.window import MainWindow, ROOT
    from rydberg_aoa.version import __version__

    assert __version__ == sys.argv[2], "Installed product version mismatch"
    assert sys.flags.isolated and Path(sys.executable).resolve().parent == ROOT / "runtime"
    plugins = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath))
    assert (plugins / "platforms" / "qwindows.dll").is_file(), plugins
    app = QApplication([])
    window = MainWindow()
    window.show()
    assert not Path(window.output.text()).is_relative_to(ROOT)
    assert window.sensing_button.isEnabled(), window.notice.text()
    assert window.raw == (ROOT / "examples" / "lab006" / "experimental_near_resonant.json").read_bytes()
    window.output.setText(str(Path(sys.argv[1]) / "calculation output"))
    window.sensing_button.click()
    deadline = time.monotonic() + 180
    while (window.active or window.reading) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.02)
    if window.active:
        window.stop_run()
    assert not window.active and not window.reading, "Worker exceeded the test deadline"
    assert window.result_directory is not None, window.notice.text() + "\n" + window.log.toPlainText()
    for name in ("manifest.json", "run_report.json", "simulation_arrays.npz"):
        assert (window.result_directory / name).is_file(), name
    # Exercise both Literature schemas through the installed frontend and worker.
    # Previous releases run only their original compatibility cases.
    cases = [("literature002/shi2021.json", "spectrum"),
             ("literature003/su2025_main_peak.json", "diagnostics")]
    if "--candidate" in sys.argv[3:]:
        cases.append(("literature004/jing2020_resonant_lo.json", "jing"))
    for template, mode in cases:
        index = window.template_choice.findData(template)
        assert index >= 0, template
        window.template_choice.setCurrentIndex(index)
        window.new_profile()
        assert window.profile.mode == "literature", window.notice.text()
        window.output.setText(str(Path(sys.argv[1]) / mode))
        button = window.diagnostic_button if mode == "diagnostics" else window.sensing_button
        assert button.isEnabled(), window.notice.text()
        previous = window.result_directory
        button.click()
        deadline = time.monotonic() + 180
        while (window.active or window.reading) and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(.02)
        if window.active:
            window.stop_run()
        assert not window.active and not window.reading, "Literature worker exceeded the test deadline"
        assert window.result_directory is not None and window.result_directory != previous, window.notice.text()
        assert (window.result_directory / "manifest.json").is_file()
        if mode == "jing":
            from rydberg_aoa.simulation.literature_comparison import compare_reference_data

            profile = ROOT / "examples" / template
            assert (window.result_directory / "profile.json").read_bytes() == profile.read_bytes()
            comparison = compare_reference_data(window.result_directory, profile.parent / "reference.json",
                                                benchmark_path=profile.parent / "benchmark.json")
            assert comparison["comparison_kind"] == "theoretical_reference"
            assert comparison["numerical_evidence"]["stationary_states_certified"] == 18
            assert comparison["comparison"]["passes"] and comparison["comparison"]["accepted"] == [True] * 18
    window.close()


if __name__ == "__main__":
    log = Path(sys.argv[1]) / "smoke.log"
    try:
        check_install()
    except Exception:
        log.write_text(traceback.format_exc(), encoding="utf-8")
        raise
    message = "Installed RAQS GUI, sensing worker and Literature schemas passed.\n"
    if "--candidate" in sys.argv[3:]:
        message += "Installed Jing pinned theoretical benchmark passed all 18 points.\n"
    log.write_text(message, encoding="utf-8")

"""Reopen the previous release's saved research with an installed runtime."""
from pathlib import Path
import sys

from raqs_gui.jobs import load_snapshot, read_result
from rydberg_aoa.version import __version__


def verify_documents(root):
    if not sys.flags.isolated:
        raise RuntimeError("Run using the installed isolated interpreter")
    for folder in ("calculation output", "spectrum", "diagnostics"):
        manifests = list((root / folder).rglob("manifest.json"))
        if len(manifests) != 1:
            raise RuntimeError(f"Expected a saved run in {folder}")
        directory = manifests[0].parent
        read_result(directory)
        load_snapshot((directory / "profile.json").read_bytes())
        print(f"RAQS {__version__} reopened {folder}")


if __name__ == "__main__":
    verify_documents(Path(sys.argv[1]))

"""Render the reviewed guide only. Do not copy the repository into Pages."""
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/MrMalekfar/RAQS"


def build(destination):
    version = runpy.run_path(str(ROOT / "rydberg_aoa/version.py"))["__version__"]
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[a-zA-Z0-9.-]+)?", version):
        raise ValueError("Invalid documentation version")
    tag = "v" + version
    guide = (ROOT / "docs/handbook.html").read_text(encoding="utf-8")
    page = guide.replace("@VERSION@", version).replace("@TREE@", f"{REPO}/blob/{tag}")
    page = page.replace("@REPO@", REPO)
    (destination / tag).mkdir(parents=True, exist_ok=True)
    (destination / tag / "index.html").write_text(page, encoding="utf-8")
    (destination / "index.html").write_text(page, encoding="utf-8")
    return tag


if __name__ == "__main__":
    print(build(ROOT / "outputs/pages"))

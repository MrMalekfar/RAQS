import re

from scripts.build_pages import build, REPO, ROOT
from rydberg_aoa.version import __version__


def test_handbook(tmp_path):
    tag = build(tmp_path)
    assert tag == "v" + __version__
    page = (tmp_path / tag / "index.html").read_text(encoding="utf-8")
    assert page == (tmp_path / "index.html").read_text(encoding="utf-8")
    assert {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()} == {
        "index.html", f"{tag}/index.html"}
    for href in re.findall('href="([^"]+)"', page):
        if href.startswith("#"):
            assert f'id="{href[1:]}"' in page
        elif href.startswith(f"{REPO}/blob/{tag}/"):
            assert (ROOT / href.split(f"/blob/{tag}/")[1]).is_file()
        else:
            assert href.startswith(REPO + "/releases") and "@" not in href

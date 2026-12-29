from threading import Event
import json

import pytest

from raqs_gui import updates as u
from raqs_gui.release import Release


def listing(version):
    return {"draft": False, "tag_name": "v" + version, "prerelease": "-" in version}


def test_select():
    entries = [listing("0.3.0"), listing("0.1.0"), listing("0.4.0-rc.2")]
    assert u.select(entries, False, "0.3.0") is None
    assert u.select(entries, True, "0.3.0")[1] == "0.4.0-rc.2"
    assert u.select(entries, True, "0.4.0") is None
    assert u.select(entries, False, "0.2.0")[1] == "0.3.0"
    assert u.select([dict(listing("1.0.0"), draft=True), listing("bad")], True) is None


def test_discovery(monkeypatch):
    release = Release("1.0.0", 10, "a" * 64, "b" * 40)
    assets = [{"name": name, "browser_download_url": release.url(name), "state": "uploaded",
               "size": 10, "digest": "sha256:" + release.sha256}
              for name in (u.SETUP, u.MANIFEST, u.BUNDLE)]
    item = dict(listing(release.version), assets=assets, body="Notes")
    monkeypatch.setattr(u, "chunks", lambda url, *_: [json.dumps([item]).encode()])
    monkeypatch.setattr(u, "verified_release", lambda *_: release)
    assert u.discover(False, Event()) == (release, "Notes")
    assets[0]["size"] += 1
    with pytest.raises(u.UpdateError, match="differs"):
        u.discover(False, Event())
    assets[0]["browser_download_url"] = "https://example.invalid/RAQS-Setup.exe"
    with pytest.raises(u.UpdateError, match="identity"):
        u.discover(False, Event())
    assets.clear()
    with pytest.raises(u.UpdateError, match="Missing"):
        u.discover(False, Event())

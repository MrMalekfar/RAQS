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


def test_redirect_allowlist():
    request = u.Request("https://github.com/MrMalekfar/RAQS/releases/download/v1.0.0/RAQS-Setup.exe")
    for url in ("http://objects.githubusercontent.com/x", "https://example.invalid/x",
                "https://objects.githubusercontent.com@example.invalid/x"):
        with pytest.raises(u.UpdateError):
            u.AssetRedirect().redirect_request(request, None, 302, "", {}, url)


def test_download_and_recheck(tmp_path, monkeypatch):
    data = b"setup"
    release = Release("1.0.0", len(data), u.hashlib.sha256(data).hexdigest(), "b" * 40)
    cancel = Event()
    progress = []
    for parts in ([data[:2]], [b"wrong"], [data, data]):
        monkeypatch.setattr(u, "chunks", lambda *a, **k: iter(parts))
        with pytest.raises(u.UpdateError):
            u.download(release, tmp_path, cancel, progress.append)
        assert not list(tmp_path.iterdir())
    monkeypatch.setattr(u, "chunks", lambda *a, **k: iter([data]))
    cancel.set()
    with pytest.raises(u.Cancelled):
        u.download(release, tmp_path, cancel, progress.append)
    assert not list(tmp_path.iterdir())
    cancel.clear()
    target = u.download(release, tmp_path, cancel, progress.append)
    assert progress[-1] == 100
    monkeypatch.setattr(u, "supported", lambda: True)
    monkeypatch.setattr(u.subprocess, "Popen", lambda cmd, cwd: cmd)
    assert u.handoff(release, tmp_path) == [str(target), "/NORESTART"]
    target.write_bytes(b"other")
    with pytest.raises(u.UpdateError, match="changed"):
        u.handoff(release, tmp_path)


def test_interrupted_network_cleanup(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        yield b"de"
        raise TimeoutError()
    monkeypatch.setattr(u, "chunks", broken)
    with pytest.raises(TimeoutError):
        u.download(Release("1.0.0", 10, "a" * 64, "b" * 40), tmp_path, Event(), lambda _: None)
    assert not list(tmp_path.iterdir())

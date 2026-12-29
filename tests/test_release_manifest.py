import json
import subprocess

import pytest

from raqs_gui import release as r


def test_precedence():
    versions = ["0.3.0-1", "0.3.0-alpha", "0.3.0-alpha.2", "0.3.0-alpha.10",
                "0.3.0-beta", "0.3.0", "0.10.0", "1.0.0"]
    assert sorted(reversed(versions), key=r.version_key) == versions
    for invalid in ("v1.0.0", "01.2.3", "1.2.3-01", "1.2.3-", "1.2.3-a..b", "1.0.0+x", "../"):
        with pytest.raises(r.UpdateError):
            r.version_key(invalid)


def test_manifest_round_trip(tmp_path, monkeypatch):
    (tmp_path / r.SETUP).write_bytes(b"fixture")
    with pytest.raises(r.UpdateError):
        r.create_manifest(tmp_path, "v9.9.9", "a" * 40)
    expected = r.create_manifest(tmp_path, "v" + r.__version__, "a" * 40)
    data = (tmp_path / r.MANIFEST).read_bytes()
    calls = []

    def verify(args, **kwargs):
        calls.append(args)
        assert kwargs["check"] and kwargs["timeout"] > 0
        assert "--offline" in args and r.signer(expected.version) in args and r.ISSUER in args

    monkeypatch.setattr(subprocess, "run", verify)
    assert r.verified_release(expected.version, data, b"test") == expected
    assert len(calls) == 1
    for key, value in (("schema", True), ("version", "0.1.0"), ("channel", "preview"),
                       ("platform", "linux"), ("asset", "../file"), ("repository", "other"),
                       ("size", True), ("size", 0), ("extra", []), ("sha256", "bad"), ("commit", None)):
        with pytest.raises(r.UpdateError):
            changed = json.dumps({**json.loads(data), key: value}).encode()
            r.verified_release(expected.version, changed, b"test")


def test_invalid_signature_stops_processing(monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "sigstore")
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(r.UpdateError, match="signature"):
        r.verified_release("1.0.0", b"invalid", b"bad")

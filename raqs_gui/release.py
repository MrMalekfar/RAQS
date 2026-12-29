"""RAQS release contract. No Qt or network initialization at import."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from rydberg_aoa.version import __version__

REPO = "MrMalekfar/RAQS"
SITE = f"https://github.com/{REPO}"
SETUP = "RAQS-Setup.exe"
MANIFEST = "update.json"
BUNDLE = "update.sigstore.json"
MAX_SIZE = 1024 ** 3
ISSUER = "https://token.actions.githubusercontent.com"


class UpdateError(ValueError):
    """Update refused before installation."""


def version_key(version):
    """SemVer precedence for RAQS tags, which exclude build metadata."""
    number = r"(0|[1-9][0-9]*)"
    pattern = rf"{number}\.{number}\.{number}(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    match = re.fullmatch(pattern, version) if isinstance(version, str) and len(version) <= 128 else None
    if not match:
        raise UpdateError("Invalid RAQS version.")
    major, minor, patch, suffix = match.groups()
    parts = []
    for part in suffix.split(".") if suffix else ():
        if part.isdigit() and part.startswith("0") and len(part) > 1:
            raise UpdateError("Invalid numeric prerelease identifier.")
        parts.append((0, int(part)) if part.isdigit() else (1, part))
    return int(major), int(minor), int(patch), suffix is None, tuple(parts)


def channel(version):
    return "stable" if version_key(version)[3] else "preview"


def signer(version):
    version_key(version)
    return f"{SITE}/.github/workflows/windows-installer.yml@refs/tags/v{version}"


@dataclass(frozen=True)
class Release:
    version: str
    size: int
    sha256: str
    commit: str

    def __post_init__(self):
        version_key(self.version)
        if type(self.size) is not int or not 0 < self.size <= MAX_SIZE:
            raise UpdateError("Invalid installer size.")
        for value, length in ((self.sha256, 64), (self.commit, 40)):
            if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
                raise UpdateError("Invalid release digest or commit.")

    def url(self, filename):
        return f"{SITE}/releases/download/v{self.version}/{filename}"

    def manifest(self):
        return {"schema": 1, "repository": REPO, "version": self.version,
                "channel": channel(self.version), "commit": self.commit,
                "platform": "windows-x64", "asset": SETUP, "size": self.size,
                "sha256": self.sha256}


def create_manifest(directory, tag, commit):
    if tag != f"v{__version__}":
        raise UpdateError("Release tag differs from the product version.")
    path = directory / SETUP
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    release = Release(__version__, path.stat().st_size, digest, commit)
    (directory / MANIFEST).write_text(json.dumps(release.manifest(), indent=2) + "\n", encoding="utf-8")
    return release


def verify_signature(version, data, bundle):
    """Use only the packaged verifier and public Sigstore production trust roots."""
    with tempfile.TemporaryDirectory(prefix="raqs-signature-") as tmp:
        path = Path(tmp)
        (path / MANIFEST).write_bytes(data)
        (path / BUNDLE).write_bytes(bundle)
        try:
            subprocess.run(
                [sys.executable, "-I", "-m", "sigstore", "verify", "identity",
                 "--offline", "--cert-identity", signer(version),
                 "--cert-oidc-issuer", ISSUER, "--bundle", BUNDLE, MANIFEST],
                cwd=tmp, check=True, timeout=30, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise UpdateError("Cannot verify the release signature. Check your installation and retry.") from exc


def verified_release(version, data, bundle):
    verify_signature(version, data, bundle)
    try:
        obj = json.loads(data)
        release = Release(version, obj["size"], obj["sha256"], obj["commit"])
        if type(obj["schema"]) is not int or obj != release.manifest():
            raise UpdateError("Release identity, version or platform mismatch.")
        return release
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeError) as exc:
        raise UpdateError("Malformed release manifest.") from exc


if __name__ == "__main__":
    import os
    target = Path.cwd()
    result = create_manifest(target, os.environ["GITHUB_REF_NAME"], os.environ["GITHUB_SHA"])
    print(signer(result.version))

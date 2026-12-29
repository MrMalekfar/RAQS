"""Network operations for the optional Windows update channel."""
import hashlib
import json
import subprocess
import platform
import sys
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .release import (BUNDLE, MANIFEST, REPO, SETUP, SITE, UpdateError, channel,
                      verified_release, version_key)
from rydberg_aoa.version import __version__

API = f"https://api.github.com/repos/{REPO}/releases?per_page=100"
CDNS = {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}


def supported():
    return sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64") and sys.maxsize > 2**32


class Cancelled(UpdateError):
    pass


class AssetRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        if req.full_url == API or dest.scheme != "https" or dest.netloc not in CDNS:
            raise UpdateError("Unexpected release redirect.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def chunks(url, limit, cancel, timeout=30):
    deadline = time.monotonic() + timeout
    if cancel.is_set():
        raise Cancelled("Cancelled.")
    request = Request(url, headers={"User-Agent": f"RAQS/{__version__}"})
    with build_opener(AssetRedirect()).open(request, timeout=10) as response:
        if response.status != 200 or int(response.headers.get("Content-Length", 0)) > limit:
            raise UpdateError("Invalid response or oversized release file.")
        count = 0
        while True:
            if cancel.is_set():
                raise Cancelled("Cancelled.")
            if time.monotonic() > deadline:
                raise UpdateError("Update request timed out.")
            data = response.read1(128 * 1024)
            if not data:
                return
            count += len(data)
            if count > limit:
                raise UpdateError("Release file exceeds its limit.")
            yield data


def select(releases, preview, current=__version__):
    if not isinstance(releases, list):
        raise UpdateError("Invalid GitHub response.")
    candidates = []
    for item in releases:
        tag = item.get("tag_name", "")
        if item.get("draft") is not False or not isinstance(tag, str) or not tag.startswith("v"):
            continue
        version = tag[1:]
        try:
            key = version_key(version)
        except UpdateError:
            continue
        pre = channel(version) == "preview"
        if item.get("prerelease") is not pre or (pre and not preview):
            continue
        if key > version_key(current):
            candidates.append((key, version, item))
    return max(candidates, key=lambda row: row[0], default=None)


def discover(preview, cancel):
    listing = json.loads(b"".join(chunks(API, 8 * 1024**2, cancel)))
    candidate = select(listing, preview)
    if not candidate:
        return None
    _, version, item = candidate
    base = f"{SITE}/releases/download/v{version}/"
    assets = {}
    for asset in item["assets"]:
        name = asset["name"]
        if name in (SETUP, MANIFEST, BUNDLE):
            if (name in assets or asset["browser_download_url"] != base + name
                    or asset["state"] != "uploaded"):
                raise UpdateError("Unexpected release asset identity.")
            assets[name] = asset
    if len(assets) != 3:
        raise UpdateError("Missing signed release files. Retry after publication completes.")
    data = b"".join(chunks(base + MANIFEST, 8192, cancel))
    bundle = b"".join(chunks(base + BUNDLE, 512 * 1024, cancel))
    release = verified_release(version, data, bundle)
    if (assets[SETUP]["size"] != release.size
            or assets[SETUP]["digest"] != "sha256:" + release.sha256):
        raise UpdateError("GitHub asset differs from the signed manifest.")
    return release, (item.get("body") or "")[:12000]


def download(release, directory, cancel, progress):
    """Only expose the final name after complete validation in a private directory."""
    partial = directory / "installer.part"
    target = directory / SETUP
    digest = hashlib.sha256()
    count = 0
    try:
        with partial.open("xb") as stream:
            for data in chunks(release.url(SETUP), release.size, cancel, timeout=900):
                count += len(data)
                stream.write(data)
                digest.update(data)
                progress(count * 100 // release.size)
        if cancel.is_set():
            raise Cancelled("Download cancelled.")
        if count != release.size or digest.hexdigest() != release.sha256:
            raise UpdateError("Installer size or checksum mismatch. Retry the download.")
        partial.replace(target)
        return target
    finally:
        partial.unlink(missing_ok=True)


def handoff(release, directory):
    """Recheck the file after the user prompt, immediately before starting Setup."""
    path = directory / SETUP
    if not supported() or version_key(release.version) <= version_key(__version__):
        raise UpdateError("Unsupported platform or version.")
    with path.open("rb") as stream:
        if (path.is_symlink() or path.stat().st_size != release.size
                or hashlib.file_digest(stream, "sha256").hexdigest() != release.sha256):
            raise UpdateError("Staged installer changed. Download it again.")
        return subprocess.Popen([str(path), "/NORESTART"], cwd=directory)

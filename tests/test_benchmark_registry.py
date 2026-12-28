import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_registry_public_assets_and_hashes():
    registry = json.loads((ROOT / "docs/benchmark-registry.json").read_text(encoding="utf-8"))
    assert registry["schema_version"] == 1
    for benchmark in registry["benchmarks"]:
        manifest = ROOT / benchmark["source_manifest"]
        assert manifest.is_file()
        if "source_manifest_sha256" in benchmark:
            assert digest(manifest) == benchmark["source_manifest_sha256"]
        for asset in benchmark["profiles"] + ([benchmark["reference_data"]] if "reference_data" in benchmark else []):
            assert digest(ROOT / asset["path"]) == asset["sha256"]
        for source in benchmark["verification"]:
            assert (ROOT / source).is_file()
        assert benchmark["observable_units"] and benchmark["reference_method"] and benchmark["acceptance"]


def test_su_original_line_endings_preserve_provenance():
    folder = ROOT / "examples/literature003"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["profiles"]:
        raw = (folder / entry["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest() == entry["original_crlf_sha256"]

import csv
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


def test_benchmark_comparison_metadata():
    registry = json.loads((ROOT / "docs/benchmark-registry.json").read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in registry["benchmarks"]}
    shi = by_id["shi2021"]["comparison"]
    assert shi["source_kind"] == "theory" and shi["method"] == "compare_shi2021"
    assert shi["observables"]["poles_rad_per_us"]["units"] == "rad/us"
    su = by_id["su2025"]
    meta = su["comparison"]
    assert meta["source_kind"] == "digitized" and meta["alignment"] == "exact"
    assert meta["profile"] in {p["path"] for p in su["profiles"]}
    doc = json.loads((ROOT / meta["profile"]).read_text(encoding="utf-8"))
    scan = next(a for a in doc["analyses"] if a["name"] == meta["analysis"])
    with (ROOT / su["reference_data"]["path"]).open(encoding="utf-8", newline="") as stream:
        rows = {float(r[meta["axis_column"]]): r for r in csv.DictReader(stream)}
    amp = meta["observables"]["relative_peak_height"]
    assert amp["normalization"]["angle_deg"] == scan["angles_deg"][0]
    assert float(rows[scan["angles_deg"][0]][amp["column"]]) * amp["scale"] == 1.
    for field in meta["observables"].values():
        for angle in scan["angles_deg"]:
            assert float(rows[angle][field["bound_column"]]) * field["scale"] > 0.
            assert float(rows[angle][field["column"]]) * field["scale"] > 0.


def test_su_original_line_endings_preserve_provenance():
    folder = ROOT / "examples/literature003"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["profiles"]:
        raw = (folder / entry["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        assert hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest() == entry["original_crlf_sha256"]

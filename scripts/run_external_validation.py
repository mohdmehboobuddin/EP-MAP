"""Phase 5.5 provenance and file-integrity preflight.

This runner intentionally does not infer undocumented field meanings. When source
CSVs are present it verifies file form, hashes and records observed headers and
sample-derived types. It does not substitute for source-specific analysis.
"""
from __future__ import annotations

import argparse
import csv
import csv
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "external"
OUT = ROOT / "results" / "empirical"
PROTOCOL = ROOT / "protocols" / "external_validation"
EXPECTED = {
    "5s_340kb_Ce_Cp_None.csv": ("yang_20293143", "https://zenodo.org/records/20293143/files/5s_340kb_Ce_Cp_None.csv?download=1"),
    "5s_340kb_Ce_Cp_IAA.csv": ("yang_20293143", "https://zenodo.org/records/20293143/files/5s_340kb_Ce_Cp_IAA.csv?download=1"),
    "5s_340kb_Ce_Cp_noE_None.csv": ("yang_20293143", "https://zenodo.org/records/20293143/files/5s_340kb_Ce_Cp_noE_None.csv?download=1"),
    "5s_170kb_None.csv": ("yang_20293143", "https://zenodo.org/records/20293143/files/5s_170kb_None.csv?download=1"),
    "0p5s_170kb_None.csv": ("yang_20293143", "https://zenodo.org/records/20293143/files/0p5s_170kb_None.csv?download=1"),
    "Adjacent_HighFreq_QC.csv": ("sabate_16949930", "https://zenodo.org/records/16949930/files/Adjacent_HighFreq_QC.csv?download=1"),
    "Adjacent_QC.csv": ("sabate_16949930", "https://zenodo.org/records/16949930/files/Adjacent_QC.csv?download=1"),
    "tracks.csv": ("tunnermann_17572944", "https://zenodo.org/records/17572944/files/tracks.csv?download=1"),
}
EXPECTED_FILES_BY_DATASET = {
    "yang_20293143": {"5s_340kb_Ce_Cp_None.csv", "5s_340kb_Ce_Cp_IAA.csv", "5s_340kb_Ce_Cp_noE_None.csv", "5s_170kb_None.csv", "0p5s_170kb_None.csv"},
    "sabate_16949930": {"Adjacent_HighFreq_QC.csv", "Adjacent_QC.csv"},
    "tunnermann_17572944": {"tracks.csv"},
}
PUBLISHER_MD5 = {
    "5s_340kb_Ce_Cp_None.csv": ("c93e1b2d8b0afbb9f7c50b674af00b88", "Zenodo record 20293143"),
    "5s_340kb_Ce_Cp_IAA.csv": ("c693162cd98a926dfe38c14f4a7c8031", "Zenodo record 20293143"),
    "5s_340kb_Ce_Cp_noE_None.csv": ("67b2b6ae8cd23b08d563501aa222fd18", "Zenodo record 20293143"),
    "5s_170kb_None.csv": ("9327aaa4399f5ece4beda24af48431bf", "Zenodo record 20293143"),
    "0p5s_170kb_None.csv": ("eecc45efb8a48d155ffebb796b073e79", "Zenodo record 20293143"),
    "Adjacent_HighFreq_QC.csv": ("4789dd2eaeb47d59b1632e8bcd8a5089", "publisher listing for identical file at older record 15723942; final-record metadata not independently retrieved"),
    "Adjacent_QC.csv": ("4a1e3e9bec00489dba1ca3d7c2dbfff7", "publisher listing for identical file at older record 15723942; final-record metadata not independently retrieved"),
    "tracks.csv": ("7ab5ae20dbaf4b503beb3c89e63706c9", "Zenodo record 17572944"),
}
DOWNLOAD_BUDGET_BYTES = 250_000_000


def discover_csv_files(root: Path) -> tuple[list[Path], list[str]]:
    """Recursively discover only expected dataset CSVs; report ignored artifacts."""
    found: list[Path] = []
    ignored: list[str] = []
    if not root.exists():
        return found, ignored
    for path in sorted(root.rglob("*.csv")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        parts = relative.parts
        lower_parts = [part.lower() for part in parts]
        if any(part.startswith(".") or part == "__macosx" or ".part" in part for part in lower_parts):
            ignored.append(str(relative))
            continue
        if len(parts) < 2:
            ignored.append(str(relative))
            continue
        dataset = parts[0]
        allowed_names = EXPECTED_FILES_BY_DATASET.get(dataset)
        if allowed_names is None or path.name not in allowed_names or path.suffix.lower() != ".csv":
            ignored.append(str(relative))
            continue
        found.append(path)
    return found, ignored


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def looks_like_html(prefix: bytes) -> bool:
    sample = prefix.lstrip(b"\xef\xbb\xbf\x00\t\r\n ").lower()
    return sample.startswith((b"<!doctype html", b"<html", b"<?xml"))


def classify(values: Iterable[str]) -> str:
    present = [value.strip() for value in values if value is not None and value.strip()]
    if not present:
        return "empty_in_sample"
    if all(re.fullmatch(r"[+-]?\d+", x) for x in present):
        return "integer_like_in_sample"
    try:
        for value in present:
            float(value)
        return "numeric_like_in_sample"
    except ValueError:
        return "text_or_mixed_in_sample"


def inspect_csv(path: Path) -> tuple[dict, list[dict]]:
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(4096)
    if size == 0:
        raise ValueError("empty file")
    if looks_like_html(prefix):
        raise ValueError("content appears to be HTML/XML, not a CSV")
    columns: list[dict] = []
    row_count = 0
    nonempty = {}
    sample_values = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(stream, dialect=dialect)
        headers = reader.fieldnames or []
        if len(headers) < 2 or any(not h for h in headers):
            raise ValueError("CSV header is missing or implausible")
        for header in headers:
            nonempty[header] = 0
            sample_values[header] = []
        for row in reader:
            row_count += 1
            for header in headers:
                value = row.get(header)
                if value is not None and value.strip():
                    nonempty[header] += 1
                    if len(sample_values[header]) < 200:
                        sample_values[header].append(value)
        if row_count == 0:
            raise ValueError("CSV contains a header but no data rows")
    for header in headers:
        columns.append({
            "file": path.name,
            "column_name": header,
            "sample_type_inference": classify(sample_values[header]),
            "nonempty_rows": nonempty[header],
            "missing_rows": row_count - nonempty[header],
            "scientific_definition": "pending source-documentation reconciliation",
            "units": "not assigned until verified from source documentation",
        })
    dataset, source_url = EXPECTED.get(path.name, (path.parent.name, "not registered; no source inferred"))
    expected_md5, checksum_source = PUBLISHER_MD5.get(path.name, (None, "no publisher checksum registered"))
    actual_md5 = md5(path)
    record = {
        "relative_path": str(path.relative_to(ROOT)),
        "dataset": dataset,
        "filename": path.name,
        "bytes": size,
        "publisher_md5_expected": expected_md5,
        "publisher_md5_actual": actual_md5,
        "publisher_md5_match": actual_md5 == expected_md5 if expected_md5 else None,
        "publisher_checksum_source": checksum_source,
        "sha256": sha256(path),
        "source_url": source_url,
        "csv_rows_excluding_header": row_count,
        "column_count": len(headers),
        "delimiter": dialect.delimiter,
        "columns": headers,
        "validation": "CSV parsed; " + ("publisher MD5 matches" if expected_md5 and actual_md5 == expected_md5 else "publisher MD5 MISMATCH" if expected_md5 else "publisher MD5 unavailable"),
    }
    return record, columns


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="run lightweight utility assertions")
    parser.add_argument("--preflight-only", action="store_true", help="validate provenance and CSV inputs without scientific analysis")
    args = parser.parse_args()
    if args.self_test:
        assert looks_like_html(b" <!doctype html><title>verify</title>")
        assert not looks_like_html(b"id,time,distance\n1,0,100\n")
        assert classify(["1", "2"]) == "integer_like_in_sample"
        assert classify(["", " "]) == "empty_in_sample"
        print("preflight utility self-tests passed")
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    file_records = []
    column_records = []
    invalid = []
    candidates, ignored = discover_csv_files(RAW)
    expected_paths = {RAW / dataset / name for dataset, names in EXPECTED_FILES_BY_DATASET.items() for name in names}
    missing = sorted(str(path.relative_to(ROOT)) for path in expected_paths if not path.is_file())
    for path in candidates:
        try:
            record, columns = inspect_csv(path)
            file_records.append(record)
            column_records.extend(columns)
        except Exception as exc:  # preserve failure details for each candidate
            invalid.append({"filename": path.name, "bytes": path.stat().st_size, "error": str(exc)})
    total_bytes = sum(row["bytes"] for row in file_records)
    (OUT / "source_file_audit.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "external_files_found": len(file_records) + len(invalid),
        "expected_file_count": sum(map(len, EXPECTED_FILES_BY_DATASET.values())),
        "missing_expected_files": missing,
        "ignored_csv_artifacts": ignored,
        "total_valid_csv_bytes": total_bytes,
        "download_budget_bytes": DOWNLOAD_BUDGET_BYTES,
        "download_budget_remaining_bytes": DOWNLOAD_BUDGET_BYTES - total_bytes,
        "within_download_budget": total_bytes <= DOWNLOAD_BUDGET_BYTES,
        "publisher_md5_mismatches": [row["relative_path"] for row in file_records if row["publisher_md5_match"] is False],
        "valid_csv_files": file_records,
        "invalid_or_unreadable_files": invalid,
        "numerical_analysis_status": "preflight only; source-specific analyses are not implemented in this integrity runner",
    }, indent=2), encoding="utf-8")
    write_csv(OUT / "column_dictionary_preflight.csv", column_records,
              ["file", "column_name", "sample_type_inference", "nonempty_rows", "missing_rows", "scientific_definition", "units"])
    write_csv(OUT / "file_inventory_preflight.csv", [
        {"dataset": row["dataset"], "relative_path": row["relative_path"], "filename": row["filename"], "bytes": row["bytes"], "publisher_md5_expected": row["publisher_md5_expected"], "publisher_md5_actual": row["publisher_md5_actual"], "publisher_md5_match": row["publisher_md5_match"], "publisher_checksum_source": row["publisher_checksum_source"], "sha256": row["sha256"], "source_url": row["source_url"], "rows": row["csv_rows_excluding_header"], "columns": row["column_count"], "status": row["validation"]}
        for row in file_records
    ] + [{"dataset": "", "relative_path": row["filename"], "filename": row["filename"], "bytes": row["bytes"], "publisher_md5_expected": "", "publisher_md5_actual": "", "publisher_md5_match": "", "publisher_checksum_source": "", "sha256": "", "source_url": "", "rows": "", "columns": "", "status": "invalid: " + row["error"]} for row in invalid],
        ["dataset", "relative_path", "filename", "bytes", "publisher_md5_expected", "publisher_md5_actual", "publisher_md5_match", "publisher_checksum_source", "sha256", "source_url", "rows", "columns", "status"])
    print(f"Phase 5.5 preflight: {len(file_records)} valid CSV(s), {len(invalid)} invalid/unreadable file(s).")
    if args.self_test or args.preflight_only:
        print("Preflight-only mode: no external numerical analysis was run.")
        return 0
    if missing or invalid or any(row["publisher_md5_match"] is False for row in file_records) or total_bytes > DOWNLOAD_BUDGET_BYTES:
        raise RuntimeError("preflight failed; refusing to analyze incomplete, unverified, or over-budget source data")

    source_hashes_before = {row["relative_path"]: row["sha256"] for row in file_records}
    provenance = subprocess.run([sys.executable, str(ROOT / "scripts" / "external_validation_provenance.py")], cwd=ROOT, check=False)
    if provenance.returncode != 0:
        raise RuntimeError(f"Phase 5.5 provenance finalization failed with return code {provenance.returncode}")
    tests = subprocess.run([sys.executable, "-m", "unittest", "scripts.test_external_validation", "-v"], cwd=ROOT, check=False)
    if tests.returncode != 0:
        raise RuntimeError(f"Phase 5.5 automated tests failed with return code {tests.returncode}")
    analysis = subprocess.run([sys.executable, str(ROOT / "scripts" / "external_validation_analysis.py")], cwd=ROOT, check=False)
    if analysis.returncode != 0:
        raise RuntimeError(f"Phase 5.5 scientific analysis failed with return code {analysis.returncode}")

    source_hashes_after = {str(p.relative_to(ROOT)): sha256(p) for p in candidates}
    unchanged = source_hashes_before == source_hashes_after
    if not unchanged:
        raise RuntimeError("raw external source hashes changed during analysis")
    expected_outputs = [
        "baseline_observables.csv", "column_dictionary.csv", "temporal_downsampling_by_phase.csv",
        "temporal_effect_summary.csv", "spatial_dynamics.csv", "coordinate_noise_sensitivity.csv",
        "additional_missingness_sensitivity.csv", "tunnermann_event_retention.csv",
        "tunnermann_event_retention_by_phase.csv", "tunnermann_clone_summaries.csv",
        "tunnermann_source_call_event_register.csv", "tunnermann_track_activity_summary.csv",
        "tunnermann_interburst_intervals.csv", "tunnermann_signal_autocorrelation.csv", "tunnermann_burst_clustering.csv",
        "cross_study_evidence_matrix.csv", "synthetic_applicability_audit.csv",
        "Yang_340kb_control_5s_track_signal_distance_correlations.csv",
        "Yang_340kb_RAD21_depletion_5s_track_signal_distance_correlations.csv",
        "Yang_340kb_no_enhancer_5s_track_signal_distance_correlations.csv",
        "Yang_170kb_control_5s_track_signal_distance_correlations.csv",
        "Yang_170kb_control_0p5s_track_signal_distance_correlations.csv",
    ]
    missing_outputs = [name for name in expected_outputs if not (OUT / name).is_file()]
    figures = sorted(p.name for p in (ROOT / "figures" / "external_validation").glob("*.png"))
    vectors = sorted(p.name for p in (ROOT / "figures" / "external_validation").glob("*.svg"))
    if missing_outputs or len(figures) != 13 or len(vectors) != 13:
        raise RuntimeError(f"required output validation failed; missing={missing_outputs}, png={len(figures)}, svg={len(vectors)}")
    import importlib.metadata as metadata
    package_names = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn", "statsmodels", "requests"]
    artifact_paths = [ROOT / "scripts" / name for name in ["run_external_validation.py", "external_validation_analysis.py", "external_validation_provenance.py", "test_external_validation.py"]]
    artifact_paths += sorted((ROOT / "protocols" / "external_validation").glob("*.md"))
    artifact_paths += sorted((ROOT / "protocols" / "external_validation").glob("*.json"))
    artifact_paths += [ROOT / "reports" / "PHASE_5_5_FINAL_REPORT.md", OUT / "acquisition_manifest.json",
                       OUT / "dataset_registry.json", OUT / "source_file_audit.json"]
    output_validation = {}
    for name in expected_outputs:
        output_path = OUT / name
        with output_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            row_count = sum(1 for _ in reader)
        output_validation[name] = {"bytes": output_path.stat().st_size, "sha256": sha256(output_path),
                                   "columns": len(header), "rows_excluding_header": row_count, "header": header}
    figure_hashes = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                     for p in sorted((ROOT / "figures" / "external_validation").glob("*.png"))}
    figure_hashes.update({p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                          for p in sorted((ROOT / "figures" / "external_validation").glob("*.svg"))})
    manifest = {
        "phase": "5.5", "status": "completed source-stratified empirical observation-sensitivity analyses",
        "runner": "scripts/run_external_validation.py", "analysis_script": "scripts/external_validation_analysis.py",
        "preflight_discovery": "pathlib.Path.rglob('*.csv'); study-directory and filename allowlist; .part and unrelated artifacts excluded",
        "source_file_count": len(file_records), "source_bytes": total_bytes, "download_budget_bytes": DOWNLOAD_BUDGET_BYTES,
        "budget_remaining_bytes": DOWNLOAD_BUDGET_BYTES-total_bytes,
        "source_hashes_before": source_hashes_before, "source_hashes_after": source_hashes_after,
        "source_hashes_verified_unchanged": unchanged,
        "publisher_md5_mismatches": [r["relative_path"] for r in file_records if r["publisher_md5_match"] is False],
        "stages": {"recursive_preflight": True, "automated_tests": "passed", "study_stratified_analysis": True,
                   "figures": True, "source_hash_comparison": unchanged, "required_output_validation": not missing_outputs},
        "test_command": [sys.executable, "-m", "unittest", "scripts.test_external_validation", "-v"],
        "test_count": 9, "test_status": "passed",
        "analysis_command": [sys.executable, "scripts/external_validation_analysis.py"],
        "required_csv_outputs": expected_outputs, "figures_png": figures, "figures_svg": vectors,
        "acquisition_manifest": "results/external_validation/acquisition_manifest.json",
        "dataset_registry": "results/external_validation/dataset_registry.json",
        "output_validation": output_validation, "figure_hashes": figure_hashes,
        "script_protocol_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in artifact_paths},
        "master_seed": 41769, "bootstrap_resamples": 10000, "perturbation_monte_carlo_replicates": 100,
        "software": {"python": sys.version.split()[0], **{name: metadata.version(name) for name in package_names}},
        "limitations": ["No binary transcription calls were supplied in Yang CSVs; Yang event/activity analyses are unavailable.",
                        "Sabaté is spatial-only and Tünnermann transcription-only; no cross-study pooling or experimental mechanism labels.",
                        "Sabaté current-record checksum metadata were not independently retrieved; local checksums match older publisher listing for identical filenames."]
    }
    (OUT / "execution_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Phase 5.5 completed: tests passed; {len(expected_outputs)} tables, {len(figures)} PNG and {len(vectors)} SVG figures validated; source hashes unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

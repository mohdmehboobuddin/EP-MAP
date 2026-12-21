"""Acquire and verify only protocol-authorized Phase 5.5 Zenodo CSVs.

Downloads use .part staging, per-file MD5/size checks and streaming CSV parse.
Existing destination files are never overwritten. The initial operation is
limited to the five authorized Yang CSVs; Sabate selection must follow review
of the current 16949930 record manifest before retrieval.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "external" / "yang_20293143"
RESULTS = ROOT / "results" / "external_validation"
CAP = 250_000_000
YANG = {
    "5s_340kb_Ce_Cp_None.csv": "c93e1b2d8b0afbb9f7c50b674af00b88",
    "5s_340kb_Ce_Cp_IAA.csv": "c693162cd98a926dfe38c14f4a7c8031",
    "5s_340kb_Ce_Cp_noE_None.csv": "67b2b6ae8cd23b08d563501aa222fd18",
    "5s_170kb_None.csv": "9327aaa4399f5ece4beda24af48431bf",
    "0p5s_170kb_None.csv": "eecc45efb8a48d155ffebb796b073e79",
}
RECORDS = ["20293143", "16949930", "17572944"]


def digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_csv(path: Path) -> tuple[int, list[str]]:
    with path.open("rb") as handle:
        prefix = handle.read(512).lstrip(b"\xef\xbb\xbf \t\r\n")
    if not prefix or prefix.lower().startswith((b"<!doctype html", b"<html", b"<?xml")):
        raise ValueError("empty or HTML/XML response, not a CSV")
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(handle, dialect=dialect)
        header = next(reader, None)
        if not header or len(header) < 2 or any(not name.strip() for name in header):
            raise ValueError("missing or implausible CSV header")
        for row in reader:
            rows += 1
            if len(row) != len(header):
                raise ValueError(f"row {rows + 1} has {len(row)} cells; expected {len(header)}")
    if rows < 1:
        raise ValueError("CSV has no numerical/data rows")
    return rows, header


def fetch_record(session: requests.Session, record_id: str) -> dict:
    response = session.get(f"https://zenodo.org/api/records/{record_id}", timeout=45)
    response.raise_for_status()
    return response.json()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-only", action="store_true", help="inspect all current Zenodo manifests without downloading CSV payloads")
    parser.add_argument("--download-yang", action="store_true", help="download and verify the five authorized Yang CSVs")
    args = parser.parse_args()
    if not args.manifest_only and not args.download_yang:
        parser.error("choose --manifest-only or --download-yang")

    session = requests.Session()
    manifests, manifest_errors = {}, {}
    for record_id in RECORDS:
        try:
            obj = fetch_record(session, record_id)
            manifests[record_id] = {
                "doi": obj.get("doi"),
                "version": obj.get("metadata", {}).get("version"),
                "license": obj.get("metadata", {}).get("license"),
                "files": [{"key": f.get("key"), "size": f.get("size"), "checksum": f.get("checksum"), "links": f.get("links", {})} for f in obj.get("files", [])],
            }
        except Exception as exc:
            manifest_errors[record_id] = f"{type(exc).__name__}: {exc}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "live_zenodo_manifests.json").write_text(json.dumps({"retrieved_utc": datetime.now(timezone.utc).isoformat(), "records": manifests, "errors": manifest_errors}, indent=2), encoding="utf-8")
    print(f"Zenodo manifests retrieved: {len(manifests)}/{len(RECORDS)}; errors: {len(manifest_errors)}")
    if args.manifest_only:
        for rid, record in manifests.items():
            print(f"Record {rid}: DOI={record['doi']}; version={record['version']}; files={len(record['files'])}; license={record['license']}")
            for item in record["files"]:
                print(f"  {item['key']}\t{item['size']}\t{item['checksum']}")
        return 1 if manifest_errors else 0

    current = manifests.get("20293143")
    if current is None:
        print("Yang record metadata unavailable; no CSV download attempted.")
        return 2
    by_name = {f["key"]: f for f in current["files"]}
    missing = sorted(set(YANG) - set(by_name))
    if missing:
        print("Current Yang record is missing authorized files: " + ", ".join(missing))
        return 3
    mismatches = {name: by_name[name]["checksum"].split(":")[-1].lower() for name, md5 in YANG.items() if by_name[name]["checksum"].split(":")[-1].lower() != md5}
    if mismatches:
        print("Publisher checksum metadata differs from the user-provided values; no Yang CSVs downloaded:")
        print(json.dumps(mismatches, indent=2))
        return 4
    sizes = {name: int(by_name[name]["size"]) for name in YANG}
    existing_bytes = sum(p.stat().st_size for p in (ROOT / "data" / "raw" / "external").rglob("*") if p.is_file()) if (ROOT / "data" / "raw" / "external").exists() else 0
    planned = sum(sizes.values())
    if existing_bytes + planned > CAP:
        print(f"Budget guard: existing={existing_bytes}, Yang planned={planned}, cap={CAP}; no download attempted.")
        return 5
    DEST.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for name, expected_md5 in YANG.items():
        final = DEST / name
        part = DEST / (name + ".part")
        entry = by_name[name]
        if final.exists():
            outcomes.append({"filename": name, "status": "preserved existing file; no overwrite", "bytes": final.stat().st_size, "sha256": digest(final, "sha256")})
            continue
        if part.exists():
            outcomes.append({"filename": name, "status": "existing .part preserved; manual inspection required"})
            continue
        url = entry.get("links", {}).get("self") or f"https://zenodo.org/records/20293143/files/{name}?download=1"
        try:
            with session.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with part.open("xb") as handle:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            handle.write(block)
            exact_bytes = part.stat().st_size
            if exact_bytes != sizes[name]:
                raise ValueError(f"byte-size mismatch: got {exact_bytes}, expected {sizes[name]}")
            actual_md5 = digest(part, "md5")
            if actual_md5 != expected_md5:
                raise ValueError(f"MD5 mismatch: got {actual_md5}, expected {expected_md5}")
            rows, header = verify_csv(part)
            actual_sha256 = digest(part, "sha256")
            part.replace(final)
            outcomes.append({"filename": name, "source_url": url, "bytes": exact_bytes, "publisher_md5": actual_md5, "sha256": actual_sha256, "rows": rows, "columns": len(header), "header": header, "license": current.get("license"), "status": "verified and finalized"})
        except Exception as exc:
            outcomes.append({"filename": name, "source_url": url, "status": "failed; .part retained if created", "error": f"{type(exc).__name__}: {exc}"})
            print(f"{name}: acquisition failed independently: {type(exc).__name__}: {exc}")
    manifest = {"retrieved_utc": datetime.now(timezone.utc).isoformat(), "record_id": "20293143", "doi": current.get("doi"), "version": current.get("version"), "license": current.get("license"), "outcomes": outcomes}
    (RESULTS / "yang_download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(outcomes, indent=2))
    return 0 if all(o.get("status") == "verified and finalized" or o.get("status") == "preserved existing file; no overwrite" for o in outcomes) else 6


if __name__ == "__main__":
    raise SystemExit(main())

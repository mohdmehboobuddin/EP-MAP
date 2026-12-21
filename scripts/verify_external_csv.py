"""Streaming structural validation for manually acquired Phase 5.5 CSVs."""
import csv
import hashlib
import json
import sys
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect(path: Path) -> dict:
    with path.open("rb") as stream:
        prefix = stream.read(512).lstrip(b"\xef\xbb\xbf \t\r\n")
    if not prefix or prefix.lower().startswith((b"<!doctype html", b"<html", b"<?xml")):
        raise ValueError("empty or HTML/XML payload")
    count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(stream, dialect=dialect)
        header = next(reader, None)
        if not header or len(header) < 2 or any(not field.strip() for field in header):
            raise ValueError("missing/invalid header")
        for row in reader:
            count += 1
            if len(row) != len(header):
                raise ValueError(f"row {count + 1} has {len(row)} columns; expected {len(header)}")
    if count == 0:
        raise ValueError("no data rows")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path), "rows_excluding_header": count, "columns": len(header), "header": header, "csv_parse": "complete streaming parse passed"}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python verify_external_validation_csv.py FILE [FILE ...]")
    results = []
    for raw_path in sys.argv[1:]:
        results.append(inspect(Path(raw_path)))
    print(json.dumps(results, indent=2))

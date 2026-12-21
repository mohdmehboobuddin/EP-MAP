"""Quickly validate released figures, tables, provenance, and key claims.

This is a saved-output reproduction check, not an end-to-end reanalysis.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_tables.py")], check=True)
    figures = sorted((ROOT / "results" / "main_figures").glob("*.png")) + sorted((ROOT / "results" / "supplementary_figures").glob("*.png"))
    if len(figures) != 9:
        raise SystemExit(f"Expected nine approved PNG figures; found {len(figures)}")
    tables = sorted((ROOT / "build" / "tables").rglob("*.csv"))
    if len(tables) != 10:
        raise SystemExit(f"Expected ten regenerated manuscript tables; found {len(tables)}")
    s2 = next(p for p in tables if p.name == "Table_S2.csv")
    with s2.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not any(row and row[0] == "240" and row[2] == "Not evaluated" for row in rows[1:]):
        raise SystemExit("Table S2 must preserve Tunnermann 240 s as Not evaluated")
    manifest = ROOT / "data" / "checksums.sha256"
    checks = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, rel = line.split("  ", 1)
        if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected.lower()):
            raise SystemExit(f"Malformed source checksum record: {rel}")
        checks.append(rel)
    # Raw inputs are deliberately excluded; these are provenance expectations,
    # not locally revalidated raw-data checksums.
    print(json.dumps({"figures": len(figures), "tables": len(tables), "recorded_source_checksum_entries": len(checks), "scope": "saved outputs; no raw-data end-to-end rerun"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

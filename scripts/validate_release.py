"""Validate the curated release inventory and scientific safeguards."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    errors = []
    expected = {f"Figure_{n}.png" for n in range(1, 6)} | {f"Figure_S{n}.png" for n in range(1, 5)}
    actual = {p.name for folder in (ROOT / "results" / "main_figures", ROOT / "results" / "supplementary_figures") for p in folder.glob("*.png")}
    if actual != expected:
        errors.append(f"Figure inventory mismatch: {sorted(actual)}")
    if len(list((ROOT / "results" / "main_tables").rglob("*.csv"))) + len(list((ROOT / "results" / "supplementary_tables").rglob("*.csv"))) != 10:
        errors.append("Expected ten author-provided manuscript tables")
    prohibited = {".docx", ".tif", ".tiff", ".pdf", ".svg", ".zip", ".npz"}
    found = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in prohibited and p.relative_to(ROOT).parts[0] not in {"build", ".git", "__pycache__", ".venv", "venv"}]
    if found:
        errors.append("Prohibited binary or vector artefacts present: " + ", ".join(str(p.relative_to(ROOT)) for p in found[:10]))
    if (ROOT / "data" / "raw").exists():
        errors.append("Raw-data directory must not be in this release")
    s4 = ROOT / "results" / "supplementary_tables" / "Table_S4.csv"
    if s4.exists():
        text = s4.read_text(encoding="utf-8-sig")
        for token in ("C(t)", "H(t)", "P(t)", "k_{p}^{*}"):
            if token not in text:
                errors.append(f"S4 extracted formula token absent: {token}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Release inventory checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Materialise the curated author tables from the frozen extraction JSON."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs" / "manuscript_tables.json"
OUT = ROOT / "build" / "tables"


def generate() -> list[Path]:
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    # Correct the Office Math delimiter extraction: m:d represents function
    # arguments, so C(t), H(t), and P(t), not the malformed token Ct_{}.
    corrections = {
        "supplementary/Table_S4.csv": {
            "\\(k_{0}+k_{c}Ct_{}\\)": "\\(k_{0}+k_{c}C(t)\\)",
            "\\(k_{0}+k_{h}Ht_{}\\)": "\\(k_{0}+k_{h}H(t)\\)",
            "\\(k_{0}+k_{p}^{*}Pt_{}\\)": "\\(k_{0}+k_{p}^{*}P(t)\\)",
        }
    }
    written = []
    for rel, rows in data["tables"].items():
        for row in rows:
            for i, value in enumerate(row):
                if isinstance(value, str):
                    for old, new in corrections.get(rel, {}).items():
                        value = value.replace(old, new)
                    row[i] = value
        target = OUT / Path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(rows)
        written.append(target)
    return written


if __name__ == "__main__":
    files = generate()
    print(f"Generated {len(files)} tables in {OUT}")

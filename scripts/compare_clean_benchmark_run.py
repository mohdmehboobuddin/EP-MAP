"""Refresh the full-run Phase 5.4 clean-output comparison without rerunning it."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from run_expanded_synthetic_benchmark import compare_csv, COMPARE_FILES, BASE_RESULTS, ROOT


def main() -> None:
    clean = BASE_RESULTS / "clean_reproduction" / "results"
    if not (clean / "execution_manifest.json").is_file():
        raise FileNotFoundError("clean Phase 5.4 execution manifest is absent")
    rows = []
    for filename in COMPARE_FILES:
        old = ROOT / "results" / "synthetic_benchmark_preliminary" / filename
        new = clean / filename
        result = compare_csv(old, new) if old.is_file() and new.is_file() else {
            "same": False, "same_numerical_and_identifier_values": False,
            "reason": "comparison file absent", "rows_a": None, "rows_b": None,
        }
        rows.append({"filename": filename, **result})
    table = pd.DataFrame(rows)
    table.to_csv(BASE_RESULTS / "clean_reproduction_comparison.csv", index=False)
    mpath = BASE_RESULTS / "clean_reproduction" / "clean_reproduction_manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    summary = {
        "all_full_table_comparisons_match": bool(table["same"].all()),
        "all_numerical_and_identifier_comparisons_match": bool(
            table["same_numerical_and_identifier_values"].fillna(False).all()
        ),
        "full_table_mismatches": table.loc[~table["same"], ["filename", "reason"]].to_dict("records"),
        "wording_only_mismatch_count": int(
            table.reason.eq("only documented interpretation wording differs").sum()
        ),
    }
    manifest.update(summary)
    manifest["all_deterministic_comparisons_match"] = summary["all_full_table_comparisons_match"]
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

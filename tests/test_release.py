import csv
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_author_table_extraction_count_and_s4_notation(self):
        src = json.loads((ROOT / "configs" / "manuscript_tables.json").read_text(encoding="utf-8"))
        self.assertEqual(len(src["tables"]), 10)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_tables.py")], check=True)
        s4 = (ROOT / "build" / "tables" / "supplementary" / "Table_S4.csv").read_text(encoding="utf-8-sig")
        for token in ("C(t)", "H(t)", "P(t)", "k_{p}^{*}"):
            self.assertIn(token, s4)
        self.assertNotIn("Ct_{}", s4)

    def test_240_second_tunnermann_value_remains_unavailable(self):
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_tables.py")], check=True)
        path = ROOT / "build" / "tables" / "supplementary" / "Table_S2.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        row = next(r for r in rows[1:] if r[0] == "240")
        self.assertEqual(row[2], "Not evaluated")

    def test_exact_approved_figure_inventory(self):
        actual = {p.name for d in (ROOT / "figures" / "main", ROOT / "figures" / "supplementary") for p in d.glob("*.png")}
        expected = {f"Figure_{i}.png" for i in range(1, 6)} | {f"Figure_S{i}.png" for i in range(1, 5)}
        self.assertEqual(actual, expected)

    def test_no_raw_dataset_bundle(self):
        self.assertFalse((ROOT / "data" / "raw").exists())
        self.assertTrue((ROOT / "data" / "dataset_provenance.csv").is_file())


if __name__ == "__main__":
    unittest.main()

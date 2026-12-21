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
        actual = {p.name for d in (ROOT / "results" / "main_figures", ROOT / "results" / "supplementary_figures") for p in d.glob("*.png")}
        expected = {f"Figure_{i}.png" for i in range(1, 6)} | {f"Figure_S{i}.png" for i in range(1, 5)}
        self.assertEqual(actual, expected)

    def test_no_raw_dataset_bundle(self):
        self.assertFalse((ROOT / "data" / "raw").exists())
        self.assertTrue((ROOT / "data" / "dataset_provenance.csv").is_file())


if __name__ == "__main__":
    unittest.main()


class IntegrityTests(unittest.TestCase):
    def test_all_table_values(self):
        subprocess.run([sys.executable, str(ROOT / "scripts/generate_tables.py")], check=True)
        def rows(path):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                return list(csv.reader(stream))
        for category, count in (("main", 2), ("supplementary", 8)):
            inputs = sorted((ROOT / "results" / (category + "_tables")).glob("*.csv"))
            self.assertEqual(len(inputs), count)
            for path in inputs:
                self.assertEqual(rows(path), rows(ROOT / "build/tables" / category / path.name))

    def test_generator_shapes_and_bounds(self):
        import numpy as np
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from model_simulation import simulate
        finally:
            sys.path.pop(0)
        # Arbitrary smoke-test settings, independent of the benchmark estimates.
        pars = dict(k0=.01, kc=.03, rc=.1, w=.02, q_on=.02, q_off=.05,
                    kh=.03, q_contact=.04, kp=.05, taup=20., km=.03,
                    lambda_init=.2, koff=.05)
        for kind in ("M0", "M1", "M2a", "M2b", "M3"):
            out = simulate(kind, np.zeros((2, 3)), np.eye(3)*.01, 10., pars,
                           seed=42, burnin_s=5, window_s=20, cadence_s=5)
            self.assertEqual(out["xyz_um"].shape, (4, 2, 3))
            self.assertTrue(all(np.isfinite(v).all() for v in out.values()))
            self.assertTrue(((out["priming"] >= 0) & (out["priming"] <= 1)).all())

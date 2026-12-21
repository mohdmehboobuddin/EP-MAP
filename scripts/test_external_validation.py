"""Lightweight integrity tests for the Phase 5.5 preflight."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

MODULE_PATH = Path(__file__).with_name("run_external_validation.py")
SPEC = importlib.util.spec_from_file_location("external_validation_runner", MODULE_PATH)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
ACQ_SPEC = importlib.util.spec_from_file_location("external_validation_acquisition", Path(__file__).with_name("acquire_external_validation.py"))
acquisition = importlib.util.module_from_spec(ACQ_SPEC)
ACQ_SPEC.loader.exec_module(acquisition)
ANALYSIS_SPEC = importlib.util.spec_from_file_location("external_validation_analysis", Path(__file__).with_name("external_validation_analysis.py"))
analysis = importlib.util.module_from_spec(ANALYSIS_SPEC)
ANALYSIS_SPEC.loader.exec_module(analysis)


class PreflightTests(unittest.TestCase):
    def test_html_detection(self):
        self.assertTrue(runner.looks_like_html(b"<!doctype html><p>verify</p>"))
        self.assertFalse(runner.looks_like_html(b"id,time_s,distance_nm\n1,0,100\n"))

    def test_sample_type_inference(self):
        self.assertEqual(runner.classify(["1", "2"]), "integer_like_in_sample")
        self.assertEqual(runner.classify(["1.5", "2"]), "numeric_like_in_sample")
        self.assertEqual(runner.classify(["x", "2"]), "text_or_mixed_in_sample")
        self.assertEqual(runner.classify(["", " "]), "empty_in_sample")

    def test_acquisition_csv_stream_validation(self):
        with tempfile.TemporaryDirectory(dir=runner.OUT) as directory:
            path = Path(directory) / "valid.csv"
            path.write_text("track,time_s,distance_nm\nA,0,120\nA,0.5,121\n", encoding="utf-8")
            rows, header = acquisition.verify_csv(path)
            self.assertEqual(rows, 2)
            self.assertEqual(header, ["track", "time_s", "distance_nm"])

    def test_acquisition_rejects_html_and_irregular_csv(self):
        with tempfile.TemporaryDirectory(dir=runner.OUT) as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("<!doctype html><html></html>", encoding="utf-8")
            with self.assertRaises(ValueError):
                acquisition.verify_csv(path)
            path.write_text("a,b\n1,2\n3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                acquisition.verify_csv(path)

    def test_recursive_csv_discovery_keeps_nested_datasets_and_ignores_artifacts(self):
        with tempfile.TemporaryDirectory(dir=runner.OUT) as directory:
            root = Path(directory) / "external"
            valid = root / "yang_20293143" / "5s_170kb_None.csv"
            valid.parent.mkdir(parents=True)
            valid.write_text("a,b\n1,2\n", encoding="utf-8")
            nested = root / "sabate_16949930" / "Adjacent_QC.csv"
            nested.parent.mkdir(parents=True)
            nested.write_text("a,b\n1,2\n", encoding="utf-8")
            (root / "yang_20293143" / "5s_170kb_None.part.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (root / "other" ).mkdir()
            (root / "other" / "unrelated.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            found, ignored = runner.discover_csv_files(root)
            self.assertEqual(set(found), {valid, nested})
            self.assertEqual(len(ignored), 2)

    def test_cadence_summary_keeps_time_and_frame_rows_aligned_with_missing_values(self):
        frame = pd.DataFrame({"track": ["a"] * 4, "time": [0.0, 1.0, None, 3.0], "frame": [0, 1, 2, 3]})
        summary = analysis.cadence_summary(frame, "track", "time", "frame", 1.0)
        self.assertEqual(summary["observed_dt_median_s"], 1.5)
        self.assertEqual(summary["median_duration_s"], 3.0)

    def test_event_register_preserves_gaps_and_marks_boundary_censoring(self):
        frame = pd.DataFrame({"track": ["a"] * 6, "frame": [0, 1, 2, 8, 9, 10],
                              "call": [True, True, False, True, False, True]})
        events, tracks = analysis.make_track_event_register(frame, ["track"], "frame", "call", 5.0)
        self.assertEqual(events[["onset_frame", "end_frame"]].values.tolist(), [[0, 1], [8, 8], [10, 10]])
        self.assertEqual(int(events.left_censored.sum()), 1)
        self.assertEqual(int(events.right_censored.sum()), 1)
        self.assertEqual(int(tracks.positive_frames.iloc[0]), 4)

    def test_spatial_dynamics_does_not_compress_missing_frame_indices(self):
        frame = pd.DataFrame({"track": ["a", "a"], "frame": [0, 2], "distance": [10.0, 20.0]})
        one = analysis.track_dynamics(frame, "track", "frame", "distance", [1])[0]
        two = analysis.track_dynamics(frame, "track", "frame", "distance", [2])[0]
        self.assertEqual(one["valid_pairs"], 0)
        self.assertEqual(two["valid_pairs"], 1)

    def test_tunnermann_kinetics_uses_observed_frames_for_intervals_and_signal_acf(self):
        frame = pd.DataFrame({"track_key": ["c|1"] * 6, "frame": [120, 121, 122, 123, 124, 125],
                              "corrected_intensity": [1., 2., 3., 4., 5., 6.]})
        events = pd.DataFrame({"track_key": ["c|1", "c|1"], "onset_frame": [121, 124], "end_frame": [122, 124]})
        intervals, acf = analysis.tunnermann_kinetics(frame, events, 120, 30.0)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(intervals.iloc[0].onset_to_onset_interval_s, 90.0)
        self.assertEqual(acf.loc[acf.lag_frames == 1, "valid_frame_pairs"].iloc[0], 5)
        self.assertEqual(acf.loc[acf.lag_frames == 4, "valid_frame_pairs"].iloc[0], 2)


if __name__ == "__main__":
    unittest.main()

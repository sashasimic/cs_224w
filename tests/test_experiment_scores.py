"""Guard cohort alignment and seed averaging in the shared saved-forecast scorer."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from epgnn.experiment_scores import score


class TestExperimentScores(unittest.TestCase):
    def write_forecasts(self, root, seed, forecast):
        for block in ("2025-04", "2025-06"):
            times = pd.date_range(f"{block}-01", periods=8, tz="UTC").repeat(2)
            frame = pd.DataFrame({
                "ts_utc": times,
                "zone": ["BE", "FR"] * 8,
                "delivery_date": times.strftime("%Y-%m-%d"),
                "actual": 100.0,
                "target_valid": True,
                "prediction": forecast,
            })
            folder = root / f"seed_{seed}/recent/{block}"
            folder.mkdir(parents=True)
            frame.to_parquet(folder / "predictions.parquet", index=False)

    @patch("epgnn.experiment_scores.graphs.spread_pairs", return_value=np.array([[0], [1]]))
    def test_seed_errors_are_averaged_before_resampling(self, _pairs):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            roots = {"baseline": output / "baseline", "candidate": output / "candidate"}
            for seed in (0, 1):
                self.write_forecasts(roots["baseline"], seed, 110.0)
                self.write_forecasts(roots["candidate"], seed, 90.0 if seed == 0 else 120.0)
            score(output, roots, [("candidate", "baseline")], [0, 1], False, after_first_block=True)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["target_count"], 16)
            self.assertEqual(result["scores"]["candidate"]["mae"], 15.0)
            self.assertEqual(result["paired_comparisons"]["candidate_minus_baseline"]["delta"], 5.0)

    @patch("epgnn.experiment_scores.graphs.spread_pairs", return_value=np.array([[0], [1]]))
    def test_misaligned_forecast_keys_are_rejected(self, _pairs):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            roots = {"baseline": output / "baseline", "candidate": output / "candidate"}
            for root in roots.values():
                self.write_forecasts(root, 0, 110.0)
            path = roots["candidate"] / "seed_0/recent/2025-06/predictions.parquet"
            frame = pd.read_parquet(path)
            frame.loc[0, "zone"] = "AT"
            frame.to_parquet(path, index=False)
            with self.assertRaises(AssertionError):
                score(output, roots, [("candidate", "baseline")], [0], False)

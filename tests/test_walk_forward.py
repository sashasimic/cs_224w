import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from epgnn.pipeline import tensors
from epgnn.walk_forward import fit_dates, forecast_keys, study_blocks
from tests.test_gat_scope import fake_tensors


class TestWalkForward(unittest.TestCase):
    def test_two_month_blocks_cover_the_test_period(self):
        days = pd.date_range("2025-03-01", "2026-10-31").strftime("%Y-%m-%d").to_numpy()
        blocks = study_blocks(days)
        self.assertEqual(list(blocks), [
            "2025-04", "2025-06", "2025-08", "2025-10", "2025-12",
            "2026-02", "2026-04", "2026-06", "2026-08",
        ])
        expected = pd.date_range("2025-04-01", "2026-09-30").strftime("%Y-%m-%d")
        np.testing.assert_array_equal(days[np.concatenate(list(blocks.values()))], expected)
        june = blocks["2025-06"][0]
        recent = fit_dates(days, blocks["2025-04"], june)
        self.assertEqual(recent["first_fit_delivery_day"], "2025-04-01")
        self.assertEqual(recent["last_fit_delivery_day"], "2025-05-31")
        self.assertEqual(recent["first_forecast_origin_utc"], "2025-05-31T10:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "unavailable"):
            fit_dates(days, np.array([june]), june)

    def test_prediction_keys_on_short_and_long_delivery_days(self):
        for day, hours in (("2026-03-29", 23), ("2025-10-26", 25)):
            with self.subTest(day=day):
                zt = fake_tensors(day, n_days=1)
                frame = forecast_keys(zt, np.array([0]))
                self.assertEqual(len(frame), hours * len(zt.zones))
                self.assertFalse(frame.duplicated(["ts_utc", "zone"]).any())
                self.assertEqual(frame.ts_utc.nunique(), hours)

    def test_price_lag_guard_also_applies_to_residual_reference(self):
        zt = fake_tensors("2025-10-25", n_days=2, z=1)
        ts = pd.to_datetime(zt.hours, unit="ns", utc=True)
        frame = pd.DataFrame({
            "ts_utc": ts.as_unit("us") if hasattr(ts, "as_unit") else ts,
            "zone": "FR",
            "delivery_date": ts.tz_convert("Europe/Brussels").strftime("%Y-%m-%d"),
            "price": 100.0,
            "has_price": True,
            "price_lag24": 7.0,
            "price_lag168": np.nan,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            frame.to_parquet(path / "zone_features_hourly.parquet", index=False)
            guarded = tensors.load(["price_lag24"], path, guard_price_lag24=True)
            original = tensors.load(["price_lag24"], path)
        self.assertEqual(original.x[-1, 0, 0], 7)
        self.assertTrue(np.isnan(guarded.x[-1, 0, 0]))
        self.assertEqual(guarded.base[-1, 0], 0)
        self.assertEqual(guarded.base[-2, 0], 7)
        self.assertEqual(guarded.hours[guarded.cutoff[-1]], pd.Timestamp("2025-10-25T10:00Z").value)

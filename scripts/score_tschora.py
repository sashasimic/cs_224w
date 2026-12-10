"""Score runs the way Tschora et al. 2023 (IDA) report: their 33 target zones, test years 2020 and 2021.

    python scripts/score_tschora.py tschora_baseline_persistence tschora_zonegat_seed0_fit tschora_zonegat_seed0_finetuned

They forecast 35 zones but score only 33: the Swiss (CH) and British (GB) prices are inputs only for them. Our runs
forecast all 35, and this script leaves CH and GB out. Their metrics (their src/analysis/metrics.py):
  MAE    mean |price - forecast| over all zone-hours, EUR/MWh
  sMAPE  mean of 200 x |price - forecast| / (|price| + |forecast|), in %
  CC     for each zone and hour of the day, the correlation between forecast and price over the days; averaged
  rel    our MAE divided by the MAE of last week's price (weekly persistence) on the same zone-hours
Reads runs/<run>/pred_test.npy and the run's prepared data (prepared/, built by step 2 of the pipeline).
"""
import sys
from pathlib import Path

import numpy as np
import yaml

from epgnn import prepare
from epgnn.data.paths import ROOT

INPUT_ONLY = ["CH", "GB"]                 # forecast, but not scored, as in the paper


def score(price: np.ndarray, forecast: np.ndarray, keep: np.ndarray) -> dict:
    """MAE, sMAPE and CC over the (sample, hour) cells where `keep` is True. Arrays are (samples, 25 hours)."""
    error = np.abs(price - forecast)
    smape = 200 * error / (np.abs(price) + np.abs(forecast))
    return {"mae": float(error[keep].mean()), "smape": float(np.nanmean(np.where(keep, smape, np.nan))),
            "n": int(keep.sum())}


def correlation(price: np.ndarray, forecast: np.ndarray, keep: np.ndarray, zone: np.ndarray) -> float:
    """CC: for each zone and hour slot, the correlation over the days; averaged. Slot 24 exists only on the
    25-hour days (two in two years), so only slots with at least 30 days count."""
    values = []
    for one_zone in np.unique(zone[keep.any(axis=1)]):
        rows = zone == one_zone
        for slot in range(price.shape[1]):
            cells = keep[rows, slot]
            if cells.sum() >= 30:
                values.append(np.corrcoef(price[rows, slot][cells], forecast[rows, slot][cells])[0, 1])
    return float(np.mean(values))


def main(runs: list[str]) -> None:
    print(f"{'run':36s} {'MAE':>6s} {'2020':>6s} {'2021':>6s} {'sMAPE':>6s} {'CC':>6s} {'rel':>6s} {'zone-hours':>11s}")
    for run in runs:
        cfg = yaml.safe_load((ROOT / "configs" / "experiments" / f"{run}.yaml").read_text())
        arrays = dict(np.load(ROOT / "prepared" / prepare.describe(cfg)[0] / "test.npz"))
        forecast = np.load(ROOT / "runs" / run / "pred_test.npy")
        price, zone, day = arrays["y"], arrays["zone"].astype(str), arrays["day"].astype(str)

        # the cells scored: an hour with a price, in one of the 33 target zones
        scored = arrays["mask"] & ~np.isin(zone, INPUT_ONLY)[:, None]
        year = np.repeat(np.array([d[:4] for d in day])[:, None], price.shape[1], axis=1)

        overall = score(price, forecast, scored)
        by_year = {y: score(price, forecast, scored & (year == y))["mae"] for y in ("2020", "2021")}
        persistence = score(price, arrays["lag168"], scored & np.isfinite(arrays["lag168"]))["mae"]
        ours_on_same = score(price, forecast, scored & np.isfinite(arrays["lag168"]))["mae"]
        print(f"{run:36s} {overall['mae']:6.2f} {by_year['2020']:6.2f} {by_year['2021']:6.2f} {overall['smape']:6.1f} "
              f"{correlation(price, forecast, scored, zone):6.3f} {ours_on_same / persistence:6.3f} {overall['n']:11,}")


if __name__ == "__main__":
    main(sys.argv[1:])

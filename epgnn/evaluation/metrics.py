"""Scoring. Every run is scored by the same function, score(), so all numbers in results/ can be compared.

score(samples, forecast, persistence_forecast) returns, for the whole split and for a few slices of it:
  mae, rmse     the error in EUR/MWh over the hours that have a price
  rel_mae       mae divided by the mae of weekly persistence on the same hours (below 1 = better than persistence)
  spread_mae    the error of the price difference between two linked zones in the same hour
  spread_f1     how well the model tells when two linked zones have different prices (difference above
                SPREAD_EUR), as an F1 score
The slices: before and after 2025-10-01 (when the market moved to 15-minute prices), summer (June to August),
the Core zones, and the Iberian price-cap period for Spain and Portugal.
"""
import numpy as np
import pandas as pd

from epgnn.data import tables
from epgnn.data.samples import Samples

SPREAD_EUR = 5.0                 # two linked zones "separate" when their prices differ by more than this


def _mae(actual: np.ndarray, forecast: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute error over the cells where the mask is True (NaN when there are none)."""
    if not mask.any():
        return float("nan")
    return float(np.abs(actual[mask] - forecast[mask]).mean())


def _spreads(split_samples: Samples, prices: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The price differences of every linked zone pair on every day, among the given sample rows.
    Returns (differences (pairs x days, 25), mask of the hours where both zones have a price)."""
    # where each (zone, day) sample is, and every interconnector once
    row_of = {(zone, day): i for i, (zone, day) in enumerate(zip(split_samples.zone, split_samples.day))}
    links = tables.edge_pairs()
    links = links[links.from_zone < links.to_zone]               # each interconnector once
    chosen = set(rows.tolist())

    # pair up the two zones of every link on every day, when both samples are among the chosen rows
    rows_a, rows_b = [], []
    for zone_a, zone_b in zip(links.from_zone, links.to_zone):
        for day in np.unique(split_samples.day[rows]):
            row_a, row_b = row_of.get((zone_a, day)), row_of.get((zone_b, day))
            if row_a is None or row_b is None or row_a not in chosen or row_b not in chosen:
                continue
            rows_a.append(row_a)
            rows_b.append(row_b)

    # the price difference of each pair, hour by hour; an hour counts only where both zones have a price
    rows_a, rows_b = np.array(rows_a, dtype=int), np.array(rows_b, dtype=int)
    if len(rows_a) == 0:
        return np.zeros((0, prices.shape[1])), np.zeros((0, prices.shape[1]), dtype=bool)
    return prices[rows_a] - prices[rows_b], split_samples.mask[rows_a] & split_samples.mask[rows_b]


def _scores(split_samples: Samples, forecast: np.ndarray, persistence: np.ndarray, rows: np.ndarray) -> dict:
    """All metrics of the module docstring over the sample rows `rows`."""
    # only the hours that have a price count
    mask = split_samples.mask[rows]
    actual, predicted, baseline = split_samples.y[rows], forecast[rows], persistence[rows]

    # errors of the forecast, and relative to the persistence forecast on the same hours
    out = {"n_hours": int(mask.sum()), "mae": _mae(actual, predicted, mask)}
    out["rmse"] = float(np.sqrt(((actual[mask] - predicted[mask]) ** 2).mean())) if mask.any() else float("nan")
    out["rel_mae"] = out["mae"] / _mae(actual, baseline, mask) if mask.any() else float("nan")

    # spreads between linked zones
    true_spread, spread_mask = _spreads(split_samples, split_samples.y, rows)
    if len(true_spread):
        predicted_spread, _ = _spreads(split_samples, forecast, rows)
        out["spread_mae"] = _mae(true_spread, predicted_spread, spread_mask)

        # F1 score of "the two zones have different prices" (true positives, false positives, false negatives)
        actually_apart = np.abs(true_spread[spread_mask]) > SPREAD_EUR
        predicted_apart = np.abs(predicted_spread[spread_mask]) > SPREAD_EUR
        true_pos = (actually_apart & predicted_apart).sum()
        false_pos = (~actually_apart & predicted_apart).sum()
        false_neg = (actually_apart & ~predicted_apart).sum()
        denominator = 2 * true_pos + false_pos + false_neg
        out["spread_f1"] = float(2 * true_pos / denominator) if denominator else float("nan")

    return out


def slices(split_samples: Samples) -> dict[str, np.ndarray]:
    """{slice name: True for the samples in that slice}: all, before and after 2025-10-01, summer, the Core zones,
    and the Iberian price-cap period for Spain and Portugal."""
    # the market moved to 15-minute prices on 2025-10-01; summer is when solar matters most; the Core zones trade
    # under flow-based constraints; Spain and Portugal had a gas-price cap from mid-2022 to the end of 2023
    day = pd.to_datetime(split_samples.day)
    zone = split_samples.zone
    core_zones = ["AT", "BE", "CZ", "DE_LU", "FR", "HR", "HU", "NL", "PL", "RO", "SI", "SK"]

    chosen = {
        "all": np.ones(len(split_samples), dtype=bool),
        "pre_2025-10": day < "2025-10-01",
        "post_2025-10": day >= "2025-10-01",
        "summer": day.month.isin([6, 7, 8]),
        "core_zones": np.isin(zone, core_zones),
        "iberia_cap": np.isin(zone, ["ES", "PT"]) & (day >= "2022-06-15") & (day <= "2023-12-31"),
    }
    return {name: np.asarray(rows) for name, rows in chosen.items()}


def score(split_samples: Samples, forecast: np.ndarray, persistence_forecast: np.ndarray) -> dict:
    """Score a forecast (samples, 25) in EUR/MWh against the true prices of the samples.
    Returns {slice name: {metric: value}} for every slice that has samples."""
    assert forecast.shape == split_samples.y.shape == persistence_forecast.shape

    results = {}
    for name, in_slice in slices(split_samples).items():
        if in_slice.any():
            results[name] = _scores(split_samples, forecast, persistence_forecast, np.flatnonzero(in_slice))
    return results

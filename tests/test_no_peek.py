"""No peeking: every input of a forecast for delivery day D must be known when the forecast is made (D-1, 10:00 UTC).

Run from the repository root:  python -m pytest tests/test_no_peek.py

What is checked:
  1. price inputs of day D never come from day D itself (the 25-hour day, when the clocks go back, is the trap)
  2. the GRU history ends at the cutoff hour, and a longer window only adds older hours
  3. the hour mixer only carries columns from features.KNOWN_AT_CUTOFF from one hour to another
  4. that list holds no outcome and no weather column
Not checked here, because they are documented assumptions of the dataset and not code: the lag-24 weather columns
(a stand-in for a weather forecast) and the publication time of the load forecast.
"""
import numpy as np
import pandas as pd
import torch

from epgnn.data import features, samples, tables
from epgnn.models.gat import ZoneGAT

ZONES = ["FR", "DE_LU", "PL", "ES"]
SPLIT = "val"            # April 2024 to March 2025: holds the 25-hour day 2024-10-27 and the 23-hour day 2025-03-30
ONE_HOUR = samples.ONE_HOUR_NS


def test_price_inputs_never_come_from_day_d() -> None:
    """Yesterday's price (price_lag24) of every hour of day D is read from before day D. The trap is the 25-hour day:
    there, 24 hours before the last hour is still day D, so that hour must take the last price of D-1 instead.
    Last week's price (price_lag168) is always before day D."""
    split_samples = samples.build(SPLIT, ZONES)
    lag24 = samples.day_inputs(split_samples, ["price_lag24"])[:, :, 0]
    hours = split_samples.hours
    first_hour, exists = hours[:, :1], hours >= 0

    # the hour each price_lag24 value would come from: 24 hours earlier
    source = hours - 24 * ONE_HOUR
    risky = exists & (source >= first_hour)                 # 24 hours earlier is still inside day D
    assert risky.any(), "expected a 25-hour day in the split"

    # the risky hours hold the last price of D-1 (the value of the hour before them), not the day's own first price
    rows, slots = np.nonzero(risky)
    assert np.array_equal(lag24[rows, slots], lag24[rows, slots - 1], equal_nan=True)
    own_first_price = split_samples.y[rows, 0]
    both = np.isfinite(lag24[rows, slots]) & np.isfinite(own_first_price)
    assert both.any() and not np.allclose(lag24[rows, slots][both], own_first_price[both])

    # every other hour reads the price table at an hour before day D starts
    rows, slots = np.nonzero(exists & ~risky)
    assert (source[rows, slots] < first_hour[rows, 0]).all()
    price = tables.nodes().set_index(["zone", "ts_utc"]).price
    keys = pd.MultiIndex.from_arrays([split_samples.zone[rows], pd.to_datetime(source[rows, slots], utc=True)])
    expected = price.reindex(keys).to_numpy(dtype="float32")
    comparable = np.isfinite(expected) & np.isfinite(lag24[rows, slots])   # gap-filled lags have no table price
    assert comparable.mean() > 0.95
    assert np.allclose(lag24[rows, slots][comparable], expected[comparable], atol=1e-3)

    # the weekly lag is a week back, so always before day D
    week_back = hours - 168 * ONE_HOUR
    assert (week_back[exists] < np.broadcast_to(first_hour, hours.shape)[exists]).all()


def test_history_ends_at_cutoff_and_longer_window_only_adds_older_hours() -> None:
    """The history the GRU reads ends exactly at the cutoff hour (D-1, 10:00 UTC), and a two-week window is the one-week
    window with older hours added in front. The price itself is not a history column, only its lags are inputs."""
    split_samples = samples.build(SPLIT, ZONES)
    one_week = samples.history(split_samples, features.HISTORY, 168)
    two_weeks = samples.history(split_samples, features.HISTORY, 336)

    # a longer window only adds older hours in front
    assert two_weeks.shape[1] == 336
    assert np.array_equal(two_weeks[:, -168:], one_week, equal_nan=True)

    # the newest history row is the cutoff hour
    table = tables.nodes().set_index(["zone", "ts_utc"])
    delivery_day = pd.DatetimeIndex(pd.to_datetime(split_samples.day, utc=True))
    cutoff = delivery_day - pd.Timedelta(days=1) + pd.Timedelta(hours=samples.CUTOFF_UTC)
    at_cutoff = features.as_float(table.reindex(pd.MultiIndex.from_arrays([split_samples.zone, cutoff])), features.HISTORY)
    assert np.array_equal(one_week[:, -1], at_cutoff, equal_nan=True)

    # prices enter the history only as 24-hour and 168-hour lags
    assert "price" not in features.HISTORY


def test_cross_hour_layer_carries_only_known_columns() -> None:
    """A ZoneGAT with random weights: changing a column outside KNOWN_AT_CUTOFF (the lag-24 weather) at hour 20 changes
    only the forecast of hour 20, while changing the known columns at hour 20 also changes other hours, through the hour
    mixer. So information moves between hours only through columns known at the cutoff."""
    torch.manual_seed(0)
    columns = features.FEATURE_SETS["own"]
    known = [position for position, column in enumerate(columns) if column in features.KNOWN_AT_CUTOFF]
    other = [position for position in range(len(columns)) if position not in known]    # the lag-24 weather columns
    assert other, "the test needs at least one column outside KNOWN_AT_CUTOFF"

    # a small random batch: 2 days, 3 zones, a 24-hour history; we change the inputs of hour 20 only
    num_days, num_zones, num_hours, changed_hour = 2, 3, samples.NUM_HOURS, 20
    history = torch.randn(num_days, num_zones, 24, len(features.HISTORY))
    day_inputs = torch.randn(num_days, num_zones, num_hours, len(columns))
    extra = {"edge_index": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])}

    def change_at_other_hours(model: ZoneGAT, changed_columns: list[int]) -> float:
        """The largest change at any hour other than `changed_hour` when `changed_columns` change at that hour only."""
        changed_inputs = day_inputs.clone()
        changed_inputs[:, :, changed_hour, changed_columns] += 5.0
        with torch.no_grad():
            change = (model(history, changed_inputs, extra) - model(history, day_inputs, extra)).abs()
        assert float(change[:, :, changed_hour].max()) > 1e-4      # the hour itself does react
        change[:, :, changed_hour] = 0
        return float(change.max())

    model = ZoneGAT(len(features.HISTORY), len(columns), mixer_columns=known).eval()
    assert change_at_other_hours(model, other) < 1e-6      # the weather of one hour never reaches another hour
    assert change_at_other_hours(model, known) > 1e-4      # known columns do: the hour mixer is connected


def test_known_at_cutoff_list_is_clean() -> None:
    """KNOWN_AT_CUTOFF holds no outcome and no perfect weather, its only 24-hour lag is yesterday's price, and all its
    columns are in the base input set."""
    unsafe = [column for column in features.KNOWN_AT_CUTOFF if column in features.OUTCOMES or column in features.WEATHER_PERFECT]
    assert not unsafe
    assert [column for column in features.KNOWN_AT_CUTOFF if column.endswith("_lag24")] == ["price_lag24"]
    assert set(features.KNOWN_AT_CUTOFF) <= set(features.FEATURE_SETS["own"])

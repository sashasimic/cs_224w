"""The engineered day-D inputs from zone_features_hourly: nothing in them may come from after the cutoff.
Run from the repository root: python -m pytest tests/test_engineered_inputs.py

The columns are computed by the project's feature pipeline, which is not part of this repository, so we cannot rebuild
them here from a table whose future has been destroyed. Instead, each group is checked against the zone table:
  1. on an ordinary day the inputs are the table's values, and the base inputs are unchanged
  2. the cutoff-safe weather is the observation 24 hours back if that hour was over by the cutoff, else 48 hours back
  3. on the 25-hour day, every 24-hour-lag column takes the previous hour's value in the last hour
  4. yesterday's price statistics are computed from prices before day D, also on the 25-hour day
  5. the lagged constraint exposure (JAO) is the exposure 24 hours earlier
  6. the columns the hour mixer may read hold no outcome and no weather observed after the cutoff
"""
import numpy as np
import pandas as pd

from epgnn.data import features, samples, tables

ZONES = ["FR", "DE_LU", "PL", "ES"]
SPLIT = "val"            # April 2024 to March 2025: holds the 25-hour day 2024-10-27 and the 23-hour day 2025-03-30
ALL_COLUMNS = (features.OWN_ASOF + features.ENGINEERED
               + features.JAO_EXPOSURE_LAG24 + [features.HAS + features.JAO_EXPOSURE_LAG24[0]]
               + features.JAO_EXPOSURE + [features.HAS + features.JAO_EXPOSURE[0]])
ONE_HOUR = samples.ONE_HOUR_NS


def _samples() -> samples.Samples:
    """The samples of the test zones in the validation split."""
    return samples.build(SPLIT, ZONES)


def _table_values(column: str, zone: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """The values of a zone-table column at (zone, hour); NaN where the table has no such row."""
    table = tables.nodes()
    values = table[column] if column in table.columns else tables.engineered((column,))[column]
    by_zone_and_hour = pd.Series(values.to_numpy(dtype="float32"), index=pd.MultiIndex.from_arrays([table.zone, table.ts_utc]))
    keys = pd.MultiIndex.from_arrays([zone, pd.to_datetime(hours, utc=True)])
    return by_zone_and_hour.reindex(keys).to_numpy()


def _sample_row(split_samples: samples.Samples, zone: str, day: str) -> int:
    """The row of one (zone, day) sample."""
    return int(np.flatnonzero((split_samples.zone == zone) & (split_samples.day == day))[0])


def test_inputs_are_the_table_values_on_an_ordinary_day() -> None:
    """On an ordinary day (France, 2024-07-10) every engineered input is the zone table's value of the same hour, and the
    has: flags say whether a value exists (France is a Core zone with constraint data, Spain is not). The base inputs
    go through the same code and are unchanged. This catches inputs read from the wrong hour or zone."""
    split_samples = _samples()
    inputs = samples.day_inputs(split_samples, ALL_COLUMNS)
    france = _sample_row(split_samples, "FR", "2024-07-10")
    france_hours = split_samples.hours[france, :24]

    for position, column in enumerate(ALL_COLUMNS):
        if column.startswith(features.HAS):
            expected = np.isfinite(_table_values(column[len(features.HAS):], np.repeat("FR", 24), france_hours)).astype("float32")
        else:
            expected = _table_values(column, np.repeat("FR", 24), france_hours)
        assert np.array_equal(inputs[france, :24, position], expected, equal_nan=True), column

    assert np.isnan(inputs[france, 24]).all()                       # a 24-hour day has no 25th hour

    # the has: flag of the constraint exposure: FR is a Core zone (and 2024 is after go-live), ES is not
    has_exposure = ALL_COLUMNS.index(features.HAS + "jao_n_exposed")
    assert (inputs[france, :24, has_exposure] == 1).all()
    spain = _sample_row(split_samples, "ES", "2024-07-10")
    assert (inputs[spain, :24, has_exposure] == 0).all()

    # the base feature set goes through the same code and is unchanged
    base_inputs = samples.day_inputs(split_samples, features.OWN)
    for position, column in enumerate(features.OWN):
        expected = _table_values(column, np.repeat("FR", 24), france_hours)
        assert np.array_equal(base_inputs[france, :24, position], expected, equal_nan=True), column


def test_asof_weather_was_observed_by_the_cutoff() -> None:
    """The cutoff-safe weather (_asof columns) is the observation of 24 hours earlier when that hour was over by the
    cutoff, else of 48 hours earlier. Without the 48-hour fallback, the afternoon hours of day D would read weather
    observed on the afternoon of D-1, after the 10:00 UTC cutoff."""
    split_samples = _samples()
    inputs = samples.day_inputs(split_samples, features.WEATHER_ASOF)
    delivery_day = pd.DatetimeIndex(pd.to_datetime(split_samples.day, utc=True))
    cutoff = (delivery_day - pd.Timedelta(days=1) + pd.Timedelta(hours=samples.CUTOFF_UTC)).asi8

    rows, slots = np.nonzero(split_samples.hours >= 0)
    hour = split_samples.hours[rows, slots]

    # the hour each value must come from: 24 hours back if that was before the cutoff, else 48 hours back
    source = np.where(hour - 24 * ONE_HOUR <= cutoff[rows], hour - 24 * ONE_HOUR, hour - 48 * ONE_HOUR)
    assert (source <= cutoff[rows]).all()
    assert (hour - 24 * ONE_HOUR > cutoff[rows]).any() and (hour - 24 * ONE_HOUR <= cutoff[rows]).any()   # both cases occur

    for position, column in enumerate(features.WEATHER_ASOF):
        expected = _table_values(column[:-len("_asof")], split_samples.zone[rows], source)
        assert np.isfinite(expected).mean() > 0.99, column
        assert np.array_equal(inputs[rows, slots, position], expected, equal_nan=True), column


def test_lag24_columns_do_not_read_day_d_on_the_25_hour_day() -> None:
    """On the 25-hour day (2024-10-27), 24 hours before the last hour is still inside day D, so every 24-hour-lag column
    must take the previous hour's value there. The test also shows that the table's own value in that hour is a value of
    day D, so reading it would be a leak."""
    split_samples = _samples()
    columns = features.LAG24_COLUMNS + [features.HAS + features.JAO_EXPOSURE_LAG24[0]]
    inputs = samples.day_inputs(split_samples, columns)

    # the 25th hour of the 25-hour day, one per zone
    hours = split_samples.hours
    rows, slots = np.nonzero((hours >= 0) & (hours - 24 * ONE_HOUR >= hours[:, :1]))
    assert len(rows) == len(ZONES) and (slots == 24).all(), "expected one 25-hour day per zone"

    # it takes the value of the hour before
    assert np.array_equal(inputs[rows, slots], inputs[rows, slots - 1], equal_nan=True)

    # while the table's own value there would be a value of day D
    for position, column in enumerate(features.LAG24_COLUMNS):
        table_value = _table_values(column, split_samples.zone[rows], hours[rows, slots])
        both = np.isfinite(table_value) & np.isfinite(inputs[rows, slots, position])
        if column.startswith("price") or column.startswith("europe") or column.startswith("nb_"):
            assert both.any() and not np.allclose(table_value[both], inputs[rows, slots, position][both]), column


def test_yesterdays_price_statistics_use_only_prices_before_day_d() -> None:
    """Yesterday's price mean, minimum, maximum and standard deviation come from the prices of D-1 only, one value for
    the whole day. On the 25-hour day the table's stored value includes a price of day D itself, so the code recomputes
    it from the 24 hours of D-1."""
    split_samples = _samples()
    inputs = samples.day_inputs(split_samples, ["price_lag24"] + features.PRICE_D1)

    # yesterday's prices: price_lag24 (already safe, see tests/test_no_peek.py); on the 25-hour day hours 0 to 23
    # are the 24 hours of D-1, so its 25th hour is left out
    yesterday = inputs[..., 0].copy()
    long_day = (split_samples.hours >= 0).sum(axis=1) == 25
    yesterday[long_day, 24] = np.nan
    prices = pd.DataFrame(yesterday)
    expected = {"price_d1_mean": prices.mean(axis=1), "price_d1_min": prices.min(axis=1),
                "price_d1_max": prices.max(axis=1), "price_d1_std": prices.std(axis=1)}

    for position, column in enumerate(features.PRICE_D1, start=1):
        got = inputs[:, 0, position]
        want = expected[column].to_numpy(dtype="float32")
        has_value = np.isfinite(want)
        assert has_value.mean() > 0.95 and np.allclose(got[has_value], want[has_value], rtol=1e-4, atol=1e-3), column
        # one value for the whole day
        same_all_day = np.nanmax(inputs[..., position], axis=1) == np.nanmin(inputs[..., position], axis=1)
        assert same_all_day[has_value].all(), column

    # FR on 2024-10-27 (25 hours): the mean is the mean price of 2024-10-26
    france = int(np.flatnonzero(long_day & (split_samples.zone == "FR"))[0])
    day_before = tables.nodes().query("zone == 'FR' and delivery_date == '2024-10-26'").price.mean()
    assert abs(float(inputs[france, 0, 1]) - day_before) < 1e-2

    # the table's own value includes a price of 2024-10-27 itself
    table_value = _table_values("price_d1_mean", np.array(["FR"]), split_samples.hours[france, :1])[0]
    assert abs(float(table_value) - day_before) > 1e-3


def test_lagged_exposure_is_the_exposure_24_hours_earlier() -> None:
    """The lagged constraint exposure (JAO) is the table's exposure of the same hour one day earlier."""
    split_samples = _samples()
    inputs = samples.day_inputs(split_samples, features.JAO_EXPOSURE_LAG24)
    france = _sample_row(split_samples, "FR", "2024-07-10")

    for position, column in enumerate(features.JAO_EXPOSURE):
        expected = _table_values(column, np.repeat("FR", 24), split_samples.hours[france, :24] - 24 * ONE_HOUR)
        assert np.isfinite(expected).any(), column
        assert np.array_equal(inputs[france, :24, position], expected, equal_nan=True), column


def test_cross_hour_list_is_clean() -> None:
    """The hour mixer passes information between the hours of day D, so a value observed after the cutoff in a later
    hour could leak into an earlier one. Its columns (KNOWN_AT_CUTOFF and ENGINEERED_AT_CUTOFF) hold no outcome, no
    perfect weather and no 24-hour-lag weather, and they include every column of the best model's input set."""
    readable = features.KNOWN_AT_CUTOFF + features.ENGINEERED_AT_CUTOFF
    lag24_weather = {column for column in features.OWN if column.endswith("_lag24") and not column.startswith("price")}
    unsafe = set(features.OUTCOMES) | set(features.WEATHER_PERFECT) | lag24_weather
    assert not unsafe & set(readable)

    # with mixer_inputs: all, the hour mixer reads every column of the best model's feature set
    best = features.day_d_columns("own_asof+engineered+jao_lag24+ws_lag24+gfs")
    assert set(best) <= set(readable)

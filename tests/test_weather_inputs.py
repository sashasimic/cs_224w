"""The wind and solar forecast and morning-weather inputs, as a model reads them: the stored columns of
zone_features_hourly. Run from the repository root: python -m pytest tests/test_weather_inputs.py

The columns were computed from the raw tables entsoe_wind_solar_forecast and morning_weather_gfs. That code and its
tests (every column depends on earlier hours only; the shares, capacity fractions and fleet sizes are the raw values)
are on branch experiments_windsolar. Here, with the stored table alone, we check that:
  1. samples.day_inputs returns the stored values of the best model's wind, solar and weather columns, and the
     has: flags say which zones have them
  2. a _lag24 wind and solar column is the plain column of 24 hours earlier
  3. on the 25-hour day, the last hour of a _lag24 column takes the previous hour's value, not day D's first hour
  4. the best model's input set holds no outcome and no ENTSO-E forecast of the delivery hour; the strict
     known-at-cutoff list holds none of these columns; the hour mixer's list holds all of them
"""
import numpy as np
import pandas as pd

from epgnn.data import features, samples, tables

BEST = "own_asof+engineered+jao_lag24+ws_lag24+gfs"
STORED = features.WINDSOLAR_LAG24 + features.GFS
ONE_HOUR = samples.ONE_HOUR_NS


def _stored(columns: list[str]) -> dict[str, pd.Series]:
    """The stored values of the columns, indexed by (zone, hour)."""
    table = tables.nodes()
    engineered = tables.engineered(tuple(columns))
    index = pd.MultiIndex.from_arrays([table.zone, table.ts_utc])
    return {column: pd.Series(engineered[column].to_numpy(), index=index) for column in columns}


def test_day_inputs_return_the_stored_values_and_the_flags() -> None:
    """On 2024-07-10 France's wind, solar and weather inputs are the stored values, and the has: flags match which zones
    publish a forecast (France both, CZ solar only, GB none since 2021). The morning weather is there for France and
    Austria."""
    zones = ["FR", "CZ", "GB", "AT"]
    split_samples = samples.build("val", zones)
    columns = features.day_d_columns(BEST)
    inputs = samples.day_inputs(split_samples, columns)
    stored = _stored(STORED)
    row = {zone: int(np.flatnonzero((split_samples.zone == zone) & (split_samples.day == "2024-07-10"))[0]) for zone in zones}

    # France on 2024-07-10: the inputs are the stored values
    keys = pd.MultiIndex.from_arrays([np.repeat("FR", 24), pd.to_datetime(split_samples.hours[row["FR"], :24], utc=True)])
    for column in STORED:
        assert np.array_equal(inputs[row["FR"], :24, columns.index(column)], stored[column].reindex(keys).to_numpy(), equal_nan=True), column

    # the has: flags of the solar and wind forecasts
    has_solar = columns.index(features.HAS + "ws_solar_share_lag24")
    has_wind = columns.index(features.HAS + "ws_wind_share_lag24")
    flags = {zone: (inputs[i, :24, has_solar], inputs[i, :24, has_wind]) for zone, i in row.items()}
    assert (flags["FR"][0] == 1).all() and (flags["FR"][1] == 1).all()
    assert (flags["CZ"][0] == 1).all() and (flags["CZ"][1] == 0).all()        # CZ reports no wind forecast
    assert (flags["GB"][0] == 0).all() and (flags["GB"][1] == 0).all()        # GB stopped reporting in 2021

    # the morning weather covers all 45 zones
    has_weather = columns.index(features.HAS + "gfs_wind_cf")
    assert (inputs[row["FR"], :24, has_weather] == 1).all() and (inputs[row["AT"], :24, has_weather] == 1).all()


def test_lag24_columns_are_the_plain_columns_of_24_hours_earlier() -> None:
    """For Spain, every _lag24 wind and solar column is the plain column shifted by 24 hours."""
    table = tables.nodes()
    spain = (table.zone == "ES").to_numpy()
    assert (np.diff(table.ts_utc[spain].astype("int64").to_numpy()) == ONE_HOUR).all()   # one zone: consecutive hours

    engineered = tables.engineered(tuple(features.WINDSOLAR + features.WINDSOLAR_LAG24))[spain].reset_index(drop=True)
    for column in features.WINDSOLAR:
        lagged = engineered[column + "_lag24"].to_numpy()[24:]
        plain_day_before = engineered[column].to_numpy()[:-24]
        assert np.array_equal(lagged, plain_day_before, equal_nan=True), column


def test_the_25_hour_day_does_not_read_day_d() -> None:
    """On France's 25-hour day, the last hour of every _lag24 wind and solar column repeats the hour before, instead of
    reading a value of day D."""
    split_samples = samples.build("val", ["FR"])                                # val holds 2024-10-27
    columns = features.day_d_columns(BEST)
    inputs = samples.day_inputs(split_samples, columns)
    long_day = int(np.flatnonzero(split_samples.day == "2024-10-27")[0])
    assert (split_samples.hours[long_day] >= 0).all()

    for column in features.WINDSOLAR_LAG24:
        position = columns.index(column)
        assert np.array_equal(inputs[long_day, 24, position], inputs[long_day, 23, position], equal_nan=True), column


def test_input_sets_and_cutoff_lists() -> None:
    """The best model's input set has no duplicate, no outcome and not the ENTSO-E wind and solar forecast of the
    delivery hour (most zones publish it after the cutoff), only its day-old copy (_lag24). These columns are not in the
    strict KNOWN_AT_CUTOFF list, but the hour mixer's ENGINEERED_AT_CUTOFF list holds them all. The _lag24 columns get
    the 25-hour-day fix; the GFS columns are forecasts of the hour itself, not lags, so they do not need it."""
    columns = features.day_d_columns(BEST)                                      # raises on an outcome of day D
    assert len(columns) == len(set(columns))
    assert not set(columns) & set(features.WINDSOLAR)                           # no forecast of the delivery hour

    weather_columns = set(features.WINDSOLAR_LAG24 + features.WINDSOLAR_HAS_LAG24 + features.GFS + features.GFS_HAS)
    assert weather_columns <= set(columns)
    assert not set(features.KNOWN_AT_CUTOFF) & set(STORED)
    assert weather_columns <= set(features.ENGINEERED_AT_CUTOFF)
    assert set(features.WINDSOLAR_LAG24) <= set(features.LAG24_COLUMNS)
    assert not set(features.GFS) & set(features.LAG24_COLUMNS)

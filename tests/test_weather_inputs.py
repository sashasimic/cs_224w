"""Wind and solar forecast and morning-weather inputs as a model reads them: the stored columns of zone_features_hourly.
Run from the repository root: python -m pytest tests/test_weather_inputs.py

The columns were computed from the raw tables entsoe_wind_solar_forecast and morning_weather_gfs. That code and its
tests (every column depends on earlier hours only; the shares, capacity fractions and fleet sizes are the raw values)
are on branch experiments_windsolar. Here, with the stored table alone:

  1. samples.day_inputs returns the stored values of the best model's wind/solar and weather columns, with the has: flags
  2. a _lag24 wind and solar column is the stored plain column of 24 hours earlier
  3. on the 25-hour day the last slot of a _lag24 column takes the previous slot, not day D's own first hour
  4. the input sets hold no outcome and no forecast of the delivery hour from ENTSO-E; the strict known-at-cutoff list
     holds none of these columns; the cross-hour layer's list holds all of them
"""
import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import samples as S
from epgnn.data import tables

BEST = "own_asof+engineered+jao_lag24+ws_lag24+gfs"
STORED = F.WINDSOLAR_LAG24 + F.GFS
H1 = S.HOUR_NS


def _stored(cols: list[str]) -> dict[str, pd.Series]:
    n = tables.nodes()
    t = tables.engineered(tuple(cols))
    return {c: pd.Series(t[c].to_numpy(), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])) for c in cols}


def test_day_inputs_return_the_stored_values_and_the_flags() -> None:
    s = S.build("val", ["FR", "CZ", "GB", "AT"])
    cols = F.day_d_columns(BEST)
    x = S.day_inputs(s, cols)
    ser = _stored(STORED)
    row = {z: int(np.flatnonzero((s.zone == z) & (s.day == "2024-07-10"))[0]) for z in ("FR", "CZ", "GB", "AT")}
    keys = pd.MultiIndex.from_arrays([np.repeat("FR", 24), pd.to_datetime(s.hours[row["FR"], :24], utc=True)])
    for c in STORED:
        assert np.array_equal(x[row["FR"], :24, cols.index(c)], ser[c].reindex(keys).to_numpy(), equal_nan=True), c
    hs, hw = cols.index(F.HAS + "ws_solar_share_lag24"), cols.index(F.HAS + "ws_wind_share_lag24")
    flags = {z: (x[i, :24, hs], x[i, :24, hw]) for z, i in row.items()}
    assert (flags["FR"][0] == 1).all() and (flags["FR"][1] == 1).all()
    assert (flags["CZ"][0] == 1).all() and (flags["CZ"][1] == 0).all()                 # CZ reports no wind forecast
    assert (flags["GB"][0] == 0).all() and (flags["GB"][1] == 0).all()                 # GB stopped in 2021
    g = cols.index(F.HAS + "gfs_wind_cf")
    assert (x[row["FR"], :24, g] == 1).all() and (x[row["AT"], :24, g] == 1).all()     # the weather covers all 45 zones


def test_lag24_columns_are_the_plain_columns_of_24_hours_earlier() -> None:
    n = tables.nodes()
    g = (n.zone == "ES").to_numpy()
    assert (np.diff(n.ts_utc[g].astype("int64").to_numpy()) == H1).all()               # one zone: consecutive hours
    t = tables.engineered(tuple(F.WINDSOLAR + F.WINDSOLAR_LAG24))[g].reset_index(drop=True)
    for c in F.WINDSOLAR:
        assert np.array_equal(t[c + "_lag24"].to_numpy()[24:], t[c].to_numpy()[:-24], equal_nan=True), c


def test_the_25_hour_day_does_not_read_day_d() -> None:
    s = S.build("val", ["FR"])                                                         # val holds 2024-10-27
    cols = F.day_d_columns(BEST)
    x = S.day_inputs(s, cols)
    long = int(np.flatnonzero(s.day == "2024-10-27")[0])
    assert (s.hours[long] >= 0).all()
    for c in F.WINDSOLAR_LAG24:
        j = cols.index(c)
        assert np.array_equal(x[long, 24, j], x[long, 23, j], equal_nan=True), c


def test_input_sets_and_cutoff_lists() -> None:
    for name in ("own_asof+engineered+jao_lag24+ws_lag24", "own_asof+engineered+gfs", "own_asof+engineered+jao_lag24+gfs", BEST):
        cols = F.day_d_columns(name)                                                   # raises on a day-D outcome
        assert len(cols) == len(set(cols)), name
        assert not set(cols) & set(F.WINDSOLAR), name                                  # no forecast of the delivery hour
    best = set(F.day_d_columns(BEST))
    assert set(F.WINDSOLAR_LAG24 + F.WINDSOLAR_HAS_LAG24 + F.GFS + F.GFS_HAS) <= best
    assert not set(F.KNOWN_AT_CUTOFF) & set(STORED)
    assert set(F.WINDSOLAR_LAG24 + F.WINDSOLAR_HAS_LAG24 + F.GFS + F.GFS_HAS) <= set(F.ENGINEERED_AT_CUTOFF)
    assert set(F.WINDSOLAR_LAG24) <= set(F.LAG24_COLUMNS) and not set(F.GFS) & set(F.LAG24_COLUMNS)

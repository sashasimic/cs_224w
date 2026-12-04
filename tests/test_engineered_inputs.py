"""Engineered day-D inputs from zone_features_hourly: nothing in them may come from after the cutoff.
Run from the repository root: python -m pytest tests/test_engineered_inputs.py

The columns are computed by epgnn.pipeline on branch skl, so they cannot be rebuilt here from a table whose
future has been destroyed. Each group is checked against the node table instead:
  1. on an ordinary day the inputs are the engineered table's values, and the old inputs are unchanged
  2. cutoff-safe weather is the observation 24 h back where that hour was over by the cutoff, else 48 h back
  3. on the 25-hour day every 24-hour-lag column takes the previous slot's value in the last slot
  4. yesterday's price statistics are statistics of prices before day D, also on the 25-hour day
  5. the lagged JAO exposure is the exposure 24 hours earlier
  6. the list the cross-hour layer may read holds no outcome and no weather observed after the cutoff
"""
import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import samples as S
from epgnn.data import tables

ZONES = ["FR", "DE_LU", "PL", "ES"]
SPLIT = "val"            # Apr 2024 - Mar 2025: holds the 25-hour day 2024-10-27 and the 23-hour day 2025-03-30
ALL = F.FEATURE_SETS["own_asof+engineered+jao_lag24"] + F.JAO_EXPOSURE + [F.HAS + F.JAO_EXPOSURE[0]]
H1 = S.HOUR_NS


def _samples() -> S.Samples:
    return S.build(SPLIT, ZONES)


def _lookup(col: str, zone: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Values of a node-table or engineered column at (zone, hour); NaN where there is no such row."""
    n = tables.nodes()
    src = n[col] if col in n.columns else tables.engineered((col,))[col]
    ser = pd.Series(src.to_numpy(dtype="float32"), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc]))
    keys = pd.MultiIndex.from_arrays([zone, pd.to_datetime(hours, utc=True)])
    return ser.reindex(keys).to_numpy()


def test_inputs_are_the_table_values_on_an_ordinary_day() -> None:
    s = _samples()
    x = S.day_inputs(s, ALL)
    i = int(np.flatnonzero((s.zone == "FR") & (s.day == "2024-07-10"))[0])
    for j, c in enumerate(ALL):
        want = _lookup(c[len(F.HAS):] if c.startswith(F.HAS) else c, np.repeat("FR", 24), s.hours[i, :24])
        want = np.isfinite(want).astype("float32") if c.startswith(F.HAS) else want
        assert np.array_equal(x[i, :24, j], want, equal_nan=True), c
    assert np.isnan(x[i, 24]).all()                                         # a 24-hour day has no 25th slot
    assert (x[i, :24, ALL.index(F.HAS + "jao_n_exposed")] == 1).all()       # FR is a Core zone, 2024 is after go-live
    es = int(np.flatnonzero((s.zone == "ES") & (s.day == "2024-07-10"))[0])
    assert (x[es, :24, ALL.index(F.HAS + "jao_n_exposed")] == 0).all()      # ES is outside Core
    own = S.day_inputs(s, F.OWN)                                            # the old feature set, same path
    for j, c in enumerate(F.OWN):
        assert np.array_equal(own[i, :24, j], _lookup(c, np.repeat("FR", 24), s.hours[i, :24]), equal_nan=True), c


def test_asof_weather_was_observed_by_the_cutoff() -> None:
    s = _samples()
    x = S.day_inputs(s, F.WEATHER_ASOF)
    cutoff = (pd.DatetimeIndex(pd.to_datetime(s.day, utc=True)) - pd.Timedelta(days=1) + pd.Timedelta(hours=S.CUTOFF_UTC)).asi8
    r, c = np.nonzero(s.hours >= 0)
    t = s.hours[r, c]
    source = np.where(t - 24 * H1 <= cutoff[r], t - 24 * H1, t - 48 * H1)   # the hour the value must come from
    assert (source <= cutoff[r]).all() and (t - 24 * H1 > cutoff[r]).any() and (t - 24 * H1 <= cutoff[r]).any()
    for j, col in enumerate(F.WEATHER_ASOF):
        want = _lookup(col[:-len("_asof")], s.zone[r], source)
        assert np.isfinite(want).mean() > 0.99 and np.array_equal(x[r, c, j], want, equal_nan=True), col


def test_lag24_columns_do_not_read_day_d_on_the_25_hour_day() -> None:
    s = _samples()
    cols = F.LAG24_COLUMNS + [F.HAS + F.JAO_EXPOSURE_LAG24[0]]
    x = S.day_inputs(s, cols)
    rows, slots = np.nonzero((s.hours >= 0) & (s.hours - 24 * H1 >= s.hours[:, :1]))
    assert len(rows) == len(ZONES) and (slots == 24).all(), "expected one 25-hour day per zone"
    assert np.array_equal(x[rows, slots], x[rows, slots - 1], equal_nan=True)
    for j, c in enumerate(F.LAG24_COLUMNS):                                 # and the table's own value there is day D's
        raw = _lookup(c, s.zone[rows], s.hours[rows, slots])
        both = np.isfinite(raw) & np.isfinite(x[rows, slots, j])
        if c.startswith("price") or c.startswith("europe") or c.startswith("nb_"):
            assert both.any() and not np.allclose(raw[both], x[rows, slots, j][both]), c


def test_yesterdays_price_statistics_use_only_prices_before_day_d() -> None:
    s = _samples()
    x = S.day_inputs(s, ["price_lag24"] + F.PRICE_D1)
    lag = x[..., 0].copy()                                   # guarded: no slot reads day D (tests/test_no_peek.py)
    long = (s.hours >= 0).sum(axis=1) == 25
    lag[long, 24] = np.nan                                   # on the 25-hour day slots 0..23 are the 24 hours of D-1
    p = pd.DataFrame(lag)
    want = {"price_d1_mean": p.mean(axis=1), "price_d1_min": p.min(axis=1), "price_d1_max": p.max(axis=1), "price_d1_std": p.std(axis=1)}
    for j, c in enumerate(F.PRICE_D1, start=1):
        got, w = x[:, 0, j], want[c].to_numpy(dtype="float32")
        ok = np.isfinite(w)
        assert ok.mean() > 0.95 and np.allclose(got[ok], w[ok], rtol=1e-4, atol=1e-3), c
        assert (np.nanmax(x[..., j], axis=1) == np.nanmin(x[..., j], axis=1))[ok].all(), c     # one value per day
    i = int(np.flatnonzero(long & (s.zone == "FR"))[0])      # FR on 2024-10-27: the mean is the mean price of 2024-10-26
    day_before = tables.nodes().query("zone == 'FR' and delivery_date == '2024-10-26'").price.mean()
    assert abs(float(x[i, 0, 1]) - day_before) < 1e-2
    table = _lookup("price_d1_mean", np.array(["FR"]), s.hours[i, :1])[0]
    assert abs(float(table) - day_before) > 1e-3             # the table's own value includes a price of 2024-10-27


def test_lagged_exposure_is_the_exposure_24_hours_earlier() -> None:
    s = _samples()
    x = S.day_inputs(s, F.JAO_EXPOSURE_LAG24)
    i = int(np.flatnonzero((s.zone == "FR") & (s.day == "2024-07-10"))[0])
    for j, c in enumerate(F.JAO_EXPOSURE):
        want = _lookup(c, np.repeat("FR", 24), s.hours[i, :24] - 24 * H1)
        assert np.isfinite(want).any() and np.array_equal(x[i, :24, j], want, equal_nan=True), c


def test_cross_hour_list_is_clean() -> None:
    readable = F.KNOWN_AT_CUTOFF + F.ENGINEERED_AT_CUTOFF
    unsafe = set(F.OUTCOMES) | set(F.WEATHER_PERFECT) | {c for c in F.OWN if c.endswith("_lag24") and not c.startswith("price")}
    assert not unsafe & set(readable)
    for name in ("own_asof", "own_asof+engineered", "own_asof+engineered+jao_lag24", "own_asof+engineered+jao_day"):
        assert set(F.day_d_columns(name)) <= set(readable), name            # with mixer_inputs: all it reads every column

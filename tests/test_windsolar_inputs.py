"""Wind and solar forecast inputs (epgnn.data.windsolar): what they are and that nothing in them comes from later hours.
Run from the repository root: python -m pytest tests/test_windsolar_inputs.py

The columns are stored in zone_features_hourly from v1.1. Tests 3 and 4 check the calculation; test 5 checks that
what a model is given, read from the stored table, is that calculation.

  1. every column of an hour depends on that hour and earlier hours only: changing the future changes nothing before it
  2. a type without a value counts as zero in the total as long as the other type has one; with neither, the row is missing
  3. on the real tables a share is the raw MW over the node table's load forecast, and Germany before the split is DE-AT-LU
  4. a _lag24 column is the plain column 24 hours earlier, and the week change is the difference to 168 hours earlier
  5. samples.day_inputs returns these values, the has: flags, and on the 25-hour day the previous slot for _lag24 columns
  6. the feature sets hold no outcome, and the strict known-at-cutoff list holds no wind or solar column
"""
import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import samples as S
from epgnn.data import tables
from epgnn.data import windsolar as WS
from epgnn.paths import dataset_path

ALL = F.WINDSOLAR + F.WINDSOLAR_LAG24
H1 = S.HOUR_NS


def _toy(seed: int = 0, hours: int = 24 * 420, zones: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    load = 1000 + 300 * rng.random((hours, zones))
    solar = 200 * rng.random((hours, zones))
    wind = 400 * rng.random((hours, zones))
    solar[rng.random((hours, zones)) < 0.05] = np.nan
    wind[rng.random((hours, zones)) < 0.05] = np.nan
    adj = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=bool)
    return solar, wind, load, adj


def test_no_column_reads_a_later_hour() -> None:
    solar, wind, load, adj = _toy()
    base = WS.compute(solar, wind, load, adj)
    cut = 24 * 400
    s2, w2, l2 = solar.copy(), wind.copy(), load.copy()
    s2[cut:], w2[cut:], l2[cut:] = 9e5, np.nan, 7.0                       # a different future from hour `cut` on
    other = WS.compute(s2, w2, l2, adj)
    for c in ALL:
        assert np.array_equal(base[c][:cut], other[c][:cut], equal_nan=True), c
        assert not np.array_equal(base[c][cut:], other[c][cut:], equal_nan=True), c      # and the change is seen after it


def test_a_missing_type_counts_as_zero_and_two_missing_types_as_missing() -> None:
    hours = WS.NORMAL_LOAD_MIN + 48
    load = np.full((hours, 2), 1000.0)
    solar = np.full((hours, 2), 100.0)
    wind = np.full((hours, 2), 300.0)
    t = hours - 1
    solar[t, 0] = np.nan                                                 # zone 0: wind only at the last hour
    solar[t - 1, 1] = wind[t - 1, 1] = np.nan                            # zone 1: nothing an hour earlier
    out = WS.compute(solar, wind, load, np.array([[0, 1], [1, 0]], dtype=bool))
    assert np.isnan(out["ws_solar_share"][t, 0]) and out["ws_wind_share"][t, 0] == 0.3
    assert np.isclose(out["ws_residual_rel"][t, 0], (1000 - 300) / 1000)          # R = wind alone
    assert np.isclose(out["ws_residual_rel"][t - 2, 0], (1000 - 400) / 1000)      # R = solar + wind
    for c in ("ws_solar_share", "ws_wind_share", "ws_residual_rel", "ws_res_share_wk_change"):
        assert np.isnan(out[c][t - 1, 1]), c
    assert np.isnan(out["ws_nb_res_share"][t - 1, 0])                    # zone 0's only neighbour has nothing
    assert np.isclose(out["ws_europe_res_share"][t - 1, 0], 400 / 1000)  # Europe: the zones that do have a value
    assert np.isclose(out["ws_nb_res_share"][t, 1], 0.3)                 # zone 1's neighbour is zone 0: wind alone


def _raw(area: str, hour: str) -> pd.Series:
    raw = pd.read_parquet(dataset_path("entsoe_wind_solar_forecast", "entsoe_wind_solar_forecast.parquet"),
                          filters=[("AreaName", "==", area), ("DeliveryHourUTC", "==", pd.Timestamp(hour, tz="UTC"))])
    assert len(raw) == 1
    return raw.iloc[0]


def _row(zone: str, hour: str) -> pd.Series:
    n = tables.nodes()
    i = int(np.flatnonzero((n.zone == zone).to_numpy() & (n.ts_utc == pd.Timestamp(hour, tz="UTC")).to_numpy())[0])
    return pd.concat([n.iloc[i][["load_fc"]], WS.table().iloc[i]])


def test_shares_are_raw_mw_over_the_load_forecast() -> None:
    r, x = _raw("France (FR)", "2025-07-15 11:00"), _row("FR", "2025-07-15 11:00")
    wind = r.WindOnshoreForecastMW + r.WindOffshoreForecastMW
    assert np.isclose(x.ws_solar_share, r.SolarForecastMW / x.load_fc, rtol=1e-5)
    assert np.isclose(x.ws_wind_share, wind / x.load_fc, rtol=1e-5)
    assert x.ws_residual_rel < 1 and 0 < x.ws_europe_res_share < 1


def test_germany_before_the_split_reads_de_at_lu() -> None:
    before, after = "2018-06-15 11:00", "2019-06-15 11:00"
    assert np.isclose(_row("DE_LU", before).ws_solar_share, _raw("DE-AT-LU", before).SolarForecastMW / _row("DE_LU", before).load_fc, rtol=1e-5)
    assert np.isclose(_row("DE_LU", after).ws_solar_share, _raw("DE-LU", after).SolarForecastMW / _row("DE_LU", after).load_fc, rtol=1e-5)


def test_lags_are_the_plain_columns_of_earlier_hours() -> None:
    n = tables.nodes()
    t = WS.table()
    g = (n.zone == "ES").to_numpy()
    x = t[g].reset_index(drop=True)                                      # one zone: consecutive hours
    assert (np.diff(n.ts_utc[g].astype("int64").to_numpy()) == H1).all()
    for c in F.WINDSOLAR:
        assert np.array_equal(x[c + "_lag24"].to_numpy()[24:], x[c].to_numpy()[:-24], equal_nan=True), c
    share = (x.ws_solar_share.fillna(0) + x.ws_wind_share.fillna(0)).where(x.ws_solar_share.notna() | x.ws_wind_share.notna()).to_numpy()
    want = share[168:] - share[:-168]
    got = x.ws_res_share_wk_change.to_numpy()[168:]
    ok = np.isfinite(want) & np.isfinite(got) & (np.abs(want) < WS.SHARE_CLIP)
    assert ok.sum() > 50_000 and np.allclose(got[ok], want[ok], atol=1e-5)


def test_day_inputs_return_the_values_the_flags_and_the_25_hour_rule() -> None:
    s = S.build("val", ["FR", "CZ", "GB"])                               # val holds the 25-hour day 2024-10-27
    cols = F.FEATURE_SETS["own_asof+engineered+jao_lag24+ws_day"] + F.WINDSOLAR_LAG24
    x = S.day_inputs(s, cols)
    n = tables.nodes()
    ser = {c: pd.Series(WS.table()[c].to_numpy(), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])) for c in ALL}
    i = int(np.flatnonzero((s.zone == "FR") & (s.day == "2024-07-10"))[0])
    keys = pd.MultiIndex.from_arrays([np.repeat("FR", 24), pd.to_datetime(s.hours[i, :24], utc=True)])
    for c in ALL:
        assert np.array_equal(x[i, :24, cols.index(c)], ser[c].reindex(keys).to_numpy(), equal_nan=True), c
    flag = {z: x[int(np.flatnonzero((s.zone == z) & (s.day == "2024-07-10"))[0]), :24] for z in ("FR", "CZ", "GB")}
    hs, hw = cols.index(F.HAS + "ws_solar_share"), cols.index(F.HAS + "ws_wind_share")
    assert (flag["FR"][:, hs] == 1).all() and (flag["FR"][:, hw] == 1).all()
    assert (flag["CZ"][:, hs] == 1).all() and (flag["CZ"][:, hw] == 0).all()        # CZ reports no wind forecast
    assert (flag["GB"][:, hs] == 0).all() and (flag["GB"][:, hw] == 0).all()        # GB stopped in 2021
    long = int(np.flatnonzero((s.zone == "FR") & (s.day == "2024-10-27"))[0])
    assert (s.hours[long] >= 0).all()
    for c in F.WINDSOLAR_LAG24:
        j = cols.index(c)
        assert np.array_equal(x[long, 24, j], x[long, 23, j], equal_nan=True), c    # not day D's own first hour


def test_feature_sets_hold_no_outcome_and_the_strict_list_no_forecast() -> None:
    for name in ("own_asof+engineered+ws_day", "own_asof+engineered+ws_lag24", "own_asof+engineered+jao_lag24+ws_day",
                 "own_asof+engineered+jao_lag24+ws_lag24"):
        cols = F.day_d_columns(name)
        assert len(cols) == len(set(cols)), name
        day = [c for c in cols if c in F.WINDSOLAR or c in F.WINDSOLAR_HAS]
        lag = [c for c in cols if c in F.WINDSOLAR_LAG24 or c in F.WINDSOLAR_HAS_LAG24]
        assert (len(day), len(lag)) == ((8, 0) if name.endswith("ws_day") else (0, 8)), name
    assert not set(F.KNOWN_AT_CUTOFF) & set(ALL)                          # the unconditional list stays without them
    assert set(F.WINDSOLAR_LAG24) <= set(F.LAG24_COLUMNS)

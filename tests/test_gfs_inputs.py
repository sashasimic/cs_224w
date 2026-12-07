"""Morning-weather inputs (epgnn.data.gfs): what they are, what they may depend on, and that a model is given the stored values.
Run from the repository root: python -m pytest tests/test_gfs_inputs.py

  1. every column of an hour depends on the GFS forecast and the load forecast of that hour and earlier hours, and on
     ENTSO-E's published wind and solar forecasts only from 48 hours earlier and before
  2. the fleet size is the ratio of the two sums over the past year, and needs 30 days of pairs
  3. on the real tables (raw table v1.1, all 45 zones) the capacity fractions are the raw table's values, for a zone of
     Arsen's first ten and for the others, and nothing has a value before May 2021
  4. samples.day_inputs returns these values from the stored table, with the has: flag
  5. the feature sets hold no outcome, and the columns are in the list the cross-hour layer may read
"""
import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import gfs as G
from epgnn.data import samples as S
from epgnn.data import tables
from epgnn.paths import dataset_path


def _toy(seed: int = 0, hours: int = 24 * 420, zones: int = 4):
    rng = np.random.default_rng(seed)
    load = 1000 + 300 * rng.random((hours, zones))
    wind_cf, solar_cf = rng.random((hours, zones)), rng.random((hours, zones))
    wind_mw, solar_mw = 800 * wind_cf * (0.8 + 0.4 * rng.random((hours, zones))), 500 * solar_cf * (0.8 + 0.4 * rng.random((hours, zones)))
    temp = 10 + 5 * rng.standard_normal((hours, zones))
    adj = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=bool)
    return temp, wind_cf, solar_cf, wind_mw, solar_mw, load, adj


def test_no_column_reads_a_later_hour_and_published_forecasts_enter_two_days_late() -> None:
    temp, wind_cf, solar_cf, wind_mw, solar_mw, load, adj = _toy()
    base = G.compute(temp, wind_cf, solar_cf, wind_mw, solar_mw, load, adj)
    cut = 24 * 400
    t2, w2, s2, l2 = temp.copy(), wind_cf.copy(), solar_cf.copy(), load.copy()
    t2[cut:], w2[cut:], s2[cut:], l2[cut:] = 99.0, 0.01, 0.9, 7.0             # another weather and load future from `cut` on
    wm, sm = wind_mw.copy(), solar_mw.copy()
    wm[cut - G.FLEET_LAG + 1:], sm[cut - G.FLEET_LAG + 1:] = 9e5, 9e5         # other published forecasts from 47 hours before `cut` on
    other = G.compute(t2, w2, s2, wm, sm, l2, adj)
    for c in F.GFS:
        assert np.array_equal(base[c][:cut], other[c][:cut], equal_nan=True), c
        assert not np.array_equal(base[c][cut:], other[c][cut:], equal_nan=True), c


def test_fleet_size_is_the_ratio_of_sums_over_the_past_year() -> None:
    hours = G.FLEET_MIN + G.FLEET_LAG + 10
    cf = np.linspace(0.1, 0.9, hours)[:, None]
    k = G.fleet(1000.0 * cf, cf)
    assert np.isnan(k[:G.FLEET_MIN + G.FLEET_LAG - 1]).all()                 # fewer than 30 days of pairs, 48 hours back
    assert np.allclose(k[G.FLEET_MIN + G.FLEET_LAG - 1:], 1000.0)
    mw = 1000.0 * cf
    mw[-1] = 5e6                                                             # the newest published value is not used yet
    assert np.allclose(G.fleet(mw, cf)[-1], 1000.0)


def test_capacity_fractions_are_the_raw_values_for_every_zone() -> None:
    when = pd.Timestamp("2025-07-15 11:00", tz="UTC")
    raw = pd.read_parquet(dataset_path("morning_weather_gfs", "morning_weather.parquet"), filters=[("ts_utc", "==", when)],
                          columns=["ts_utc", "zone", "wind_power_proxy", "solar_power_proxy", "temperature_2m"]).set_index("zone")
    assert len(raw) == 45                                                    # the pinned raw table is v1.1: every zone
    n = tables.nodes()
    t = G.table()
    at = lambda z: t.iloc[int(np.flatnonzero((n.zone == z).to_numpy() & (n.ts_utc == when).to_numpy())[0])]   # noqa: E731
    for z in ("FR", "AT", "SE_1", "IT_SICI"):                                # one of Arsen's first ten, and three of the others
        x, r = at(z), raw.loc[z]
        assert np.isclose(x.gfs_wind_cf, r.wind_power_proxy, rtol=1e-5, atol=1e-7) and np.isclose(x.gfs_solar_cf, r.solar_power_proxy, rtol=1e-5), z
        assert np.isclose(x.gfs_temp, r.temperature_2m, rtol=1e-5), z
        assert np.isfinite(x.gfs_nb_res_share) and np.isfinite(x.gfs_europe_res_share), z
    fr = at("FR")
    assert 0 < fr.gfs_solar_share < 2 and fr.gfs_residual_rel < 1
    assert np.isnan(t[(n.ts_utc < pd.Timestamp("2021-05-01", tz="UTC")).to_numpy()].gfs_wind_cf).all()


def test_day_inputs_return_the_stored_values_and_the_flag() -> None:
    s = S.build("val", ["FR", "AT"])
    cols = F.FEATURE_SETS["own_asof+engineered+jao_lag24+gfs"]
    x = S.day_inputs(s, cols)
    n = tables.nodes()
    ser = {c: pd.Series(G.table()[c].to_numpy(), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])) for c in F.GFS}
    i = int(np.flatnonzero((s.zone == "FR") & (s.day == "2024-07-10"))[0])
    keys = pd.MultiIndex.from_arrays([np.repeat("FR", 24), pd.to_datetime(s.hours[i, :24], utc=True)])
    for c in F.GFS:                                                          # the stored table is the fresh calculation
        assert np.array_equal(x[i, :24, cols.index(c)], ser[c].reindex(keys).to_numpy(), equal_nan=True), c
    flag = cols.index(F.HAS + "gfs_wind_cf")
    at = int(np.flatnonzero((s.zone == "AT") & (s.day == "2024-07-10"))[0])
    assert (x[i, :24, flag] == 1).all() and (x[at, :24, flag] == 1).all()        # Austria has the weather too from raw v1.1


def test_feature_sets_and_the_list_for_the_cross_hour_layer() -> None:
    for name in ("own_asof+engineered+gfs", "own_asof+engineered+jao_lag24+gfs", "own_asof+engineered+jao_lag24+ws_lag24+gfs"):
        cols = F.day_d_columns(name)
        assert len(cols) == len(set(cols)) and set(F.GFS + F.GFS_HAS) <= set(cols), name
        assert not set(cols) & set(F.WINDSOLAR), name                        # none of them uses ENTSO-E's forecast of the delivery hour
    assert set(F.GFS + F.GFS_HAS) <= set(F.ENGINEERED_AT_CUTOFF)
    assert not set(F.GFS) & set(F.LAG24_COLUMNS)

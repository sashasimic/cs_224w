"""The morning weather forecast as zone inputs (NOAA GFS, dataset morning_weather_gfs, Arsen's build).

The raw table gives, from May 2021, the forecast of the GFS run that starts at 00:00 UTC on D-1 for every hour of
delivery day D: temperature, and a wind and a solar generation estimate as fractions of capacity (generic power
curves at six points per zone). v1.0 of the table holds ten zones (DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM);
v1.1 holds all 45, from the same script, archive snapshot and geography file. This module reads whichever is pinned.

Timing. That run starts ten hours before the project's cutoff, so these are forecasts of the delivery hour itself
that exist at the cutoff. The table records only the start of the run, so the publication was checked against the
upload times in NOAA's public archive (scripts/datasets/check_gfs_publication.py): of the 1,978 runs behind the
table, 1,976 were uploaded within 6.8 hours of their start (median 3.8) and two after the cutoff, 14 June 2021 and
30 November 2022, both in the training period. Their delivery days are kept.

A fraction of capacity cannot be compared with load. To turn it into megawatts each zone's fleet size is taken from
the past: over the previous 365 days, ending 48 hours before the hour, the ratio of ENTSO-E's published wind (solar)
forecast in MW to the GFS wind (solar) fraction. Those published forecasts are at least two days old when they are
used, so they are known at the cutoff. With S and W the solar and wind estimates in MW, L the day-ahead load forecast
and R = S + W:

  gfs_temp                  forecast temperature, degrees Celsius
  gfs_wind_cf               wind estimate as a fraction of capacity
  gfs_solar_cf              solar estimate as a fraction of capacity
  gfs_solar_share           S / L
  gfs_wind_share            W / L
  gfs_residual_rel          (L - R) / the zone's mean load forecast over the previous 365 days
  gfs_res_share_wk_change   R / L minus the same ratio 168 hours earlier
  gfs_nb_res_share          mean of R / L over the linked zones that have a value
  gfs_europe_res_share      sum of R over sum of L across the zones that have a value at that hour

The first three are NaN before May 2021 and for a zone the raw table does not hold (35 zones with v1.0, none with
v1.1). The next four also need a fleet size: a type whose fleet size cannot be estimated (no ENTSO-E forecast in the
past year) counts as 0 in R as long as the other type has one, and a zone with neither has no MW columns. The last
two give every zone a forward-looking number from its neighbours and from all zones with a value. The 0/1 input
has:gfs_wind_cf (features.HAS) says whether the zone has GFS data. Ratios are cut at +-5.

Where they live. The nine columns are stored in zone_features_hourly (v1.3: built from raw v1.0, ten zones; v1.4:
built from raw v1.1, all 45 zones) and models read them from there (tables.engineered). This module is how they are
computed: scripts/datasets/add_gfs_to_zone_features.py writes table() into that table.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import tables
from epgnn.data import windsolar as WS
from epgnn.paths import dataset_path

FLEET_HOURS = 8760          # the fleet size is estimated over the previous 365 days ...
FLEET_MIN = 720             # ... needs 30 days of pairs ...
FLEET_LAG = 48              # ... and ends 48 hours before the hour, so only published forecasts of D-2 and earlier enter


def fleet(mw: np.ndarray, cf: np.ndarray) -> np.ndarray:
    """MW per unit of capacity fraction for each hour and zone: sum of the published forecast over sum of the GFS
    fraction, over the FLEET_HOURS hours that end FLEET_LAG hours before the hour. NaN without FLEET_MIN pairs."""
    both = np.isfinite(mw) & np.isfinite(cf)
    roll = lambda x: pd.DataFrame(x).rolling(FLEET_HOURS, min_periods=1).sum().to_numpy()      # noqa: E731
    a, b, n = roll(np.where(both, mw, 0.0)), roll(np.where(both, cf, 0.0)), roll(both.astype("float64"))
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where((n >= FLEET_MIN) & (b > 0), a / b, np.nan)
    return WS.shift(k, FLEET_LAG)


def compute(temp: np.ndarray, wind_cf: np.ndarray, solar_cf: np.ndarray, wind_mw: np.ndarray, solar_mw: np.ndarray,
            load: np.ndarray, adj: np.ndarray) -> dict[str, np.ndarray]:
    """The columns of the module doc from (hours, zones) matrices on a complete hourly grid. `wind_mw` and `solar_mw`
    are ENTSO-E's published forecasts (used only through fleet()); `adj[i, j]` is True where zone j is linked to
    zone i. Row t of every output depends on rows <= t of the GFS and load inputs and rows <= t - 48 of the MW inputs."""
    load = np.where(load > 0, load, np.nan)
    w = wind_cf * fleet(wind_mw, wind_cf)
    s = solar_cf * fleet(solar_mw, solar_cf)
    res = np.where(np.isfinite(w) | np.isfinite(s), np.nan_to_num(w) + np.nan_to_num(s), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        res_share = res / load
        normal = pd.DataFrame(load).rolling(WS.NORMAL_LOAD_HOURS, min_periods=WS.NORMAL_LOAD_MIN).mean().to_numpy()
        ok = np.isfinite(res_share)
        nb = (np.nan_to_num(res_share) @ adj.T.astype("float64")) / (ok @ adj.T.astype("float64"))
        europe = np.where(ok, res, 0.0).sum(1) / np.where(ok, load, 0.0).sum(1)
        ratios = {"gfs_solar_share": s / load, "gfs_wind_share": w / load, "gfs_residual_rel": (load - res) / normal,
                  "gfs_res_share_wk_change": res_share - WS.shift(res_share, 168),
                  "gfs_nb_res_share": np.where(np.isfinite(nb), nb, np.nan),
                  "gfs_europe_res_share": np.repeat(np.where(np.isfinite(europe), europe, np.nan)[:, None], load.shape[1], axis=1)}
    out = {"gfs_temp": temp, "gfs_wind_cf": wind_cf, "gfs_solar_cf": solar_cf,
           **{k: np.clip(v, -WS.SHARE_CLIP, WS.SHARE_CLIP) for k, v in ratios.items()}}
    assert list(out) == F.GFS
    return out


def grids() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(GFS and ENTSO-E matrices, load, adj, hour index of each node row, zone index of each node row) on the hourly
    grid of the node table, zones in tables.zones() order."""
    solar_mw, wind_mw, load, adj, hi, zc = WS.grids()
    n = tables.nodes()
    zi = {z: i for i, z in enumerate(tables.zones())}
    t0 = n.ts_utc.min()
    g = pd.read_parquet(dataset_path("morning_weather_gfs", "morning_weather.parquet"),
                        columns=["ts_utc", "zone", "temperature_2m", "wind_power_proxy", "solar_power_proxy"])
    rh = ((g.ts_utc.dt.as_unit("ns") - t0) // pd.Timedelta(hours=1)).to_numpy()
    keep = g.zone.isin(zi).to_numpy() & (rh >= 0) & (rh < load.shape[0])
    rh, rz = rh[keep], g.zone[keep].map(zi).to_numpy()
    m = {"wind_mw": wind_mw, "solar_mw": solar_mw}
    for k, c in (("temp", "temperature_2m"), ("wind_cf", "wind_power_proxy"), ("solar_cf", "solar_power_proxy")):
        m[k] = np.full(load.shape, np.nan)
        m[k][rh, rz] = g.loc[keep, c].to_numpy(dtype="float64")
    return m, load, adj, hi, zc


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """The nine columns (features.GFS) computed afresh, in the row order of tables.nodes(), float32. For the build
    script and the tests; models read the stored columns instead. Needs the raw tables pinned: morning_weather_gfs
    (v1.1 for all 45 zones) and entsoe_wind_solar_forecast."""
    m, load, adj, hi, zc = grids()
    cols = compute(m["temp"], m["wind_cf"], m["solar_cf"], m["wind_mw"], m["solar_mw"], load, adj)
    return pd.DataFrame({k: v[hi, zc].astype("float32") for k, v in cols.items()})

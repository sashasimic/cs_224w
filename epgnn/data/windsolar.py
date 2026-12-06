"""Day-ahead wind and solar forecasts as zone inputs (ENTSO-E item 14.1.D, dataset entsoe_wind_solar_forecast).

The raw table gives, per area and hour, the operator's forecast of solar, onshore wind and offshore wind
generation in MW. MW cannot be compared across zones (the inputs get one z-score per column over all zones),
so the columns here are shares and relative levels. With S the solar forecast, W onshore plus offshore wind,
L the day-ahead load forecast of the node table, and R = S + W:

  ws_solar_share           S / L
  ws_wind_share            W / L
  ws_residual_rel          (L - R) / the zone's mean load forecast over the previous 365 days: how much load
                           is left for other generation, relative to the zone's normal load
  ws_res_share_wk_change   R / L minus the same ratio 168 hours earlier (the target is a change on last week)
  ws_nb_res_share          mean of R / L over the zones linked to this one by an interconnector
  ws_europe_res_share      sum of R over sum of L across all zones that have both at that hour

and the same six with `_lag24`: the value of 24 hours earlier.

Where they live. The twelve columns are stored in zone_features_hourly from v1.1, next to the other zone
features, and models read them from there (tables.engineered). This module is how they are computed:
scripts/datasets/add_windsolar_to_zone_features.py appends table() to v1.0 of that table.

Missing values. A type that has no value at an hour counts as 0 in R as long as the other type has one; the
0/1 inputs has:ws_solar_share and has:ws_wind_share (features.HAS) tell the model which types are in it. If
neither type has a value, every column of that zone and hour is NaN, except the Europe share. Hours the raw
table marks invalid (a negative or extreme value) are treated as missing. Nothing is filled.

Every column of an hour is computed from values of that hour or earlier, never from later ones
(tests/test_windsolar_inputs.py changes the future and checks).

Timing: read this before using the plain columns. ENTSO-E must publish the forecast of delivery day D "no later than
18.00 Brussels time" on D-1 (Detailed Data Descriptions, 14.1.d). The project's cutoff is 10:00 UTC on D-1, so
the plain columns, the forecast for the delivery hour itself, are NOT guaranteed to exist at the cutoff, and the
API that the raw table comes from returns the latest revision of a value with no publication time. A run that
uses them is conditional on on-time publication, like the day-D JAO exposure. The `_lag24` columns describe
D-1, whose forecast was due on the evening of D-2: known at the cutoff if the operators met the deadline.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from epgnn import zones as Z
from epgnn.data import features as F
from epgnn.data import tables
from epgnn.paths import dataset_path

NORMAL_LOAD_HOURS = 8760        # window of the zone's "normal" load: the previous 365 days
NORMAL_LOAD_MIN = 720           # ... and it needs 30 days of load forecasts before it has a value
SHARE_CLIP = 5.0                # R / L and the like are cut at +-5 (a tiny load forecast would otherwise give thousands)
RAW = ["SolarForecastMW", "WindOnshoreForecastMW", "WindOffshoreForecastMW"]
NAME_TO_ZONE = {**Z.ENTSOE_NAME_TO_ZONE, "Bosnia and Herz. (BA)": "BA"}       # BA has no price series, so zones.py omits it


def shift(x: np.ndarray, k: int) -> np.ndarray:
    """Rows moved down by k hours: row t holds the value of t - k; the first k rows are NaN."""
    out = np.full_like(x, np.nan)
    out[k:] = x[:-k]
    return out


def compute(solar: np.ndarray, wind: np.ndarray, load: np.ndarray, adj: np.ndarray) -> dict[str, np.ndarray]:
    """The columns of the module doc from (hours, zones) matrices on a complete hourly grid. `adj[i, j]` is
    True where zone j is linked to zone i. Row t of every output depends on rows <= t of the inputs only."""
    load = np.where(load > 0, load, np.nan)
    has_s, has_w = np.isfinite(solar), np.isfinite(wind)
    res = np.where(has_s | has_w, np.nan_to_num(solar) + np.nan_to_num(wind), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        res_share = res / load
        normal = pd.DataFrame(load).rolling(NORMAL_LOAD_HOURS, min_periods=NORMAL_LOAD_MIN).mean().to_numpy()
        ok = np.isfinite(res_share)
        nb = (np.nan_to_num(res_share) @ adj.T.astype("float64")) / (ok @ adj.T.astype("float64"))
        europe = np.where(ok, res, 0.0).sum(1) / np.where(ok, load, 0.0).sum(1)
        out = {"ws_solar_share": solar / load, "ws_wind_share": wind / load, "ws_residual_rel": (load - res) / normal,
               "ws_res_share_wk_change": res_share - shift(res_share, 168),
               "ws_nb_res_share": np.where(np.isfinite(nb), nb, np.nan),
               "ws_europe_res_share": np.repeat(np.where(np.isfinite(europe), europe, np.nan)[:, None], load.shape[1], axis=1)}
    out = {k: np.clip(v, -SHARE_CLIP, SHARE_CLIP) for k, v in out.items()}
    out.update({f"{k}_lag24": shift(v, 24) for k, v in list(out.items())})
    assert list(out) == F.WINDSOLAR + F.WINDSOLAR_LAG24
    return out


def zone_of(name: pd.Series, ts: pd.Series) -> pd.Series:
    """Project zone of each raw row: zones.zone_of (with the German splice) plus Bosnia."""
    z = Z.zone_of(name, ts)
    return z.mask(name == "Bosnia and Herz. (BA)", "BA")


def grids() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(solar, wind, load, adj, hour index of each node row, zone index of each node row) on the hourly grid of
    the node table, zones in tables.zones() order. Wind is onshore plus offshore, NaN where neither has a value."""
    n = tables.nodes()
    zones = tables.zones()
    zi = {z: i for i, z in enumerate(zones)}
    t0 = n.ts_utc.min()
    n_hours = int((n.ts_utc.max() - t0) // pd.Timedelta(hours=1)) + 1
    hi = ((n.ts_utc - t0) // pd.Timedelta(hours=1)).to_numpy()
    zc = n.zone.map(zi).to_numpy()
    load = np.full((n_hours, len(zones)), np.nan)
    load[hi, zc] = n.load_fc.to_numpy(dtype="float64")
    raw = pd.read_parquet(dataset_path("entsoe_wind_solar_forecast", "entsoe_wind_solar_forecast.parquet"),
                          columns=["AreaName", "DeliveryHourUTC", "IsValidValue", *RAW])
    raw = raw[raw.IsValidValue]                                          # no value, or a flagged one: missing
    z = zone_of(raw.AreaName, raw.DeliveryHourUTC)
    rh = ((raw.DeliveryHourUTC - t0) // pd.Timedelta(hours=1)).to_numpy()
    keep = z.notna().to_numpy() & (rh >= 0) & (rh < n_hours)
    rh, rz = rh[keep], z[keep].map(zi).to_numpy()
    m = {}
    for c in RAW:
        m[c] = np.full((n_hours, len(zones)), np.nan)
        m[c][rh, rz] = raw.loc[keep, c].to_numpy(dtype="float64")
    on, off = m[RAW[1]], m[RAW[2]]
    wind = np.where(np.isfinite(on) | np.isfinite(off), np.nan_to_num(on) + np.nan_to_num(off), np.nan)
    adj = np.zeros((len(zones), len(zones)), dtype=bool)
    p = tables.edge_pairs()
    adj[p.to_zone.map(zi).to_numpy(), p.from_zone.map(zi).to_numpy()] = True
    return m[RAW[0]], wind, load, adj, hi, zc


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """The twelve columns (features.WINDSOLAR and WINDSOLAR_LAG24) computed afresh, in the row order of
    tables.nodes(), float32. For the build script and the tests; models read the stored columns instead.
    Needs the raw table pinned: scripts/datasets/datasets.py pull entsoe_wind_solar_forecast@v1.0 --pin"""
    solar, wind, load, adj, hi, zc = grids()
    cols = compute(solar, wind, load, adj)
    return pd.DataFrame({k: v[hi, zc].astype("float32") for k, v in cols.items()})

"""Generation outages as zone inputs (ENTSO-E item 15.1, dataset entsoe_generation_outages).

The raw table gives, per area and hour, the generation capacity that is out AS ANNOUNCED BY THE CUTOFF: for an hour
of delivery day D it uses only outage-record versions published by 10:00 UTC on D-1
(scripts/datasets/build_entsoe_generation_outages.py). So these columns are known at the cutoff by construction,
with publication times taken from the source, and need no lagged twin.

MW cannot be compared across zones, so the columns are relative. With K the capacity out, C the installed capacity
of the plants that report outages in the zone, and N the zone's normal load (mean day-ahead load forecast over the
previous 365 days):

  outage_share         K / C: the share of the reporting fleet that is out
  outage_load_rel      K / N: the capacity out against the zone's normal demand
  outage_wk_change     K / N minus the same ratio 168 hours earlier (the target is a change on last week)
  outage_forced_rel    the forced part of K, over N
  outage_nuclear_rel   the part of K in nuclear plants, over N
  outage_fossil_rel    ... in gas, coal, lignite, oil, peat and oil-shale plants
  outage_hydro_rel     ... in hydro plants (reservoir, pumped storage, run-of-river)
  outage_nb_rel        mean of K / N over the zones linked to this one by an interconnector
  outage_europe_rel    sum of K over sum of N across all zones that have both at that hour

A zone has no value before its first outage record was published (and Croatia has none at all): every column of the
zone is then NaN, except the Europe ratio, and the 0/1 input has:outage_load_rel (features.HAS) says so. After that
a missing record is read as "nothing out". Ratios are cut at +-5.

Where they live. The nine columns are stored in zone_features_hourly from v1.2, next to the other zone features, and
models read them from there (tables.engineered). This module is how they are computed:
scripts/datasets/add_outages_to_zone_features.py appends table() to v1.1 of that table.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import tables
from epgnn.data.windsolar import NORMAL_LOAD_HOURS, NORMAL_LOAD_MIN, SHARE_CLIP, shift, zone_of
from epgnn.paths import dataset_path

RAW = {"known": "UnavailableKnownMW", "forced": "UnavailableForcedKnownMW", "nuclear": "UnavailableKnownNuclearMW",
       "fossil": "UnavailableKnownFossilMW", "hydro": "UnavailableKnownHydroMW", "capacity": "ReportingCapacityMW"}


def compute(raw: dict[str, np.ndarray], load: np.ndarray, adj: np.ndarray) -> dict[str, np.ndarray]:
    """The columns of the module doc from (hours, zones) matrices on a complete hourly grid; `raw` has the keys of RAW
    and `adj[i, j]` is True where zone j is linked to zone i. Row t of every output depends on rows <= t of the inputs."""
    load = np.where(load > 0, load, np.nan)
    known = raw["known"]
    with np.errstate(invalid="ignore", divide="ignore"):
        normal = pd.DataFrame(load).rolling(NORMAL_LOAD_HOURS, min_periods=NORMAL_LOAD_MIN).mean().to_numpy()
        rel = known / normal
        ok = np.isfinite(rel)
        nb = (np.nan_to_num(rel) @ adj.T.astype("float64")) / (ok @ adj.T.astype("float64"))
        europe = np.where(ok, known, 0.0).sum(1) / np.where(ok, normal, 0.0).sum(1)
        out = {"outage_share": known / np.where(raw["capacity"] > 0, raw["capacity"], np.nan), "outage_load_rel": rel,
               "outage_wk_change": rel - shift(rel, 168), "outage_forced_rel": raw["forced"] / normal,
               "outage_nuclear_rel": raw["nuclear"] / normal, "outage_fossil_rel": raw["fossil"] / normal,
               "outage_hydro_rel": raw["hydro"] / normal, "outage_nb_rel": np.where(np.isfinite(nb), nb, np.nan),
               "outage_europe_rel": np.repeat(np.where(np.isfinite(europe), europe, np.nan)[:, None], load.shape[1], axis=1)}
    out = {k: np.clip(v, -SHARE_CLIP, SHARE_CLIP) for k, v in out.items()}
    assert list(out) == F.OUTAGES
    return out


def grids() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(raw matrices, load, adj, hour index of each node row, zone index of each node row) on the hourly grid of the
    node table, zones in tables.zones() order. Hours without a valid value are NaN."""
    n = tables.nodes()
    zones = tables.zones()
    zi = {z: i for i, z in enumerate(zones)}
    t0 = n.ts_utc.min()
    n_hours = int((n.ts_utc.max() - t0) // pd.Timedelta(hours=1)) + 1
    hi = ((n.ts_utc - t0) // pd.Timedelta(hours=1)).to_numpy()
    zc = n.zone.map(zi).to_numpy()
    load = np.full((n_hours, len(zones)), np.nan)
    load[hi, zc] = n.load_fc.to_numpy(dtype="float64")
    df = pd.read_parquet(dataset_path("entsoe_generation_outages", "entsoe_generation_outages.parquet"),
                         columns=["AreaName", "DeliveryHourUTC", "IsValidValue", *RAW.values()])
    df = df[df.IsValidValue]
    z = zone_of(df.AreaName, df.DeliveryHourUTC)
    rh = ((df.DeliveryHourUTC - t0) // pd.Timedelta(hours=1)).to_numpy()
    keep = z.notna().to_numpy() & (rh >= 0) & (rh < n_hours)
    rh, rz = rh[keep], z[keep].map(zi).to_numpy()
    raw = {}
    for k, c in RAW.items():
        raw[k] = np.full((n_hours, len(zones)), np.nan)
        raw[k][rh, rz] = df.loc[keep, c].to_numpy(dtype="float64")
    adj = np.zeros((len(zones), len(zones)), dtype=bool)
    p = tables.edge_pairs()
    adj[p.to_zone.map(zi).to_numpy(), p.from_zone.map(zi).to_numpy()] = True
    return raw, load, adj, hi, zc


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """The nine columns (features.OUTAGES) computed afresh, in the row order of tables.nodes(), float32. For the
    build script and the tests; models read the stored columns instead. Needs the raw table pinned:
    scripts/datasets/datasets.py pull entsoe_generation_outages@v1.0 --pin"""
    raw, load, adj, hi, zc = grids()
    cols = compute(raw, load, adj)
    return pd.DataFrame({k: v[hi, zc].astype("float32") for k, v in cols.items()})

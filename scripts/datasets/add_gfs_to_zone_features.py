#!/usr/bin/env python
"""The morning-weather columns of zone_features_hourly: v1.3 (ten zones) and v1.4 (all 45 zones).

    scripts/datasets/add_gfs_to_zone_features.py                              # v1.2 -> v1.3, with morning_weather_gfs v1.0 pinned
    scripts/datasets/add_gfs_to_zone_features.py --base v1.3 --new v1.4       # v1.3 -> v1.4, with morning_weather_gfs v1.1 pinned
    scripts/datasets/datasets.py push zone_features_hourly v1.4               # upload staging/zone_features_hourly/ and pin it

Reads datasets/zone_features_hourly_<base>.parquet, carries every other column over unchanged, and writes the nine
columns of epgnn.data.gfs (features.GFS), computed from the PINNED raw table morning_weather_gfs (the NOAA GFS run of
00:00 UTC on D-1: v1.0 is Arsen's build for ten zones, v1.1 the same build for all 45), the published ENTSO-E wind
and solar forecasts of at least two days earlier (entsoe_wind_solar_forecast v1.0, for the fleet size) and the load
forecast of zone_nodes_hourly. From v1.2 the columns are appended; from v1.3 the nine existing ones are replaced.
The result is read back and every other column is compared with the base. The doc is the base's doc with a history
row and a section on the change.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from epgnn.data import features as F  # noqa: E402
from epgnn.data import gfs, tables  # noqa: E402
from epgnn.paths import ROOT  # noqa: E402

NAME = "zone_features_hourly"
COLS = F.GFS

DOC_V13 = """
## What changed in v1.3

Every row and every one of the 88 columns of v1.2 is unchanged (checked column by column after writing). v1.3
adds nine columns: the morning weather forecast as zone features. They are computed by `epgnn/data/gfs.py` and
appended by `scripts/datasets/add_gfs_to_zone_features.py` on Sasha's branch
`c3_gat_constraints_solarwind_outages_gfs`, from Arsen's raw table `morning_weather_gfs` v1.0, the raw table
`entsoe_wind_solar_forecast` v1.0 and `load_fc`. They are not produced by `epgnn.pipeline` on branch `skl`.

The raw table holds, for ten zones (DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM) from May 2021, the forecast of
the NOAA GFS run that starts at 00:00 UTC on D-1: temperature, and a wind and a solar estimate as fractions of
capacity. To turn a fraction into MW, the zone's fleet size is the ratio of ENTSO-E's published forecast (MW) to the
GFS fraction over the previous 365 days, ending 48 hours before the hour. With S and W the solar and wind estimates
in MW, L = `load_fc` and R = S + W:

| Column | Meaning |
|---|---|
| `gfs_temp` | forecast temperature, degrees Celsius |
| `gfs_wind_cf`, `gfs_solar_cf` | wind and solar estimate as a fraction of capacity (the raw table's proxies) |
| `gfs_solar_share`, `gfs_wind_share` | S / L and W / L |
| `gfs_residual_rel` | (L - R) / the zone's mean `load_fc` over the previous 365 days |
| `gfs_res_share_wk_change` | R / L minus the same ratio 168 hours earlier |
| `gfs_nb_res_share` | mean of R / L over the linked zones that have a value |
| `gfs_europe_res_share` | sum of R over sum of L across the zones that have a value at that hour |

- **Timing: a forecast of the delivery hour that exists at the cutoff, by the model's schedule.** The run starts ten
  hours before the cutoff of 10:00 UTC on D-1 and is normally complete about five hours after it starts. The
  archive's own publication times were not available (see the raw table's README), so this rests on the schedule,
  not on a recorded time per value. The ENTSO-E forecasts enter only through the fleet size and are at least 48 hours
  old when used.
- **Coverage.** The first seven columns exist for the ten zones from June 2021: {cov:.0f}% of all rows, {cov_test:.0f}% of the
  test period (Apr 2025 to Sep 2026). `gfs_nb_res_share` exists for the 24 zones with a covered neighbour and
  `gfs_europe_res_share` for every zone, so the other zones get a forward-looking number too. Nothing is filled.
- **The estimates are generic.** They come from weather at six points per zone and standard power curves, scaled to
  each zone's past published forecasts. On the test period the residual-load column agrees with the one built from
  ENTSO-E's own forecast of the delivery hour (`ws_residual_rel`) with a correlation of 0.81 to 0.97 by zone.
"""


DOC_V14 = """
## What changed in v1.4

Every row and each of the 88 columns that are not morning weather is unchanged from v1.3 (checked column by column
after writing). The nine morning-weather columns (`gfs_*`) are rebuilt from the raw table `morning_weather_gfs` v1.1,
which holds all 45 zones; v1.0, behind v1.3, held ten (DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM). v1.1 is
Arsen's build (his script `scripts/operations/fetch_gfs_morning_weather.py` at commit fe763dc, the same archive
snapshot, his 45-zone geography file) run by Sasha for all zones; for the ten zones its values are those of v1.0.
The columns and their definitions are those of *What changed in v1.3*.

- **What differs from v1.3.** `gfs_temp`, `gfs_wind_cf` and `gfs_solar_cf` now exist for every zone from May 2021
  ({cov:.0f}% of all rows, {cov_test:.0f}% of the test period, Apr 2025 to Sep 2026); for the ten zones they are unchanged. The
  MW columns (`gfs_solar_share`, `gfs_wind_share`, `gfs_residual_rel`, `gfs_res_share_wk_change`) need a load
  forecast and a fleet size, and a fleet size needs 30 days of ENTSO-E's published forecast of that type. In the
  test period {n_share} of the 45 zones have them (without: {no_share}). GB has no ENTSO-E forecasts and IE_SEM no load
  forecast in the project data, so both have only the first three columns. CZ and SI have no wind forecast and RS
  no solar forecast, so that type counts as 0 there. `gfs_nb_res_share` and `gfs_europe_res_share` now average over
  every zone with a value, so they changed for all zones, the ten included.
- **Timing, checked.** For the run of 00:00 UTC of every day from May 2021 to September 2026, the upload time of the
  file for forecast hour 46 in NOAA's public archive (bucket `noaa-gfs-bdp-pds`) was read
  (`scripts/datasets/check_gfs_publication.py`): 1,976 of 1,978 runs were there within 6.8 hours of their start
  (median 3.8), before the cutoff of 10:00 UTC. Two were later than the cutoff, 14 June 2021 (11:34 UTC) and
  30 November 2022 (15:32 UTC), both in the training period; their delivery days are kept. The values themselves come
  from dynamical.org's copy of the same runs, which records no upload time.
- **Agreement with ENTSO-E's forecast.** On the test period `gfs_residual_rel` correlates with `ws_residual_rel`
  (built from ENTSO-E's own forecast of the delivery hour) at {r_min:.2f} to {r_max:.2f} by zone, median {r_med:.2f}, over {r_n} zones.
  It is near 1 in zones with little wind and solar, where both columns are mostly the load forecast.
"""

DOC = {"v1.3": DOC_V13, "v1.4": DOC_V14}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v1.2", help="the version to start from (v1.3 to rebuild the gfs_* columns as v1.4)")
    ap.add_argument("--new", default="v1.3", choices=sorted(DOC), help="the version to write")
    args = ap.parse_args()
    base = ROOT / "datasets" / f"{NAME}_{args.base}.parquet"
    if not base.exists():
        sys.exit(f"{base.relative_to(ROOT)} is missing: scripts/datasets/datasets.py pull {NAME}@{args.base}")
    old = pq.read_table(base)
    had = [c for c in COLS if c in old.column_names]
    if had and (had != COLS or old.column_names[-len(COLS):] != COLS):
        sys.exit(f"{base.name} has only some of the gfs columns, or not as its last columns: {had}")
    if bool(had) != (args.new != "v1.3"):
        sys.exit(f"{args.new} is built from {'v1.3 (which has the gfs columns)' if args.new != 'v1.3' else 'v1.2 (which has none)'}, not from {args.base}")
    kept = old.drop_columns(COLS) if had else old                      # every column that is not morning weather
    n = tables.nodes()
    new_cols = gfs.table()                                             # in the row order of the node table
    key = pd.MultiIndex.from_arrays([old.column("zone").to_pandas(), old.column("ts_utc").to_pandas()])
    pos = pd.Series(np.arange(len(n)), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])).reindex(key)
    assert len(key) == len(n) and pos.notna().all() and pos.is_unique, "the table does not have the rows of zone_nodes_hourly"
    pos = pos.to_numpy(dtype="int64")
    new = kept
    for c in COLS:
        new = new.append_column(c, pa.array(new_cols[c].to_numpy()[pos], type=pa.float32()))
    out = ROOT / "staging" / NAME
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(new, out / f"{NAME}.parquet", compression="zstd", row_group_size=1_048_576)

    back = pq.read_table(out / f"{NAME}.parquet")
    assert back.num_rows == old.num_rows and back.column_names == kept.column_names + COLS
    for c in kept.column_names:
        x, y = back.column(c), old.column(c)
        assert back.schema.field(c).type == old.schema.field(c).type and x.null_count == y.null_count, c
        if pa.types.is_floating(x.type):                               # NaN equals NaN here (Arrow's equals says it does not)
            assert np.array_equal(x.to_numpy(), y.to_numpy(), equal_nan=True), c
        else:
            assert x.equals(y), c
    for c in COLS:
        assert np.array_equal(back.column(c).to_numpy(), new_cols[c].to_numpy()[pos], equal_nan=True), c
    has = np.isfinite(back.column("gfs_wind_cf").to_numpy())
    test = (back.column("split").to_pandas() == "test").to_numpy()
    zone = back.column("zone").to_pandas().to_numpy()
    fmt = {"cov": 100 * has.mean(), "cov_test": 100 * has[test].mean()}
    if args.new == "v1.4":
        res, ws = back.column("gfs_residual_rel").to_numpy(), back.column("ws_residual_rel").to_numpy()
        zones = sorted(set(zone))
        with_share = [z for z in zones if np.isfinite(res[test & (zone == z)]).any()]
        both = np.isfinite(res) & np.isfinite(ws) & test
        r = pd.Series({z: np.corrcoef(res[both & (zone == z)], ws[both & (zone == z)])[0, 1] for z in zones if (both & (zone == z)).sum() > 720})
        fmt |= {"n_share": len(with_share), "no_share": ", ".join(z for z in zones if z not in with_share) or "none",
                "r_min": r.min(), "r_max": r.max(), "r_med": r.median(), "r_n": len(r)}
        print("zones with the capacity fractions in test:", len({z for z in zones if has[test & (zone == z)].any()}),
              "| with the MW columns:", len(with_share), "| correlation with ws_residual_rel by zone:\n", r.round(2).sort_values().to_string())

    doc = (ROOT / "datasets" / f"{NAME}_{args.base}.md").read_text()
    row = re.search(rf"^\| {re.escape(args.base)} \|.*$", doc, re.M)
    assert row, "the base doc has no version-history row for the base version"
    cols = "- **JAO domain per Core zone"
    assert doc.count(cols) == 1
    if args.new == "v1.3":
        what = f"{args.base} unchanged plus nine morning-weather columns (`gfs_*`), {len(back.column_names)} columns; added outside the pipeline, see *What changed in v1.3*"
        doc = doc.replace(cols, "- **Morning weather forecast (new in v1.3):** `gfs_temp, gfs_wind_cf, gfs_solar_cf, gfs_solar_share, gfs_wind_share, "
                                "gfs_residual_rel, gfs_res_share_wk_change, gfs_nb_res_share, gfs_europe_res_share`: the NOAA GFS run of 00:00 UTC "
                                "on D-1, ten zones from May 2021. See *What changed in v1.3*.\n" + cols)
    else:
        what = (f"{args.base} with the nine morning-weather columns (`gfs_*`) rebuilt for all 45 zones (ten in v1.3), the other "
                f"{len(kept.column_names)} columns unchanged, {len(back.column_names)} columns; see *What changed in v1.4*")
        was = "on D-1, ten zones from May 2021. See *What changed in v1.3*."
        assert doc.count(was) == 1
        doc = doc.replace(was, "on D-1, all 45 zones from May 2021 (ten zones in v1.3). See *What changed in v1.3* and *What changed in v1.4*.")
    doc = doc.replace(row.group(0), row.group(0) + f"\n| {args.new} | {what} |")
    assert doc.count(f"{NAME}_{args.base}.parquet features/v1/") == 1
    doc = doc.replace(f"{NAME}_{args.base}.parquet features/v1/", f"{NAME}_{args.new}.parquet features/v1/")
    doc = doc.rstrip("\n") + "\n" + DOC[args.new].format(**fmt)
    (out / f"{NAME}.md").write_text(doc)
    size = (out / f"{NAME}.parquet").stat().st_size
    print(f"-> staging/{NAME}/{NAME}.parquet ({size / 1e6:.0f} MB) and .md: {back.num_rows:,} rows, {len(back.column_names)} columns; "
          f"the {len(kept.column_names)} other columns of {args.base} are identical; rows with a value {100 * has.mean():.1f}%, in test {100 * has[test].mean():.1f}%")


if __name__ == "__main__":
    main()

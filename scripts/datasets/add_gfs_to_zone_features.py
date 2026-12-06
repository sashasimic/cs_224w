#!/usr/bin/env python
"""zone_features_hourly v1.3 = v1.2 plus nine morning-weather columns.

    scripts/datasets/add_gfs_to_zone_features.py                   # -> staging/zone_features_hourly/
    scripts/datasets/datasets.py push zone_features_hourly v1.3    # upload it and pin it

Reads datasets/zone_features_hourly_v1.2.parquet (scripts/datasets/datasets.py pull zone_features_hourly@v1.2),
carries every one of its columns over unchanged, and appends the columns of epgnn.data.gfs (features.GFS), computed
from the raw table morning_weather_gfs v1.0 (the NOAA GFS run of 00:00 UTC on D-1, Arsen's build), the published
ENTSO-E wind and solar forecasts of at least two days earlier (entsoe_wind_solar_forecast v1.0, for the fleet size)
and the load forecast of zone_nodes_hourly. The result is read back and compared with v1.2 column by column. The
doc is v1.2's doc with a v1.3 history row and a section on the new columns.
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

NAME, NEW = "zone_features_hourly", "v1.3"
COLS = F.GFS

DOC_SECTION = """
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v1.2", help="the version to extend")
    args = ap.parse_args()
    base = ROOT / "datasets" / f"{NAME}_{args.base}.parquet"
    if not base.exists():
        sys.exit(f"{base.relative_to(ROOT)} is missing: scripts/datasets/datasets.py pull {NAME}@{args.base}")
    old = pq.read_table(base)
    clash = [c for c in COLS if c in old.column_names]
    if clash:
        sys.exit(f"{base.name} already has {clash}")
    n = tables.nodes()
    new_cols = gfs.table()                                             # in the row order of the node table
    key = pd.MultiIndex.from_arrays([old.column("zone").to_pandas(), old.column("ts_utc").to_pandas()])
    pos = pd.Series(np.arange(len(n)), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])).reindex(key)
    assert len(key) == len(n) and pos.notna().all() and pos.is_unique, "the table does not have the rows of zone_nodes_hourly"
    pos = pos.to_numpy(dtype="int64")
    new = old
    for c in COLS:
        new = new.append_column(c, pa.array(new_cols[c].to_numpy()[pos], type=pa.float32()))
    out = ROOT / "staging" / NAME
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(new, out / f"{NAME}.parquet", compression="zstd", row_group_size=1_048_576)

    back = pq.read_table(out / f"{NAME}.parquet")
    assert back.num_rows == old.num_rows and back.column_names == old.column_names + COLS
    for c in old.column_names:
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

    doc = (ROOT / "datasets" / f"{NAME}_{args.base}.md").read_text()
    row = re.search(rf"^\| {re.escape(args.base)} \|.*$", doc, re.M)
    assert row, "the base doc has no version-history row for the base version"
    doc = doc.replace(row.group(0), row.group(0) + f"\n| {NEW} | {args.base} unchanged plus nine morning-weather columns (`gfs_*`), "
                      f"{len(back.column_names)} columns; added outside the pipeline, see *What changed in v1.3* |")
    assert doc.count(f"{NAME}_{args.base}.parquet features/v1/") == 1
    doc = doc.replace(f"{NAME}_{args.base}.parquet features/v1/", f"{NAME}_{NEW}.parquet features/v1/")
    cols = "- **JAO domain per Core zone"
    assert doc.count(cols) == 1
    doc = doc.replace(cols, "- **Morning weather forecast (new in v1.3):** `gfs_temp, gfs_wind_cf, gfs_solar_cf, gfs_solar_share, gfs_wind_share, "
                            "gfs_residual_rel, gfs_res_share_wk_change, gfs_nb_res_share, gfs_europe_res_share`: the NOAA GFS run of 00:00 UTC "
                            "on D-1, ten zones from May 2021. See *What changed in v1.3*.\n" + cols)
    doc = doc.rstrip("\n") + "\n" + DOC_SECTION.format(cov=100 * has.mean(), cov_test=100 * has[test].mean())
    (out / f"{NAME}.md").write_text(doc)
    size = (out / f"{NAME}.parquet").stat().st_size
    print(f"-> staging/{NAME}/{NAME}.parquet ({size / 1e6:.0f} MB) and .md: {back.num_rows:,} rows, {len(back.column_names)} columns; "
          f"the {len(old.column_names)} columns of {args.base} are identical; rows with a value {100 * has.mean():.1f}%, in test {100 * has[test].mean():.1f}%")


if __name__ == "__main__":
    main()

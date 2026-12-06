#!/usr/bin/env python
"""zone_features_hourly v1.1 = v1.0 plus twelve wind and solar forecast columns.

    scripts/datasets/add_windsolar_to_zone_features.py             # -> staging/zone_features_hourly/
    scripts/datasets/datasets.py push zone_features_hourly v1.1    # upload it and pin it

v1.0 is the engineered zone table built by epgnn.pipeline on branch skl. This script does not rebuild it: it
reads datasets/zone_features_hourly_v1.0.parquet (scripts/datasets/datasets.py pull zone_features_hourly@v1.0),
carries every one of its columns over unchanged, and appends the columns of epgnn.data.windsolar
(features.WINDSOLAR and WINDSOLAR_LAG24), computed from the raw table entsoe_wind_solar_forecast v1.0 and the
load forecast of zone_nodes_hourly. The result is read back and compared with v1.0 column by column.

The doc is v1.0's doc with a v1.1 history row and a section on the new columns and their timing.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from epgnn.data import features as F  # noqa: E402
from epgnn.data import tables, windsolar  # noqa: E402
from epgnn.paths import ROOT  # noqa: E402

NAME, NEW = "zone_features_hourly", "v1.1"
COLS = F.WINDSOLAR + F.WINDSOLAR_LAG24

DOC_SECTION = """
## What changed in v1.1

Every row and every one of the 67 columns of v1.0 is unchanged (checked column by column after writing). v1.1
adds twelve columns: the day-ahead wind and solar forecasts of ENTSO-E (item 14.1.D) as zone features. They are
not produced by `epgnn.pipeline` on branch `skl`. They are computed by `epgnn/data/windsolar.py` and appended by
`scripts/datasets/add_windsolar_to_zone_features.py` on Sasha's branch `c3_gat_constraints_solarwind`, from the
raw table `entsoe_wind_solar_forecast` v1.0 and `load_fc`. A later rebuild by the pipeline should either add
these columns or take a version number above v1.1.

With S the solar forecast, W the wind forecast (onshore plus offshore), L = `load_fc` and R = S + W:

| Column | Meaning |
|---|---|
| `ws_solar_share` | S / L |
| `ws_wind_share` | W / L |
| `ws_residual_rel` | (L - R) / the zone's mean `load_fc` over the previous 365 days: the load left for other generation, relative to the zone's normal load |
| `ws_res_share_wk_change` | R / L minus the same ratio 168 hours earlier |
| `ws_nb_res_share` | mean of R / L over the zones linked to this one by an interconnector |
| `ws_europe_res_share` | sum of R over sum of L across all zones that have both at that hour |
| the same six with `_lag24` | the value of 24 hours earlier |

- **Missing values.** A type with no value at an hour counts as 0 in R as long as the other type has one;
  `ws_solar_share` and `ws_wind_share` are then NaN for the missing type, which is how a model can tell (the
  `has:` inputs of `epgnn/data/features.py`). With neither type, the zone's columns are NaN for that hour. Raw
  values flagged invalid are treated as missing. Nothing is filled. Ratios are cut at +-5.
- **No look-ahead in the calculation.** Each value uses that hour and earlier hours only
  (`tests/test_windsolar_inputs.py`).
- **Timing: unverified for the plain columns.** ENTSO-E must publish the forecast of delivery day D "no later
  than 18.00 Brussels time" on D-1, which is after the project's cutoff of 10:00 UTC on D-1, and the raw table
  has no publication time (the API returns the latest revision). The six plain columns are therefore in the
  same class as the same-day `jao_*` columns: usable only in runs that say they depend on on-time publication.
  The `_lag24` columns describe D-1, whose forecast was due on the evening of D-2.
- **Coverage.** {cov_any:.0f}% of rows have at least one of the two shares; in the test period
  (Apr 2025 to Sep 2026) {cov_test:.0f}%. GB has nothing after 2021, IE_SEM and RS report wind only, CZ and SI
  solar only. Several zones start late; see the doc of `entsoe_wind_solar_forecast`.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v1.0", help="the version to extend")
    args = ap.parse_args()
    base = ROOT / "datasets" / f"{NAME}_{args.base}.parquet"
    if not base.exists():
        sys.exit(f"{base.relative_to(ROOT)} is missing: scripts/datasets/datasets.py pull {NAME}@{args.base}")
    old = pq.read_table(base)
    clash = [c for c in COLS if c in old.column_names]
    if clash:
        sys.exit(f"{base.name} already has {clash}")
    n = tables.nodes()
    ws = windsolar.table()                                             # in the row order of the node table
    key = pd.MultiIndex.from_arrays([old.column("zone").to_pandas(), old.column("ts_utc").to_pandas()])
    pos = pd.Series(np.arange(len(n)), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])).reindex(key)
    assert len(key) == len(n) and pos.notna().all() and pos.is_unique, "the table does not have the rows of zone_nodes_hourly"
    pos = pos.to_numpy(dtype="int64")
    new = old
    for c in COLS:
        new = new.append_column(c, pa.array(ws[c].to_numpy()[pos], type=pa.float32()))
    out = ROOT / "staging" / NAME
    out.mkdir(parents=True, exist_ok=True)
    pq.write_table(new, out / f"{NAME}.parquet", compression="zstd", row_group_size=1_048_576)

    back = pq.read_table(out / f"{NAME}.parquet")
    assert back.num_rows == old.num_rows and back.column_names == old.column_names + COLS
    for c in old.column_names:
        assert back.column(c).equals(old.column(c)) and back.schema.field(c).type == old.schema.field(c).type, c
    for c in COLS:
        assert np.array_equal(back.column(c).to_numpy(), ws[c].to_numpy()[pos], equal_nan=True), c
    share = np.isfinite(back.column("ws_solar_share").to_numpy()) | np.isfinite(back.column("ws_wind_share").to_numpy())
    test = (back.column("split").to_pandas() == "test").to_numpy()

    doc = (ROOT / "datasets" / f"{NAME}_{args.base}.md").read_text()
    row = f"| {args.base} | first build (27 Nov 2026): 4,240,035 rows, key `ts_utc, zone`, 45 zones, 67 columns |"
    assert doc.count(row) == 1, "the version-history row of the base doc has changed"
    doc = doc.replace(row, row + f"\n| {NEW} | {args.base} unchanged plus twelve wind and solar forecast columns (`ws_*`), {len(back.column_names)} columns; "
                                 "added outside the pipeline, see *What changed in v1.1* |")
    link = "mkdir -p features/v1 && for f in zone_features_hourly constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done"
    assert doc.count(link) == 1
    doc = doc.replace(link, "mkdir -p features/v1 && ln -sf ../../datasets/zone_features_hourly_v1.1.parquet features/v1/zone_features_hourly.parquet\n"
                            "for f in constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done")
    cols = "- **JAO domain per Core zone"
    assert doc.count(cols) == 1
    doc = doc.replace(cols, "- **Wind and solar forecasts (new in v1.1):** `ws_solar_share, ws_wind_share, ws_residual_rel, ws_res_share_wk_change, "
                            "ws_nb_res_share, ws_europe_res_share` (the forecast for the hour itself: publication time unverified) and their `_lag24` "
                            "versions. See *What changed in v1.1*.\n" + cols)
    doc = doc.rstrip("\n") + "\n" + DOC_SECTION.format(cov_any=100 * share.mean(), cov_test=100 * share[test].mean())
    (out / f"{NAME}.md").write_text(doc)
    size = (out / f"{NAME}.parquet").stat().st_size
    print(f"-> staging/{NAME}/{NAME}.parquet ({size / 1e6:.0f} MB) and .md: {back.num_rows:,} rows, {len(back.column_names)} columns; "
          f"the {len(old.column_names)} columns of {args.base} are identical; rows with a share {100 * share.mean():.1f}%, in test {100 * share[test].mean():.1f}%")


if __name__ == "__main__":
    main()

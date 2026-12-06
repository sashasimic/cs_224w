#!/usr/bin/env python
"""zone_features_hourly v1.2 = v1.1 plus nine generation-outage columns.

    scripts/datasets/add_outages_to_zone_features.py               # -> staging/zone_features_hourly/
    scripts/datasets/datasets.py push zone_features_hourly v1.2    # upload it and pin it

Reads datasets/zone_features_hourly_v1.1.parquet (scripts/datasets/datasets.py pull zone_features_hourly@v1.1),
carries every one of its columns over unchanged, and appends the columns of epgnn.data.outages (features.OUTAGES),
computed from the raw table entsoe_generation_outages v1.0 and the load forecast of zone_nodes_hourly. The result
is read back and compared with v1.1 column by column. The doc is v1.1's doc with a v1.2 history row and a section
on the new columns.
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
from epgnn.data import outages, tables  # noqa: E402
from epgnn.paths import ROOT  # noqa: E402

NAME, NEW = "zone_features_hourly", "v1.2"
COLS = F.OUTAGES

DOC_SECTION = """
## What changed in v1.2

Every row and every one of the 79 columns of v1.1 is unchanged (checked column by column after writing). v1.2
adds nine columns: generation capacity that is out, as zone features. Like the wind and solar columns of v1.1 they
are not produced by `epgnn.pipeline` on branch `skl`. They are computed by `epgnn/data/outages.py` and appended by
`scripts/datasets/add_outages_to_zone_features.py` on Sasha's branch `c3_gat_constraints_solarwind`, from the raw
table `entsoe_generation_outages` v1.0 and `load_fc`. A later rebuild by the pipeline should either add these
columns or take a version number above v1.2.

With K the capacity out as announced by the cutoff, C the installed capacity of the plants that report outages in
the zone, and N the zone's mean `load_fc` over the previous 365 days:

| Column | Meaning |
|---|---|
| `outage_share` | K / C: the share of the reporting fleet that is out |
| `outage_load_rel` | K / N: the capacity out against the zone's normal demand |
| `outage_wk_change` | K / N minus the same ratio 168 hours earlier |
| `outage_forced_rel` | the forced part of K, over N |
| `outage_nuclear_rel` | the part of K in nuclear plants, over N |
| `outage_fossil_rel` | the part in gas, coal, lignite, oil, peat and oil-shale plants, over N |
| `outage_hydro_rel` | the part in hydro plants, over N |
| `outage_nb_rel` | mean of K / N over the zones linked to this one by an interconnector |
| `outage_europe_rel` | sum of K over sum of N across all zones that have both at that hour |

- **Timing: known at the cutoff, verified.** For an hour of delivery day D the raw table uses only versions of outage
  records published by 10:00 UTC on D-1, and the source gives the publication time of every version. An outage
  prolonged or announced after the cutoff is not in the value. These columns are in the same class as the price lags.
- **Missing values.** A zone has no value before its first outage record was published, and Croatia has none at all;
  the columns are then NaN (the Europe ratio excepted). After that, "no record" is read as "nothing out". Ratios are
  cut at +-5.
- **Coverage.** {cov:.0f}% of rows have `outage_load_rel`; in the test period (Apr 2025 to Sep 2026) {cov_test:.0f}%.
- **Read with care.** Reporting differs by country (see the doc of `entsoe_generation_outages`): compare a zone with
  itself over time. On its own the level of capacity out hardly correlates with the hourly price, since maintenance
  is planned for periods of low demand.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v1.1", help="the version to extend")
    args = ap.parse_args()
    base = ROOT / "datasets" / f"{NAME}_{args.base}.parquet"
    if not base.exists():
        sys.exit(f"{base.relative_to(ROOT)} is missing: scripts/datasets/datasets.py pull {NAME}@{args.base}")
    old = pq.read_table(base)
    clash = [c for c in COLS if c in old.column_names]
    if clash:
        sys.exit(f"{base.name} already has {clash}")
    n = tables.nodes()
    new_cols = outages.table()                                         # in the row order of the node table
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
    has = np.isfinite(back.column("outage_load_rel").to_numpy())
    test = (back.column("split").to_pandas() == "test").to_numpy()

    doc = (ROOT / "datasets" / f"{NAME}_{args.base}.md").read_text()
    row = re.search(rf"^\| {re.escape(args.base)} \|.*$", doc, re.M)
    assert row, "the base doc has no version-history row for the base version"
    doc = doc.replace(row.group(0), row.group(0) + f"\n| {NEW} | {args.base} unchanged plus nine generation-outage columns (`outage_*`), "
                      f"{len(back.column_names)} columns; added outside the pipeline, see *What changed in v1.2* |")
    assert doc.count(f"{NAME}_{args.base}.parquet features/v1/") == 1
    doc = doc.replace(f"{NAME}_{args.base}.parquet features/v1/", f"{NAME}_{NEW}.parquet features/v1/")
    cols = "- **JAO domain per Core zone"
    assert doc.count(cols) == 1
    doc = doc.replace(cols, "- **Generation outages (new in v1.2):** `outage_share, outage_load_rel, outage_wk_change, outage_forced_rel, "
                            "outage_nuclear_rel, outage_fossil_rel, outage_hydro_rel, outage_nb_rel, outage_europe_rel`: capacity out as "
                            "announced by the cutoff. See *What changed in v1.2*.\n" + cols)
    doc = doc.rstrip("\n") + "\n" + DOC_SECTION.format(cov=100 * has.mean(), cov_test=100 * has[test].mean())
    (out / f"{NAME}.md").write_text(doc)
    size = (out / f"{NAME}.parquet").stat().st_size
    print(f"-> staging/{NAME}/{NAME}.parquet ({size / 1e6:.0f} MB) and .md: {back.num_rows:,} rows, {len(back.column_names)} columns; "
          f"the {len(old.column_names)} columns of {args.base} are identical; rows with a value {100 * has.mean():.1f}%, in test {100 * has[test].mean():.1f}%")


if __name__ == "__main__":
    main()

"""Fill the morning-weather columns of zone_features_hourly for 2016 to 2021, from NCAR's GFS archive.

    python scripts/add_gfs_ncar_to_zone_features.py --feature-code /path/to/a/checkout/of/experiments_windsolar

zone_features_hourly v1.4 has the nine morning-weather columns (features.GFS, gfs_*) only from May 2021, because the
weather table they are computed from (morning_weather_gfs) starts then. This script writes a copy of v1.4 in which
those nine columns are also filled for 2016 to 2021:

  1. the weather table: scripts/build_gfs_ncar.py's table (NCAR, same GFS run, every third hour filled in) for the
     delivery days up to 2021-12-31, and morning_weather_gfs v1.1 from 2022-01-01
  2. the nine columns are computed from it with the code that computed them for v1.4 (epgnn/data/gfs.py on branch
     experiments_windsolar, which is not on this branch: pass a checkout of it, with its datasets pulled). That code
     reproduces v1.4's nine columns exactly from morning_weather_gfs v1.1, which was checked before writing this script.
  3. they replace v1.4's values for delivery days up to 2021-12-31 only. From 2022-01-01 every value is v1.4's, and
     every other column is v1.4's everywhere; both are checked after writing.

Output: datasets/zone_features_hourly_v1.5.parquet and .md, and configs/datasets.json pins v1.5 on this branch.
"""
import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
NCAR_TABLE = ROOT / "tmp" / "gfs_ncar" / "morning_weather_ncar.parquet"
COMBINED = ROOT / "tmp" / "gfs_ncar" / "morning_weather_combined.parquet"
LAST_NCAR_DAY = "2021-12-31"
NAME, BASE, NEW = "zone_features_hourly", "v1.4", "v1.5"


def md5_base64(path: Path) -> str:
    """The checksum in the form the bucket and configs/datasets.json use."""
    digest = hashlib.md5()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feature-code", required=True, type=Path, help="a checkout of branch experiments_windsolar")
    args = parser.parse_args()

    # the feature code of experiments_windsolar, reading that checkout's datasets
    sys.path.insert(0, str(args.feature_code.resolve()))
    from epgnn.data import features, gfs, tables

    # 1. the weather table: NCAR up to 2021-12-31, morning_weather_gfs v1.1 from 2022-01-01
    columns = ["ts_utc", "zone", "delivery_day", "temperature_2m", "wind_power_proxy", "solar_power_proxy"]
    ncar = pd.read_parquet(NCAR_TABLE, columns=columns)
    later = pd.read_parquet(gfs.dataset_path("morning_weather_gfs", "morning_weather.parquet"), columns=columns)
    combined = pd.concat([ncar[ncar.delivery_day <= LAST_NCAR_DAY], later[later.delivery_day > LAST_NCAR_DAY]],
                         ignore_index=True)
    combined.to_parquet(COMBINED, index=False)
    print(f"weather table: {ncar.delivery_day.nunique()} NCAR days to {LAST_NCAR_DAY}, "
          f"{(later.delivery_day > LAST_NCAR_DAY).sum():,} zone-hours of morning_weather_gfs v1.1 after it")

    # 2. the nine columns from it, with the code that built v1.4 (pointed at the combined table)
    original_path = gfs.dataset_path
    gfs.dataset_path = lambda name, filename: COMBINED if name == "morning_weather_gfs" else original_path(name, filename)
    nodes = tables.nodes()
    new_columns = gfs.table()                                      # in the row order of the node table

    # 3. v1.4 with those columns replaced up to 2021-12-31
    base_path = args.feature_code / "datasets" / f"{NAME}_{BASE}.parquet"
    old = pq.read_table(base_path)
    key = pd.MultiIndex.from_arrays([old.column("zone").to_pandas(), old.column("ts_utc").to_pandas()])
    position = pd.Series(np.arange(len(nodes)), index=pd.MultiIndex.from_arrays([nodes.zone, nodes.ts_utc])).reindex(key)
    assert position.notna().all() and position.is_unique, "the table does not have the rows of zone_nodes_hourly"
    position = position.to_numpy("int64")
    replace = (old.column("delivery_date").to_pandas().astype(str) <= LAST_NCAR_DAY).to_numpy()

    new = old
    for name in features.GFS:
        values = np.where(replace, new_columns[name].to_numpy()[position], old.column(name).to_numpy())
        new = new.set_column(new.schema.get_field_index(name), name, pa.array(values.astype("float32"), type=pa.float32()))
    out = ROOT / "datasets" / f"{NAME}_{NEW}.parquet"
    pq.write_table(new, out, compression="zstd", row_group_size=1_048_576)

    # checks: every other column, and the nine from 2022-01-01, are v1.4's
    back = pq.read_table(out)
    assert back.num_rows == old.num_rows and back.column_names == old.column_names
    for name in old.column_names:
        a, b = back.column(name).to_numpy(), old.column(name).to_numpy()
        if name in features.GFS:
            a, b = a[~replace], b[~replace]
        same = np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else back.column(name).equals(old.column(name))
        assert same, f"{name} changed where it should not"

    # coverage of the filled years, for the log and the doc
    year = old.column("delivery_date").to_pandas().astype(str).str[:4].to_numpy()
    has = np.isfinite(back.column("gfs_wind_cf").to_numpy())
    coverage = {y: round(float(100 * has[year == y].mean()), 1) for y in sorted(set(year)) if "2016" <= y <= "2022"}
    print(f"-> {out.relative_to(ROOT)}: {back.num_rows:,} rows; zone-hours with morning weather by year (%): {coverage}")

    # the doc: v1.4's, with a section on this version
    doc = (ROOT / "datasets" / f"{NAME}_{BASE}.md").read_text()          # this branch's copy (tracked in git)
    doc += f"""
## What changed in {NEW} (branch experiments_bestmodel_tschora, not on main)

The nine morning-weather columns (`gfs_*`) are filled for the delivery days 2016-01-01 to {LAST_NCAR_DAY}; in {BASE}
they start in May 2021. The values come from the same NOAA GFS forecast (the run that starts at 00:00 UTC on D-1),
downloaded from NCAR's archive (dataset d084001), which keeps every third forecast hour; the hours in between are
filled in (`scripts/fetch_gfs_ncar.py`, `scripts/build_gfs_ncar.py`). On the days both archives hold, the zone values
agree with morning_weather_gfs to a correlation of 0.995 or more. From 2022-01-01 every value is {BASE}'s, and every
other column is {BASE}'s everywhere (checked after writing). Built by `scripts/add_gfs_ncar_to_zone_features.py`.
Zone-hours with morning weather by year (%): {coverage}.
"""
    (ROOT / "datasets" / f"{NAME}_{NEW}.md").write_text(doc)

    # pin it on this branch
    manifest_path = ROOT / "configs" / "datasets.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["datasets"][NAME] = {"version": NEW, "files": {
        f"{NAME}{suffix}": {"md5": md5_base64(ROOT / "datasets" / f"{NAME}_{NEW}{suffix}"),
                            "size": (ROOT / "datasets" / f"{NAME}_{NEW}{suffix}").stat().st_size}
        for suffix in (".md", ".parquet")}}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"configs/datasets.json pins {NAME} {NEW}")


if __name__ == "__main__":
    main()

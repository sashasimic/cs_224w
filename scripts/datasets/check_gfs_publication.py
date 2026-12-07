#!/usr/bin/env python
"""When did NOAA's 00:00 UTC GFS run reach its public archive? A check of the timing of the morning-weather inputs.

    scripts/datasets/check_gfs_publication.py                                   # every run, May 2021 to Sep 2026
    scripts/datasets/check_gfs_publication.py --first 2026-01-01 --last 2026-01-31 --step 7

The morning-weather inputs (epgnn/data/gfs.py) use, for delivery day D, the GFS run that starts at 00:00 UTC on D-1,
out to forecast hour 46. They are known at the cutoff of 10:00 UTC on D-1 only if that run was published by then.
The table itself (morning_weather_gfs, from dynamical.org's copy of the runs) records no publication time, so this
script reads one from NOAA's own public archive on AWS (bucket noaa-gfs-bdp-pds, no login): the upload time
(LastModified) of gfs.<day>/00/atmos/gfs.t00z.pgrb2.0p25.f046, the file of the last forecast hour a delivery day
needs. An upload time is the latest the file can have appeared there; a file that was uploaded again later would
show the later time, so a late time is not proof of a late run.

Result on 2026-12-06, runs of 2021-05-01 to 2026-09-29 (the delivery days of the table): 1,978 files found; median
3.8 hours after the start of the run; 1,976 within 6.8 hours; two after the cutoff, 2021-06-14 (11:34 UTC) and
2022-11-30 (15:32 UTC), both in the training period.

Writes tmp/gfs_publication_check/uploads_<first>_<last>_<step>.csv.
"""
import argparse
import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
CUTOFF_HOURS = 10                                                      # the project's cutoff, hours after the start of the run


def uploaded(day: pd.Timestamp) -> pd.Timestamp:
    """Upload time of the forecast-hour-46 file of the 00:00 UTC run of `day`; NaT if the file is not listed."""
    key = f"gfs.{day:%Y%m%d}/00/atmos/gfs.t00z.pgrb2.0p25.f046"
    listing = urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={key}", timeout=30).read().decode()
    m = re.search(r"<Key>" + re.escape(key) + r"</Key><LastModified>([^<]+)</LastModified>", listing)
    return pd.Timestamp(m[1]) if m else pd.NaT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2021-05-01", help="first run day (the run of D-1 serves delivery day D)")
    ap.add_argument("--last", default="2026-09-29")
    ap.add_argument("--step", type=int, default=1, help="check every n-th day")
    a = ap.parse_args()
    rows = []
    for d in pd.date_range(a.first, a.last, freq=f"{a.step}D"):
        try:
            rows.append((d, uploaded(d)))
        except Exception as e:                                         # a failed request is reported, not counted as on time
            rows.append((d, pd.NaT))
            print(d.date(), "request failed:", type(e).__name__, flush=True)
    t = pd.DataFrame(rows, columns=["run_day", "uploaded"])
    t["hours_after_run_start"] = (t.uploaded - t.run_day.dt.tz_localize("UTC")) / pd.Timedelta(hours=1)
    out = ROOT / "tmp" / "gfs_publication_check"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / f"uploads_{a.first}_{a.last}_{a.step}.csv", index=False)
    h = t.hours_after_run_start
    print(f"runs asked {len(t)}, file found {h.notna().sum()}; hours after the start of the run: median {h.median():.2f}, "
          f"largest {h.max():.2f}")
    print(f"by the cutoff ({CUTOFF_HOURS} h): {(h <= CUTOFF_HOURS).sum()} | after it: {(h > CUTOFF_HOURS).sum()} | not found: {h.isna().sum()}")
    late = t[h > 6].sort_values("hours_after_run_start")
    if len(late):
        print("more than 6 hours after the start:\n" + late.to_string(index=False))


if __name__ == "__main__":
    main()

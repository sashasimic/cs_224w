#!/usr/bin/env python
"""Download monthly bulk files from the ENTSO-E Transparency Platform's File Library (the successor of its SFTP).

    scripts/datasets/pull_entsoe_files.py --list                                  # the folders of the library
    scripts/datasets/pull_entsoe_files.py UnavailabilityOfProductionAndGenerationUnits_15.1.A_B_C_D_r3.1 --start 2015-12 --end 2026-12
    scripts/datasets/pull_entsoe_files.py ProductionAndGenerationUnits_r3.1 --all

Each file of a folder is one month of one item for all areas (a tab-separated CSV, delivered zipped). Unlike the
API, the bulk files of the outage item hold EVERY version of a record with its publication time, which is what a
leak-free input needs. Files are saved as they come, zipped, under tmp/entsoe_bulk/<folder>/; a file that is
already there with the size the library reports is skipped.

Login: the account's email and password (not the API token), from $ENTSOE_USERNAME / $ENTSOE_PWD or from
~/.entsoe_login (email on the first line, password on the second). Neither is ever printed.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tmp" / "entsoe_bulk"


def client():
    from entsoe.files import EntsoeFileClient
    user, pwd = os.environ.get("ENTSOE_USERNAME"), os.environ.get("ENTSOE_PWD")
    f = Path.home() / ".entsoe_login"
    if not (user and pwd) and f.exists():
        lines = f.read_text().splitlines()
        user, pwd = lines[0].strip(), lines[1]
    if not (user and pwd):
        sys.exit("no login: set ENTSOE_USERNAME and ENTSOE_PWD, or put email and password on two lines in ~/.entsoe_login")
    try:
        return EntsoeFileClient(username=user, pwd=pwd, timeout=300)
    except Exception as e:                                             # never echo the request
        sys.exit(f"login failed: {type(e).__name__} (HTTP {getattr(getattr(e, 'response', None), 'status_code', None)})")


def listing(c, path: str) -> list[dict]:
    r = c.session.post(c.BASEURL + "listFolder", data=json.dumps({"path": path, "sorterList": [{"key": "name", "ascending": True}],
                                                                   "pageInfo": {"pageIndex": 0, "pageSize": 5000}}),
                       headers={"Authorization": f"Bearer {c.access_token}", "Content-Type": "application/json"}, timeout=300)
    if r.status_code != 200:
        sys.exit(f"cannot list {path}: HTTP {r.status_code}")
    return r.json().get("contentItemList", [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--list", action="store_true", help="list the folders of the library and stop")
    ap.add_argument("--start", default="2016-01", help="first month, yyyy-mm (file names start with yyyy_mm)")
    ap.add_argument("--end", default="2026-12")
    ap.add_argument("--all", action="store_true", help="every file of the folder, whatever its name")
    a = ap.parse_args()
    c = client()
    if a.list or not a.folder:
        for x in listing(c, "/TP_export/"):
            print(x["name"])
        return
    items = listing(c, f"/TP_export/{a.folder}/")
    lo, hi = a.start.replace("-", "_"), a.end.replace("-", "_")
    want = [x for x in items if a.all or lo <= x["name"][:7] <= hi]
    dest = OUT / a.folder
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{a.folder}: {len(want)} of {len(items)} files", flush=True)
    got = skipped = 0
    for k, x in enumerate(want, 1):
        f = dest / (x["name"] + ".zip")
        if f.exists() and f.stat().st_size > 0 and (dest / (x["name"] + ".ok")).exists():
            skipped += 1
            continue
        for attempt in range(4):
            try:
                t0 = time.time()
                raw = c.download_single_file_raw(a.folder, x["name"])
                tmp = f.with_suffix(".part")
                tmp.write_bytes(raw)
                os.replace(tmp, f)
                (dest / (x["name"] + ".ok")).write_text(str(x.get("lastUpdatedTimestamp", "")))
                got += 1
                print(f"[{k}/{len(want)}] {x['name']} {len(raw) / 1e6:.1f} MB {time.time() - t0:.0f}s", flush=True)
                break
            except Exception as e:
                code = getattr(getattr(e, "response", None), "status_code", None)
                if code == 401:                                        # the access token ran out: log in again
                    c = client()
                if attempt == 3:
                    print(f"[{k}/{len(want)}] {x['name']} FAILED {type(e).__name__} (HTTP {code})", flush=True)
                time.sleep(10 * (attempt + 1))
    print(f"done: {got} downloaded, {skipped} already there, in {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

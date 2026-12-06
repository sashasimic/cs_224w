#!/usr/bin/env python
"""Pull ENTSO-E Transparency Platform items the project does not have yet, through the official API.

    scripts/datasets/pull_entsoe_extra.py --dataset wind_solar_forecast --zones DE_LU FR --start 2025-06-01 --end 2025-07-01
    scripts/datasets/pull_entsoe_extra.py --dataset wind_solar_forecast            # all 45 zones, 2016-01-01 to 2026-11-01

Datasets (--dataset):
  wind_solar_forecast   day-ahead generation forecasts for wind and solar [14.1.D], process A01   -> entsoe_wind_solar_forecast
  generation_forecast   day-ahead aggregated (scheduled) generation [14.1.C], process A01          -> entsoe_generation_forecast
  generation_actual     actual generation per production type [16.1.B&C]: an outcome               -> entsoe_generation_actual
  installed_capacity    installed capacity per production type [14.1.A], yearly                    -> entsoe_installed_capacity
  hydro_reservoirs      water reservoirs and hydro storage [16.1.D], weekly                        -> entsoe_hydro_reservoirs
  prices, load_forecast only to check the zone mapping against tables the project already has

Timing. The API returns the latest revision of every value and no publication time. By the regulation
(Detailed Data Descriptions, articles 14.1.c and 14.1.d) the wind and solar forecast and the generation
forecast must be published "no later than 18.00 Brussels time, one day before actual delivery": after this
project's cutoff of 10:00 UTC on D-1. They are therefore NOT guaranteed to be known at the cutoff; treat them
as "publication time unverified". The day-ahead load forecast (6.1.b) is due two hours before gate closure.

Output. wind_solar_forecast: the cache only; scripts/datasets/build_entsoe_wind_solar_forecast.py turns it into
the dataset, in the layout of the project's other raw ENTSO-E tables. The other items do not have such a build
step yet and are written as a working table, staging/<dataset id>/<dataset id>.parquet, one row per (zone, ts_utc),
values in MW: zone, ts_utc (start of the period, UTC), the value columns, area (the ENTSO-E area the row came
from), n_sub (sub-hourly values averaged into the hour) and source_resolution. Sub-hourly data is averaged to
the hour; nothing is filled. Yearly and weekly items keep their own time step.

Every (dataset, zone, area, year) answer is cached under tmp/entsoe_cache/, so a rerun downloads only what
is missing; an answer of "no data" is cached too. The token is read from $ENTSOE_API_TOKEN or ~/.entsoe_token
and is never printed.
"""
import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "tmp" / "entsoe_cache"
ZONES = ("AT BA BE BG CH CZ DE_LU DK_1 DK_2 EE ES FI FR GB GR HR HU IE_SEM IT_CALA IT_CNOR IT_CSUD IT_NORD IT_SARD "
         "IT_SICI IT_SUD LT LV ME MK NL NO_1 NO_2 NO_3 NO_4 NO_5 PL PT RO RS SE_1 SE_2 SE_3 SE_4 SI SK").split()
DE_SPLIT = pd.Timestamp("2018-09-30 22:00", tz="UTC")      # DE-AT-LU before, DE-LU from this hour (epgnn/zones.py)
DATASETS = {
    "wind_solar_forecast": ("entsoe_wind_solar_forecast", lambda c, a, s, e: c.query_wind_and_solar_forecast(a, start=s, end=e, psr_type=None, process_type="A01")),
    "generation_forecast": ("entsoe_generation_forecast", lambda c, a, s, e: c.query_generation_forecast(a, start=s, end=e, process_type="A01")),
    "generation_actual": ("entsoe_generation_actual", lambda c, a, s, e: c.query_generation(a, start=s, end=e, psr_type=None)),
    "installed_capacity": ("entsoe_installed_capacity", lambda c, a, s, e: c.query_installed_generation_capacity(a, start=s, end=e, psr_type=None)),
    "hydro_reservoirs": ("entsoe_hydro_reservoirs", lambda c, a, s, e: c.query_aggregate_water_reservoirs_and_hydro_storage(a, start=s, end=e)),
    "prices": ("entsoe_prices_check", lambda c, a, s, e: c.query_day_ahead_prices(a, start=s, end=e)),
    "load_forecast": ("entsoe_load_forecast_check", lambda c, a, s, e: c.query_load_forecast(a, start=s, end=e, process_type="A01")),
}
COARSE = {"installed_capacity", "hydro_reservoirs"}         # not hourly: kept at their own time step


def token() -> str:
    t = os.environ.get("ENTSOE_API_TOKEN") or ""
    f = Path.home() / ".entsoe_token"
    if not t and f.exists():
        t = f.read_text().strip()
    if not t:
        sys.exit("no token: set ENTSOE_API_TOKEN or put it in ~/.entsoe_token (see transparency.entsoe.eu)")
    return t


def pieces(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[str, str, pd.Timestamp, pd.Timestamp]]:
    """(zone, ENTSO-E area, start, end) per calendar year, with Germany's two areas split at DE_SPLIT."""
    spans = [(zone, start, end)]
    if zone == "DE_LU":
        spans = [(a, s, e) for a, s, e in (("DE_AT_LU", start, min(end, DE_SPLIT)), ("DE_LU", max(start, DE_SPLIT), end)) if s < e]
    out = []
    for area, s, e in spans:
        for year in range(s.year, e.year + 1):
            a, b = max(s, pd.Timestamp(year, 1, 1, tz="UTC")), min(e, pd.Timestamp(year + 1, 1, 1, tz="UTC"))
            if a < b:
                out.append((zone, area, a, b))
    return out


def snake(name: object) -> str:
    s = "_".join(str(x) for x in name) if isinstance(name, tuple) else str(name)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def fetch(client, tok: str, dataset: str, zone: str, area: str, s: pd.Timestamp, e: pd.Timestamp) -> str:
    """Download one piece into the cache unless it is there. Returns a one-line status."""
    from entsoe.exceptions import NoMatchingDataError
    d = CACHE / dataset
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{zone}__{area}__{s:%Y%m%d}_{e:%Y%m%d}"
    if (d / f"{stem}.parquet").exists() or (d / f"{stem}.empty").exists():
        return f"{dataset} {zone} {s.year} cached"
    t0 = time.time()
    for attempt in range(4):
        try:
            df = DATASETS[dataset][1](client, area, s, e)
            df = df.to_frame("value") if isinstance(df, pd.Series) else df
            df.columns = [snake(c) for c in df.columns]
            df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
            df.index.name = "ts_utc"
            tmp = d / f".{stem}.{os.getpid()}.parquet"
            df.to_parquet(tmp)
            os.replace(tmp, d / f"{stem}.parquet")
            return f"{dataset} {zone} {area} {s.year} rows={len(df)} cols={list(df.columns)} {time.time() - t0:.0f}s"
        except NoMatchingDataError:
            (d / f"{stem}.empty").write_text("no matching data")
            return f"{dataset} {zone} {area} {s.year} no data {time.time() - t0:.0f}s"
        except Exception as err:                                    # timeouts, 429, 5xx: wait and try again
            msg = f"{type(err).__name__}: {str(err).replace(tok, '***')[:160]}"
            if attempt == 3:
                return f"{dataset} {zone} {area} {s.year} FAILED {msg}"
            time.sleep(20 * (attempt + 1))
    return "unreachable"


def assemble(dataset: str, zones: list[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """All cached pieces of the request as one table (see the module doc)."""
    rows = []
    for zone in zones:
        for _, area, s, e in pieces(zone, start, end):
            f = CACHE / dataset / f"{zone}__{area}__{s:%Y%m%d}_{e:%Y%m%d}.parquet"
            if not f.exists():
                continue
            df = pd.read_parquet(f)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df = df[(df.index >= s) & (df.index < e)] if dataset not in COARSE else df
            if df.empty:
                continue
            step = df.index.to_series().diff().dropna().mode()
            res = step.iloc[0] if len(step) else pd.Timedelta("1h")
            if dataset not in COARSE and res < pd.Timedelta("1h"):
                n = df.notna().any(axis=1).resample("1h").sum()
                df = df.resample("1h").mean()
                df["n_sub"] = n.astype("int16")
            else:
                df["n_sub"] = 1
            df = df.dropna(how="all", subset=[c for c in df.columns if c != "n_sub"])
            df["source_resolution"] = f"PT{int(res.total_seconds() // 60)}M"
            df["area"], df["zone"] = area, zone
            rows.append(df.reset_index())
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    meta = ["zone", "ts_utc", "area", "n_sub", "source_resolution"]
    out = out[["zone", "ts_utc"] + sorted(c for c in out.columns if c not in meta) + ["area", "n_sub", "source_resolution"]]
    return out.sort_values(["zone", "ts_utc"]).drop_duplicates(["zone", "ts_utc"], keep="last").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--zones", nargs="*", default=ZONES)
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default="2026-11-01")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-write", action="store_true", help="download to the cache only")
    args = ap.parse_args()
    from entsoe import EntsoePandasClient
    tok = token()
    client = EntsoePandasClient(api_key=tok, retry_count=2, retry_delay=15, timeout=180)
    start, end = pd.Timestamp(args.start, tz="UTC"), pd.Timestamp(args.end, tz="UTC")
    todo = [p for z in args.zones for p in pieces(z, start, end)]
    print(f"{args.dataset}: {len(todo)} pieces for {len(args.zones)} zones, {args.workers} at a time", flush=True)
    with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
        for k, line in enumerate(pool.map(lambda p: fetch(client, tok, args.dataset, *p), todo), 1):
            print(f"[{k}/{len(todo)}] {line}", flush=True)
    if args.no_write:
        return
    if args.dataset == "wind_solar_forecast":
        print("downloaded; build the dataset with scripts/datasets/build_entsoe_wind_solar_forecast.py")
        return
    out = assemble(args.dataset, args.zones, start, end)
    name = DATASETS[args.dataset][0]
    d = ROOT / "staging" / name
    d.mkdir(parents=True, exist_ok=True)
    if out.empty:
        print("no data at all for this request")
        return
    out.to_parquet(d / f"{name}.parquet", index=False)
    print(f"-> staging/{name}/{name}.parquet: {len(out):,} rows, {out.zone.nunique()} zones, {out.ts_utc.min()} to {out.ts_utc.max()}")


if __name__ == "__main__":
    main()

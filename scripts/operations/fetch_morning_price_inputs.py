"""Build a matched, issue-time-specific next-day weather panel for the price pilot."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from epgnn.live_forecast import feeds
from epgnn.live_forecast.weather import aggregate
from epgnn.walk_forward import publish_json, sha256
from scripts.operations.check_morning_renewables import (
    ARCHIVE, REGION_ZONES, delivery_hours, morning_parameters, parse_morning_run, query,
)

DEFAULT_OUTPUT = ROOT / "runs/morning_price_study"
FIRST_DAY, LAST_DAY = "2026-06-01", "2026-09-30"
FEATURES = ["temperature_2m", "wind_power_proxy", "solar_power_proxy"]


def fetch(output, first_day, last_day, prior_receipts=(), *, zones=REGION_ZONES):
    geo_file = ROOT / "configs/live_weather_geography.json"
    geography = json.loads(geo_file.read_text())
    geography["zones"] = {zone: geography["zones"][zone] for zone in zones}
    points = [point for entry in geography["zones"].values() for point in entry["points"]]
    shards = output / "daily_weather"
    shards.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(first_day, last_day).strftime("%Y-%m-%d")
    lock = threading.Lock()
    next_call = 0.0
    receipts = {}
    for directory in (output / "receipts", *prior_receipts):
        for path in directory.glob("*.json"):
            receipt = json.loads(path.read_text())
            if receipt["endpoint"] == ARCHIVE:
                receipts[receipt["request_id"]] = (
                    pd.Timestamp(receipt["received_at"]).timestamp(),
                    len(receipt["parameters"]["latitude"].split(",")),
                )
    calls = deque(sorted(receipts.values()))
    announced = False

    def reserve():
        nonlocal next_call, announced
        while True:
            with lock:
                now = time.time()
                while calls and calls[0][0] <= now - 3600:
                    calls.popleft()
                wait = next_call - now
                if sum(cost for _, cost in calls) + len(points) > 5000:
                    wait = max(wait, calls[0][0] + 3600 - now + 0.1)
                    if not announced:
                        print("Waiting for the Open-Meteo hourly allowance to replenish", flush=True)
                        announced = True
                if wait <= 0:
                    calls.append((now, len(points)))
                    next_call = now + len(points) / 8
                    announced = False
                    return
            time.sleep(min(wait, 30))

    def load_run(issue, hours):
        params = morning_parameters(issue, points)
        reserve()
        raw, receipt = query(ARCHIVE, params, output / "receipts")
        if receipt["http_status"] != 200 or not raw:
            return None, f"archive response {receipt['http_status']}"
        try:
            fetched = parse_morning_run(raw, points)
            if fetched.duplicated(["point_id", "ts_utc"]).any():
                raise ValueError("Duplicate weather point-hours")
            # The timestamp on a radiation average marks the hour's end.
            radiation = fetched[["point_id", "ts_utc", "shortwave_radiation"]].copy()
            radiation["ts_utc"] -= pd.Timedelta(hours=1)
            delivered = fetched[fetched.ts_utc.isin(hours)].drop(columns="shortwave_radiation")
            delivered = delivered.merge(radiation, on=["point_id", "ts_utc"], how="left", validate="one_to_one")
            expected = pd.MultiIndex.from_product([[point["point_id"] for point in points], hours],
                                                   names=["point_id", "ts_utc"])
            delivered = delivered.set_index(["point_id", "ts_utc"]).reindex(expected)
            values = delivered[list(feeds.WEATHER_COLUMNS)].astype(float)
        except (ValueError, KeyError) as error:
            return None, str(error)
        return values, None

    def one_day(day):
        path = shards / f"{day}.parquet"
        if path.exists():
            if set(pd.read_parquet(path, columns=["zone"])["zone"]) != set(zones):
                raise ValueError(f"Cached weather zones differ from the request in {path}")
            return path, None
        issue = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
        cutoff = issue + pd.Timedelta(hours=10)
        hours = delivery_hours(day)
        primary, failure = load_run(issue, hours)
        earlier_issue, fallback_columns = None, []
        if primary is None or not np.isfinite(primary).all().all():
            earlier_issue = issue - pd.Timedelta(hours=6)
            earlier, fallback_failure = load_run(earlier_issue, hours)
            if earlier is None:
                return None, f"00 UTC: {failure or 'missing variables'}; prior 18 UTC: {fallback_failure}"
            fallback_columns = list(earlier.columns if primary is None else primary.columns[primary.isna().any()])
            primary = earlier if primary is None else primary.combine_first(earlier)
            print(f"{day}: prior 18 UTC fills {', '.join(fallback_columns)}", flush=True)
        if not np.isfinite(primary).all().all():
            return None, "Incomplete delivery fields after both eligible runs"
        point_zones = {point["point_id"]: point["zone"] for point in points}
        delivered = primary.reset_index()
        delivered["zone"] = delivered["point_id"].map(point_zones)
        weather = aggregate(delivered, geography)
        weather = weather.assign(delivery_day=day, run_initialization_utc=issue,
                                 forecast_cutoff_utc=cutoff)
        if earlier_issue is not None:
            weather = weather.assign(fallback_run_initialization_utc=earlier_issue,
                                     fallback_variables=", ".join(fallback_columns))
        temporary = path.with_suffix(".partial")
        weather.to_parquet(temporary, index=False)
        temporary.replace(path)
        return path, None

    paths, failures = [], {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for index, (day, (path, failure)) in enumerate(zip(days, pool.map(one_day, days), strict=True), 1):
            if failure:
                failures[day] = failure
                print(f"{day}: {failure}", flush=True)
            else:
                paths.append(path)
            if index % 10 == 0 or index == len(days):
                print(f"Weather panel: {len(paths)}/{len(days)} dates complete, {index} checked", flush=True)
    if paths:
        forecast_panel = pd.concat(map(pd.read_parquet, paths), ignore_index=True)
        fallback_days = {}
        if "fallback_variables" in forecast_panel:
            sources = forecast_panel[["delivery_day", "fallback_variables"]].dropna().drop_duplicates()
            fallback_days = dict(zip(sources.delivery_day, sources.fallback_variables, strict=True))
        temporary = output / "weather_inputs.partial"
        forecast_panel.to_parquet(temporary, index=False)
        temporary.replace(output / "weather_inputs.parquet")
    else:
        fallback_days = {}
    publish_json(output / "weather_coverage.json", {
        "zones": zones, "requested_period": [first_day, last_day],
        "source": "Open-Meteo ECMWF IFS 00:00 UTC initialization on D-1",
        "geography_sha256": sha256(geo_file), "weather_features": FEATURES,
        "expected_days": len(days), "complete_days": len(paths), "failures": failures,
        "fallback_18_utc_days": fallback_days,
        "radiation": "Previous-hour mean aligned from the end of the hour to its delivery start",
    })
    if failures:
        raise RuntimeError(f"{len(failures)} weather dates unavailable; rerun to repair missing dates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--first-day", default=FIRST_DAY)
    parser.add_argument("--last-day", default=LAST_DAY)
    parser.add_argument("--prior-receipts", nargs="*", type=Path, default=[])
    parser.add_argument("--zones", nargs="+", default=REGION_ZONES)
    args = parser.parse_args()
    first, last = pd.Timestamp(args.first_day), pd.Timestamp(args.last_day)
    if first > last:
        parser.error("The first delivery day must precede or equal the last delivery day")
    fetch(args.output, first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d"), args.prior_receipts,
          zones=tuple(dict.fromkeys(args.zones)))


if __name__ == "__main__":
    main()

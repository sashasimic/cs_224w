"""Build a cutoff-aligned zone panel from archived NOAA GFS 00 UTC runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from epgnn.live_forecast import feeds
from epgnn.live_forecast.weather import aggregate
from epgnn.paths import ROOT
from epgnn.walk_forward import publish_json
from scripts.operations.check_morning_renewables import delivery_hours

URL = "https://api.dynamical.org/v1/forecasts"
PRODUCT = "noaa-gfs-forecast"
STAC = f"https://stac.dynamical.org/{PRODUCT}/collection.json"
TEMP, U, V, SOLAR = VARIABLES = (
    "temperature_2m", "wind_u_100m", "wind_v_100m", "downward_short_wave_radiation_flux_surface",
)
UNITS = ("degree_Celsius", "m s-1", "m s-1", "W m-2")


def point_frame(result, point, issue, hours):
    forecast, = result["forecasts"]
    if result["queryId"] != point["point_id"] or pd.Timestamp(forecast["initTime"]) != issue:
        raise ValueError("Unexpected point or forecast initialization")
    selected = result["point"]["selected"]
    if any(abs(selected[key] - point[key]) > 0.13 for key in ("latitude", "longitude")):
        raise ValueError("GFS selected a point outside the expected grid cell")
    if tuple(result["variables"][var]["unit"] for var in VARIABLES) != UNITS:
        raise ValueError("Unexpected GFS units")
    data = pd.DataFrame(forecast["data"], index=pd.to_datetime(forecast["validTimes"], utc=True)).astype(float)
    lead = pd.Series(forecast["leadTimeHours"], index=data.index)
    if not data.index.is_unique or not (data.index == issue + pd.to_timedelta(lead, unit="h")).all():
        raise ValueError("Unexpected GFS lead times")
    # GFS reports an average since the start of the current six-hour block.
    # Recover an hourly average at its end, then align it to the delivery hour start.
    width = (lead - 1) % 6 + 1
    previous = data[SOLAR].shift().where(width > 1, 0)
    solar = (data[SOLAR] * width - previous * (width - 1)).clip(lower=0)
    solar.index -= pd.Timedelta(hours=1)
    delivered = pd.DataFrame({
        "ts_utc": hours, "temperature_2m": data.loc[hours, TEMP].to_numpy(),
        "wind_speed_100m": np.hypot(data.loc[hours, U], data.loc[hours, V]).to_numpy(),
        "shortwave_radiation": solar.loc[hours].to_numpy(),
        "zone": point["zone"], "point_id": point["point_id"],
    })
    if not np.isfinite(delivered[list(feeds.WEATHER_COLUMNS)]).all().all():
        raise ValueError("Missing weather in the archived delivery window")
    return delivered


def bulk(output, zones, first, last, dependencies, snapshot=None):
    """Read a pinned archive in monthly batches using Zarr's HTTP range reads."""
    import sys
    sys.path.append(str(dependencies))
    import icechunk
    import zarr

    geography_path = ROOT / "configs/live_weather_geography.json"
    geography = json.loads(geography_path.read_text())
    geography["zones"] = {zone: geography["zones"][zone] for zone in zones}
    points = pd.DataFrame([point for zone in geography["zones"].values() for point in zone["points"]])
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "manifest.json"
    earlier = json.loads(marker.read_text()) if marker.exists() else {}
    if earlier:
        href, snapshot = earlier["archive_url"], earlier["archive_snapshot"]
    else:
        with urlopen(STAC, timeout=30) as response:
            href = json.load(response)["assets"]["icechunk-https"]["href"]
    storage = icechunk.http_storage(href, opts={"timeout": "90s", "connect_timeout": "12s"})
    repo = icechunk.Repository.open(storage, config=icechunk.RepositoryConfig(max_concurrent_requests=32))
    session = repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session("main")
    manifest = {
        "archive_url": href, "archive_snapshot": session.snapshot_id, "zones": list(zones),
        "requested_period": [first, last], "geography_sha256": hashlib.sha256(geography_path.read_bytes()).hexdigest(),
        "source": "NOAA NWS NCEP GFS archived by dynamical.org, initialized D-1 at 00 UTC",
    }
    if earlier and earlier != manifest:
        raise ValueError("Archive extract requested different dates or geography")
    publish_json(marker, manifest)
    zarr.config.set({"async.concurrency": 32})
    root = zarr.open_group(store=session.store, mode="r", use_consolidated=False)
    arrays = {name: root[name] for name in VARIABLES}
    if tuple(array.attrs["units"] for array in arrays.values()) != UNITS:
        raise ValueError("Unexpected GFS archive units")
    lat, lon = (root[axis][:] for axis in ("latitude", "longitude"))
    ilat = np.abs(lat[:, None] - points.latitude.to_numpy()).argmin(axis=0)
    ilon = np.abs(lon[:, None] - points.longitude.to_numpy()).argmin(axis=0)
    ulat, y = np.unique(ilat, return_inverse=True)
    ulon, x = np.unique(ilon, return_inverse=True)
    all_runs = pd.DatetimeIndex(pd.to_datetime(root["init_time"][:], unit="s", utc=True))
    lead = np.arange(21, 49)
    if not np.array_equal(root["lead_time"][21:49], lead * 3600):
        raise ValueError("GFS archive no longer has hourly leads in the delivery window")
    width = ((lead[1:] - 1) % 6 + 1)[None, :, None]
    dates = pd.date_range(first, last)
    for month, month_days in pd.Series(dates).groupby(dates.strftime("%Y-%m"), sort=True):
        path = output / f"{month}.parquet"
        if path.exists():
            continue
        issues = pd.DatetimeIndex(month_days, tz="UTC") - pd.Timedelta(days=1)
        indexes = all_runs.get_indexer(issues)
        if (indexes == -1).any():
            raise ValueError(f"Missing initialization coordinates in {month}")
        started = time.monotonic()
        for attempt in range(3):
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    values = list(pool.map(lambda a: a.oindex[indexes, 21:49, ulat, ulon][:, :, y, x],
                                           arrays.values()))
            except (OSError, RuntimeError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
            else:
                break
        temp, u, v, accumulated = values
        solar = np.maximum(accumulated[:, 1:] * width - accumulated[:, :-1] * (width - 1), 0)
        wind = np.hypot(u, v)
        frames = []
        for i, issue in enumerate(issues):
            day = month_days.iloc[i].strftime("%Y-%m-%d")
            hours = delivery_hours(day)
            slots = ((hours - issue) / pd.Timedelta(hours=1)).astype(int).to_numpy() - lead[0]
            raw = pd.DataFrame({
                "ts_utc": hours.repeat(len(points)), "zone": np.tile(points.zone, len(hours)),
                "point_id": np.tile(points.point_id, len(hours)), "temperature_2m": temp[i, slots].ravel(),
                "wind_speed_100m": wind[i, slots].ravel(), "shortwave_radiation": solar[i, slots].ravel(),
            })
            frame = aggregate(raw, geography).assign(
                delivery_day=day, run_initialization_utc=issue, forecast_cutoff_utc=issue + pd.Timedelta(hours=10),
            )
            frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        available = frame[["temperature_2m", "wind_power_proxy", "solar_power_proxy"]].notna().all(axis=1)
        part = path.with_suffix(".partial")
        frame.loc[available].to_parquet(part, index=False)
        part.replace(path)
        print(f"{month}: {available.sum():,}/{len(frame):,} forecast zone-hours in {time.monotonic()-started:.0f}s", flush=True)
    months = dates.strftime("%Y-%m").unique()
    rows = sum(len(pd.read_parquet(output / f"{month}.parquet", columns=["zone"])) for month in months)
    publish_json(output / "weather_coverage.json", manifest | {"months": len(months), "available_zone_hours": rows})


def collect(output, zones, first, last):
    geography_path = ROOT / "configs/live_weather_geography.json"
    geography = json.loads(geography_path.read_text())
    geography["zones"] = {zone: geography["zones"][zone] for zone in zones}
    points = [point for zone in geography["zones"].values() for point in zone["points"]]
    shards = output / "daily_weather"
    receipts = output / "receipts"
    shards.mkdir(parents=True, exist_ok=True)
    receipts.mkdir(exist_ok=True)
    dates = pd.date_range(first, last).strftime("%Y-%m-%d")
    lock = threading.Lock()
    next_request = 0.0

    def batch(issue, group):
        queries = [{
            "queryId": point["point_id"], "location": {k: point[k] for k in ("latitude", "longitude")},
            "dataProductId": PRODUCT, "variables": VARIABLES, "initTime": issue.isoformat(),
            "maxLeadTimeHours": 48,
        } for point in group]
        body = json.dumps({"queries": queries}).encode()
        key = hashlib.sha256(body).hexdigest()
        path = receipts / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())["response"]["results"]
        request = Request(URL, data=body, headers={"Content-Type": "application/json", "User-Agent": "EPGNN-Research/1.0"})
        nonlocal next_request
        for attempt in range(5):
            with lock:
                time.sleep(max(0, next_request - time.monotonic()))
                next_request = time.monotonic() + 0.65
            try:
                with urlopen(request, timeout=75) as response:
                    result = json.load(response)
            except HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else min(60, 5 * (2 ** attempt))
                with lock:
                    next_request = max(next_request, time.monotonic() + wait)
            except (URLError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
            else:
                if len(result["results"]) != len(group):
                    raise ValueError("Incomplete GFS point batch")
                publish_json(path, {"request": queries, "response": result, "received_at": feeds.now()})
                return result["results"]

    def one_day(day):
        path = shards / f"{day}.parquet"
        if path.exists():
            if set(pd.read_parquet(path, columns=["zone"]).zone) != set(zones):
                raise ValueError(f"Cached forecast has different zones in {path}")
            return path
        issue = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
        hours = delivery_hours(day)
        frames, snapshots = [], set()
        for start in range(0, len(points), 8):
            group = points[start:start + 8]
            for result, point in zip(batch(issue, group), group, strict=True):
                frames.append(point_frame(result, point, issue, hours))
                snapshots.add(result["snapshotId"])
        weather = aggregate(pd.concat(frames, ignore_index=True), geography)
        weather = weather.assign(delivery_day=day, run_initialization_utc=issue,
                                 forecast_cutoff_utc=issue + pd.Timedelta(hours=10),
                                 source=PRODUCT, snapshots=", ".join(sorted(snapshots)))
        part = path.with_suffix(".partial")
        weather.to_parquet(part, index=False)
        part.replace(path)
        return path

    paths = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, path in enumerate(pool.map(one_day, dates), 1):
            paths.append(path)
            if i == 1 or i % 10 == 0 or i == len(dates):
                print(f"NOAA GFS morning panel: {i}/{len(dates)} delivery dates complete", flush=True)
    panel = pd.concat(map(pd.read_parquet, paths), ignore_index=True)
    part = output / "weather_inputs.partial"
    panel.to_parquet(part, index=False)
    part.replace(output / "weather_inputs.parquet")
    publish_json(output / "weather_coverage.json", {
        "source": "NOAA NWS NCEP GFS via dynamical.org, named 00 UTC initialization on D-1",
        "zones": zones, "requested_period": [first, last], "complete_days": len(paths),
        "geography_sha256": hashlib.sha256(geography_path.read_bytes()).hexdigest(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--zones", required=True, nargs="+")
    parser.add_argument("--first-day", required=True)
    parser.add_argument("--last-day", required=True)
    parser.add_argument("--archive-dependencies", type=Path, help="Use bulk pinned Icechunk reads with these libraries")
    parser.add_argument("--archive-snapshot")
    args = parser.parse_args()
    zones = tuple(dict.fromkeys(args.zones))
    if args.archive_dependencies:
        bulk(args.output, zones, args.first_day, args.last_day, args.archive_dependencies, args.archive_snapshot)
    else:
        collect(args.output, zones, args.first_day, args.last_day)


if __name__ == "__main__":
    main()

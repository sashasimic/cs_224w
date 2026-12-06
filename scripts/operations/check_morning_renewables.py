"""Sample next-day renewable-input coverage at the project's morning cutoff."""
import argparse
import hashlib
import json
import sys
import time
from datetime import timedelta
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from epgnn.live_forecast import feeds, weather
from epgnn.walk_forward import publish_json

ARCHIVE = "https://single-runs-api.open-meteo.com/v1/forecast"
REGION_ZONES = ("DE_LU", "FR", "DK_1", "ES", "NL", "PL")
DELIVERY_DAYS = ("2024-03-31", "2024-08-15", "2025-01-17", "2025-10-26", "2026-07-15", "2026-11-15")
SOURCES = {"B16": "solar", "B18": "offshore_wind", "B19": "onshore_wind"}
IFS_49R1_OPERATIONAL = pd.Timestamp("2024-11-12T06:00:00Z")


def delivery_hours(day):
    local = pd.Timestamp(day, tz="Europe/Brussels")
    end = local + pd.DateOffset(days=1)
    return pd.date_range(local, end, freq="h", inclusive="left").tz_convert("UTC")


def query(endpoint, params, directory, secret=None):
    public = {k: v for k, v in params.items() if k != "securityToken"}
    # Reuse successful captures so a retry can resume after rate limiting.
    key = hashlib.sha256(json.dumps([endpoint, public], sort_keys=True).encode()).hexdigest()
    receipt_path = directory / (key + ".json")
    raw_path = directory / (key + ".raw")
    if receipt_path.exists() and raw_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if receipt["http_status"] == 200:
            return raw_path.read_bytes(), receipt
    time.sleep(0.6)
    return feeds.capture(endpoint, params, directory, secret=secret, timeout=25)


def morning_parameters(issue, points):
    return {
        "latitude": ",".join(str(p["latitude"]) for p in points),
        "longitude": ",".join(str(p["longitude"]) for p in points),
        "hourly": ",".join(feeds.WEATHER_COLUMNS), "run": issue.strftime("%Y-%m-%dT%H:%M"),
        "models": "ecmwf_ifs", "forecast_days": 3, "timeformat": "unixtime",
        "wind_speed_unit": "ms", "timezone": "GMT",
    }


def parse_morning_run(raw, points):
    records = json.loads(raw)
    if not isinstance(records, list) or len(records) != len(points):
        raise ValueError("The archive returned an unexpected number of forecast locations")
    frames = []
    for point, record in zip(points, records, strict=True):
        variables = record.get("hourly", {})
        units = record.get("hourly_units", {})
        if (not all(key in variables for key in ("time", *feeds.WEATHER_COLUMNS))
                or any(units.get(key) != unit for key, unit in
                       zip(feeds.WEATHER_COLUMNS, ("°C", "m/s", "W/m²"), strict=True))
                or abs(record["latitude"] - point["latitude"]) > 0.6
                or abs(record["longitude"] - point["longitude"]) > 0.6):
            raise ValueError("The archived forecast has unexpected variables, units or coordinates")
        frame = pd.DataFrame({column: variables[column] for column in feeds.WEATHER_COLUMNS})
        frame["ts_utc"] = pd.to_datetime(variables["time"], unit="s", utc=True)
        frames.append(frame.assign(zone=point["zone"], point_id=point["point_id"]))
    return pd.concat(frames, ignore_index=True)


def morning_run(day, zone, geography, directory):
    hours = delivery_hours(day)
    issue = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
    cutoff = issue + pd.Timedelta(hours=10)
    points = geography["zones"][zone]["points"]
    raw, receipt = query(ARCHIVE, morning_parameters(issue, points), directory)
    row = {
        "zone": zone, "delivery_day": day, "run_initialization_utc": issue.isoformat(),
        "cutoff_utc": cutoff.isoformat(), "expected_hours": len(hours), "complete_hours": 0,
        "weather_status": receipt["status"], "weather_http": receipt["http_status"],
        "archive_kind": "hindcast" if issue < IFS_49R1_OPERATIONAL else "operational-era archive",
    }
    if not raw:
        return row, None
    try:
        combined = parse_morning_run(raw, points)
    except (ValueError, KeyError):
        return row | {"weather_status": "unexpected_response"}, None
    delivered = combined[combined.ts_utc.isin(hours)]
    if delivered.duplicated(["point_id", "ts_utc"]).any():
        return row | {"weather_status": "duplicate_hours"}, None
    aggregated = weather.aggregate(delivered, geography) if len(delivered) else None
    if aggregated is None:
        return row | {"weather_status": "no_delivery_hours"}, None
    columns = ["wind_power_proxy", "solar_power_proxy"]
    row["complete_hours"] = int(aggregated[columns].notna().all(axis=1).sum())
    row["weather_status"] = "complete" if row["complete_hours"] == len(hours) else "partial"
    return row, aggregated.assign(run_initialization_utc=issue, forecast_cutoff_utc=cutoff,
                                  delivery_day=day, archive_kind=row["archive_kind"])


def renewable_document(day, eic, directory, token):
    hours = delivery_hours(day)
    end = hours[-1] + timedelta(hours=1)
    raw, receipt = query(feeds.ENTSOE, {
        "documentType": "A69", "processType": "A01", "in_Domain": eic,
        "periodStart": hours[0].strftime("%Y%m%d%H%M"), "periodEnd": end.strftime("%Y%m%d%H%M"),
        "securityToken": token,
    }, directory, secret=token)
    row = {"a69_http": receipt["http_status"], "a69_status": receipt["status"]}
    if not raw:
        return row
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return row | {"a69_status": "invalid_xml"}
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    if root.tag == "Acknowledgement_MarketDocument":
        return row | {"a69_status": "acknowledgement", "a69_reason_code": root.findtext(".//Reason/code")}

    received = {category: set() for category in SOURCES.values()}
    created = root.findtext("createdDateTime")
    row["a69_document_created_at"] = created
    row["a69_created_on_retrieval_day"] = bool(created and created[:10] == receipt["received_at"][:10])
    for series in root.findall("TimeSeries"):
        category = SOURCES.get(series.findtext("MktPSRType/psrType"))
        curve = series.findtext("curveType")
        if category is None or curve not in ("A01", "A03"):
            continue
        for period in series.findall("Period"):
            resolution = feeds.RESOLUTIONS.get(period.findtext("resolution"))
            if resolution is None:
                continue
            start = pd.Timestamp(period.findtext("timeInterval/start"))
            stop = pd.Timestamp(period.findtext("timeInterval/end"))
            positions = sorted(int(point.findtext("position")) for point in period.findall("Point")
                               if point.findtext("quantity") is not None)
            limit = int((stop - start).total_seconds() / 60 / resolution)
            for index, position in enumerate(positions):
                next_pos = positions[index + 1] if index + 1 < len(positions) else limit + 1
                length = next_pos - position if curve == "A03" else 1
                first = start + pd.Timedelta(minutes=resolution * (position - 1))
                for minute in range(resolution * length):
                    stamp = first + pd.Timedelta(minutes=minute)
                    if hours[0] <= stamp < end:
                        received[category].add(stamp)
    for category, values in received.items():
        counts = pd.Series([value.floor("h") for value in values], dtype="datetime64[ns, UTC]").value_counts()
        row[f"a69_{category}_hours"] = int((counts == 60).sum())
    row["a69_status"] = "returned_series" if any(received.values()) else "no_delivery_series"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/forecast_inputs_study/coverage")
    parser.add_argument("--smoke", action="store_true", help="Check one zone and one delivery day")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    geography = json.loads((ROOT / "configs/live_weather_geography.json").read_text())
    roster = {item["zone"]: item["eic"] for item in json.loads((ROOT / "configs/live_forecast_zones.json").read_text())}
    token = feeds.credential()
    rows, frames = [], []
    zones = REGION_ZONES[:1] if args.smoke else REGION_ZONES
    days = DELIVERY_DAYS[:1] if args.smoke else DELIVERY_DAYS
    for day in days:
        for zone in zones:
            row, values = morning_run(day, zone, geography, args.output / "receipts")
            rows.append(row | renewable_document(day, roster[zone], args.output / "receipts", token))
            if values is not None:
                frames.append(values)
            print(day, zone, row["weather_status"], row["complete_hours"], rows[-1]["a69_status"], flush=True)
    pd.DataFrame(rows).to_csv(args.output / "coverage.csv", index=False)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(args.output / "weather_proxies.parquet", index=False)
    publish_json(args.output / "summary.json", {
        "source": "Open-Meteo ECMWF IFS Single Runs API, 00:00 UTC initialized on D-1",
        "zones": zones, "delivery_days": days,
        "complete_zone_hours": sum(r["complete_hours"] for r in rows),
        "expected_zone_hours": sum(r["expected_hours"] for r in rows),
        "complete_zone_days": sum(r["weather_status"] == "complete" for r in rows),
        "by_archive_kind": {
            kind: {metric: sum(r[metric] for r in rows if r["archive_kind"] == kind)
                   for metric in ("expected_hours", "complete_hours")}
            for kind in sorted({r["archive_kind"] for r in rows})
        },
        "a69_zone_days_returning_series": sum(r["a69_status"] == "returned_series" for r in rows),
        "a69_documents_dated_retrieval_day": sum(r.get("a69_created_on_retrieval_day", False) for r in rows),
        "timing": "The provider documents typical 04:00–06:00 UTC availability for 00:00 UTC global runs. Archive retrieval verifies initialization and coverage, not historical arrival timestamps. Cycle 49r1 became operational on 2024-11-12 at 06:00 UTC. Earlier 49r1 samples are hindcasts.",
        "a69_timing": "Retrospective A01 responses do not establish an original pre-cutoff issuance time. The standard snapshot is from 18:00 Brussels time.",
        "proxy_units": "Wind and solar power proxies are fractions. Installed capacity and generation calibration are needed to estimate MW.",
    })


if __name__ == "__main__":
    main()

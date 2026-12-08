"""Export the archived GFS inputs and training-only scaled columns for sharing."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


WEATHER = ["temperature_2m", "wind_power_proxy", "solar_power_proxy"]
DIAGNOSTICS = ["wind_speed_100m", "shortwave_radiation"]
TIMES = ["ts_utc", "run_initialization_utc", "forecast_cutoff_utc"]
KEY = ["ts_utc", "zone"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(archive, split_path, geography_path, output):
    source = json.loads((archive / "manifest.json").read_text())
    if sha256(geography_path) != source["geography_sha256"]:
        raise ValueError("The geography file differs from the archived extraction")
    calendar = json.loads(split_path.read_text())
    zones = source["zones"]
    first, last = source["requested_period"]
    paths = [archive / f"{month}.parquet" for month in pd.period_range(first, last, freq="M")]
    columns = [*KEY, "delivery_day", *TIMES[1:], *WEATHER, *DIAGNOSTICS]
    panel = pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)
    panel = panel.sort_values(KEY, ignore_index=True)
    if set(panel.zone) != set(zones) or panel.duplicated(KEY).any():
        raise ValueError("The panel must contain the declared zones and unique UTC zone-hours")
    if not np.isfinite(panel[WEATHER + DIAGNOSTICS]).all().all():
        raise ValueError("The panel contains incomplete weather values")
    for column in TIMES:
        panel[column] = pd.to_datetime(panel[column], utc=True)
    market_day = panel.ts_utc.dt.tz_convert("Europe/Brussels").dt.strftime("%Y-%m-%d")
    issue = pd.to_datetime(panel.delivery_day, utc=True) - pd.Timedelta(days=1)
    if not (panel.delivery_day.eq(market_day) & market_day.between(first, last)).all():
        raise ValueError("A delivery hour does not match the declared Brussels calendar")
    if not (panel.run_initialization_utc.eq(issue)
            & panel.forecast_cutoff_utc.eq(issue + pd.Timedelta(hours=10))).all():
        raise ValueError("Expected the previous day's 00 UTC GFS run and 10 UTC cutoff")

    panel["split"] = pd.Series(index=panel.index, dtype="string")
    for split, dates in calendar["splits"].items():
        selected = panel.delivery_day.between(*dates)
        if panel.loc[selected, "split"].notna().any():
            raise ValueError("The split calendar overlaps")
        panel.loc[selected, "split"] = split
    if panel.split.isna().any():
        raise ValueError("The split calendar does not cover every exported delivery date")
    fit = panel.loc[panel.delivery_day.between(*calendar["train_all"])].groupby("zone")[WEATHER]
    means, scales = fit.mean(), fit.std(ddof=0).replace(0, 1)
    if set(means.index) != set(zones):
        raise ValueError("The fitting split needs archived forecasts for every exported zone")
    panel[[f"{name}_z" for name in WEATHER]] = (
        (panel[WEATHER].to_numpy() - means.loc[panel.zone].to_numpy()) / scales.loc[panel.zone].to_numpy()
    ).astype(np.float32)

    geography = json.loads(geography_path.read_text())
    points = pd.DataFrame([point for zone in zones for point in geography["zones"][zone]["points"]])
    points = points[["zone", "point_id", "latitude", "longitude", "population_weight", "area_weight"]]
    start = pd.Timestamp(first, tz="Europe/Brussels")
    end = pd.Timestamp(last, tz="Europe/Brussels") + pd.DateOffset(days=1)
    expected = len(zones) * int((end - start) / pd.Timedelta(hours=1))

    output.mkdir(parents=True, exist_ok=True)
    parquet = output / "morning_weather.parquet"
    temporary = parquet.with_suffix(".partial")
    panel.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(parquet)
    point_file = output / "weather_points.csv"
    points.to_csv(point_file, index=False)
    manifest = {
        "schema_version": 1, "archive": source,
        "archive_month_sha256": {path.name: sha256(path) for path in paths},
        "sort_and_join_key": KEY, "rows": len(panel), "expected_zone_hours": expected,
        "rows_by_split": panel.groupby("split").size().to_dict(),
        "split_dates_inclusive": calendar["splits"], "scale_fit_period": calendar["train_all"],
        "scalers": {"features": WEATHER, "mean": means.to_dict(orient="index"),
                    "std": scales.to_dict(orient="index")},
        "file_sha256": {file.name: sha256(file) for file in (parquet, point_file)},
    }
    marker = output / "manifest.json"
    temporary = marker.with_suffix(".partial")
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    temporary.replace(marker)
    print(f"{len(panel):,}/{expected:,} forecast zone-hours written to {parquet}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Directory of monthly GFS parquet shards")
    parser.add_argument("--splits", type=Path, required=True, help="Project split calendar JSON")
    parser.add_argument("--geography", type=Path, required=True, help="Pinned bidding-zone geography JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.splits, args.geography, args.output)


if __name__ == "__main__":
    main()

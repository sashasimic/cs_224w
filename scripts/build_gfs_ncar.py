"""Turn the GFS forecasts downloaded by scripts/fetch_gfs_ncar.py into the hourly zone table of morning_weather_gfs.

    python scripts/build_gfs_ncar.py --first-day 2016-01-01 --last-day 2021-12-31

NCAR's archive has every third forecast hour; morning_weather_gfs has every hour. So, for every weather point:
  - temperature and the two wind parts are interpolated in a straight line between the forecast hours around the hour
    (the delivery hour's value is the forecast for the start of the hour, as in morning_weather_gfs)
  - solar radiation comes as averages over 3-hour blocks. Each block's average is spread over its three hours in
    proportion to the sunlight at the top of the atmosphere in each hour (from the sun's position), so that sunrise
    and sunset fall in the right hour. The three hours still average to the block's value.
Then the points are joined into zone values exactly as morning_weather_gfs does it (its aggregate step):
  - wind_power_proxy   a generic wind turbine curve at each point: 0 below 3 m/s, rising with the cube of the wind
                       speed to 1 at 12 m/s, 0 from 25 m/s (storm shutdown); averaged with the points' land-area weights
  - solar_power_proxy  solar radiation / 1000 W/m2, 0.4% lower per degree above 25 C, between 0 and 1; area weights
  - temperature_2m     averaged with the points' population weights
Output: tmp/gfs_ncar/morning_weather_ncar.parquet, with the columns of morning_weather_gfs that the model inputs use.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
POINTS = ROOT / "tmp" / "gfs_ncar" / "points"
OUTPUT = ROOT / "tmp" / "gfs_ncar" / "morning_weather_ncar.parquet"


def delivery_hours(day: str) -> pd.DatetimeIndex:
    """The UTC start of every hour of delivery day `day` (a calendar day in Brussels time: 23, 24 or 25 hours)."""
    local = pd.Timestamp(day, tz="Europe/Brussels")
    return pd.date_range(local, local + pd.DateOffset(days=1), freq="h", inclusive="left").tz_convert("UTC")


def sun_height(times: pd.DatetimeIndex, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """The cosine of the sun's zenith angle (0 when the sun is below the horizon): (times, points).
    Standard approximation of the sun's position (declination and hour angle), good to a fraction of a degree."""
    day_of_year = times.dayofyear.to_numpy()[:, None]
    hour = (times.hour + times.minute / 60).to_numpy()[:, None]
    angle = 2 * np.pi / 365 * (day_of_year - 1 + (hour - 12) / 24)
    declination = (0.006918 - 0.399912 * np.cos(angle) + 0.070257 * np.sin(angle) - 0.006758 * np.cos(2 * angle)
                   + 0.000907 * np.sin(2 * angle) - 0.002697 * np.cos(3 * angle) + 0.00148 * np.sin(3 * angle))
    equation_of_time = 229.18 * (0.000075 + 0.001868 * np.cos(angle) - 0.032077 * np.sin(angle)
                                 - 0.014615 * np.cos(2 * angle) - 0.040849 * np.sin(2 * angle))      # minutes
    solar_time = hour * 60 + equation_of_time + 4 * longitude[None, :]                                # minutes
    hour_angle = np.radians(solar_time / 4 - 180)
    lat = np.radians(latitude)[None, :]
    cosine = np.sin(lat) * np.sin(declination) + np.cos(lat) * np.cos(declination) * np.cos(hour_angle)
    return np.maximum(cosine, 0.0)


# values outside these limits can only come from a damaged file (one GFS hour in 2016 has 0 kelvin at half the points)
IMPOSSIBLE = {"temperature_2m": (-90, 60), "wind_u_100m": (-90, 90), "wind_v_100m": (-90, 90),
              "solar_average": (-1, 1400), "solar_hours": (0, 7)}


def fill_missing(series: np.ndarray) -> np.ndarray:
    """(points, forecast hours) with missing values filled in a straight line from the forecast hours around them
    (from the nearest one at either end). A forecast hour NCAR does not have, or a damaged value, is rare: a handful
    in 2016 to 2021."""
    filled = series.copy()
    for row in np.flatnonzero(np.isnan(series).any(axis=1)):
        known = np.isfinite(series[row])
        if known.any():
            filled[row] = np.interp(np.arange(series.shape[1]), np.flatnonzero(known), series[row, known])
    return filled


def hourly_points(points: pd.DataFrame, run: pd.Timestamp, hours: pd.DatetimeIndex, solar_shape: bool = True) -> pd.DataFrame:
    """One delivery day's hourly values at every weather point, from the 3-hourly forecast `points`
    (the rows of one tmp/gfs_ncar/points/<day>.parquet file: forecast hours 21, 24, ..., 48)."""
    points = points.sort_values(["point_id", "lead"])
    point_ids = points["point_id"].unique()
    leads = np.sort(points["lead"].unique())
    assert list(leads) == list(range(21, 49, 3)), "expected the forecast hours 21, 24, ..., 48"

    def grid(name: str) -> np.ndarray:
        """A column as (points, forecast hours), with physically impossible values (a damaged file) as missing."""
        values = points[name].to_numpy("float64").reshape(len(point_ids), len(leads))
        low, high = IMPOSSIBLE[name]
        return np.where((values > low) & (values < high), values, np.nan)

    # where each delivery hour starts, in hours after the run: 22 or 23 up to 46 or 47
    hour_leads = ((hours - run) / pd.Timedelta(hours=1)).to_numpy()

    # temperature and wind: a straight line between the two forecast hours around the start of each delivery hour
    position = (hour_leads - leads[0]) / 3                     # 0 at forecast hour 21, 1 at 24, ...
    left = np.minimum(np.floor(position).astype(int), len(leads) - 2)
    fraction = position - left
    values = {}
    for name in ("temperature_2m", "wind_u_100m", "wind_v_100m"):
        series = fill_missing(grid(name))
        values[name] = series[:, left] * (1 - fraction) + series[:, left + 1] * fraction

    # solar: the average over each 3-hour block that ends at a forecast hour. A 3-hour average is the block
    # itself; a 6-hour average also covers the block before it, so this block = 2 x (6-hour average) - (block before).
    average, hours_covered = grid("solar_average"), grid("solar_hours")
    block = average.copy()
    six = hours_covered == 6
    block[six] = (2 * average - np.roll(average, 1, axis=1))[six]
    block = fill_missing(np.maximum(block, 0.0))               # rounding can give a tiny negative number at night

    # the block each delivery hour [h, h + 1] falls in: the one that ends at the next multiple of 3
    block_of_hour = ((hour_leads - leads[0]) // 3 + 1).astype(int)
    solar = block[:, block_of_hour]

    if solar_shape:
        # spread each block's average over its three hours by the sunlight at the top of the atmosphere,
        # computed every 10 minutes from forecast hour 18 to 48
        latitude = points.groupby("point_id", sort=True)["grid_latitude"].first().to_numpy()
        longitude = points.groupby("point_id", sort=True)["grid_longitude"].first().to_numpy()
        steps = run + pd.to_timedelta(np.arange(18 * 6, 48 * 6) * 10, unit="min")
        sun = sun_height(pd.DatetimeIndex(steps), latitude, longitude).T          # (points, steps)
        hour_step = ((hour_leads - 18) * 6).astype(int)                            # first 10-minute step of each hour
        block_step = ((leads[block_of_hour] - 3 - 18) * 6).astype(int)             # first step of its block
        in_hour = np.stack([sun[:, s:s + 6].mean(axis=1) for s in hour_step], axis=1)
        in_block = np.stack([sun[:, s:s + 18].mean(axis=1) for s in block_step], axis=1)
        solar = np.where(in_block > 0, solar * in_hour / np.where(in_block > 0, in_block, 1), solar)

    point_zone = points.groupby("point_id", sort=True)["zone"].first()
    return pd.DataFrame({
        "ts_utc": np.tile(hours, len(point_ids)),
        "point_id": np.repeat(point_ids, len(hours)),
        "zone": np.repeat(point_zone.loc[point_ids].to_numpy(), len(hours)),
        "temperature_2m": values["temperature_2m"].ravel(),
        "wind_speed_100m": np.hypot(values["wind_u_100m"], values["wind_v_100m"]).ravel(),
        "shortwave_radiation": solar.ravel(),
    })


def zone_values(hourly: pd.DataFrame, geography: dict) -> pd.DataFrame:
    """Points -> zones, the same formulas and weights as morning_weather_gfs (its aggregate step)."""
    weights = pd.DataFrame([point for zone in geography["zones"].values() for point in zone["points"]])
    frame = hourly.merge(weights[["point_id", "population_weight", "area_weight"]], on="point_id", validate="many_to_one")
    temperature, wind, solar = (frame[name].to_numpy(float) for name in ("temperature_2m", "wind_speed_100m", "shortwave_radiation"))

    # generic power curves at each point, before averaging
    wind_power = np.clip((wind ** 3 - 3 ** 3) / (12 ** 3 - 3 ** 3), 0, 1)
    wind_power[wind >= 25] = 0
    frame["wind_power_proxy"] = wind_power
    frame["solar_power_proxy"] = np.clip(solar / 1000 * (1 - 0.004 * (temperature - 25)), 0, 1)

    # weighted averages over each zone's points: population weights for temperature, land area for the rest
    columns = ["temperature_2m", "wind_speed_100m", "shortwave_radiation", "wind_power_proxy", "solar_power_proxy"]
    for name in columns:
        weight = frame["population_weight"] if name == "temperature_2m" else frame["area_weight"]
        frame[name] = frame[name] * weight
    return frame.groupby(["ts_utc", "zone"], as_index=False)[columns].sum()


def build(days: list[str], solar_shape: bool = True) -> pd.DataFrame:
    """The hourly zone table for the delivery days `days`."""
    geography = json.loads((ROOT / "configs" / "live_weather_geography.json").read_text())
    frames = []
    for day in days:
        path = POINTS / f"{day}.parquet"
        if not path.exists():
            continue                                    # a day NCAR does not have: no row, as in morning_weather_gfs
        run = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
        hourly = hourly_points(pd.read_parquet(path), run, delivery_hours(day), solar_shape)
        zones = zone_values(hourly, geography)
        zones["delivery_day"] = day
        zones["run_initialization_utc"] = run
        zones["forecast_cutoff_utc"] = run + pd.Timedelta(hours=10)
        frames.append(zones)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first-day", required=True)
    parser.add_argument("--last-day", required=True)
    args = parser.parse_args()
    days = [day.strftime("%Y-%m-%d") for day in pd.date_range(args.first_day, args.last_day)]
    table = build(days)
    table.to_parquet(OUTPUT, index=False)
    print(f"{len(table):,} zone-hours, {table.delivery_day.nunique()} days -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

"""Download the NOAA GFS morning weather forecast for 2016 to 2021 from NCAR's archive.

    python scripts/fetch_gfs_ncar.py --first-day 2016-01-01 --last-day 2021-12-31

Why. The morning weather the best model reads (dataset morning_weather_gfs) starts in May 2021, because the free
archive it was downloaded from starts then. NCAR's archive (dataset d084001, "NCEP GFS 0.25 Degree Global Forecast
Grids Historical Archive") keeps the same GFS forecasts from 2015, but only every third forecast hour.

What. For every delivery day D: the GFS run that starts at 00:00 UTC on D-1 (the same run as morning_weather_gfs),
at the forecast hours 21, 24, ..., 48, which cover day D. NCAR's THREDDS server cuts each file to a box around the
weather points, so a request is about 1 MB instead of the 224 MB file. Each point takes the grid cell nearest to it,
as in morning_weather_gfs. The result is one small file per delivery day:

    tmp/gfs_ncar/points/<D>.parquet   one row per (weather point, forecast hour):
        temperature_2m        degrees Celsius, at that forecast hour
        wind_u_100m           wind at 100 m, east part, m/s
        wind_v_100m           wind at 100 m, north part, m/s
        solar_average         downward solar radiation at the surface, W/m2, averaged over the `solar_hours` hours
                              before that forecast hour (GFS averages over 3 or 6 hours)

scripts/build_gfs_ncar.py turns these files into the hourly zone table. The weather points are the 270 points (six
per zone) of configs/live_weather_geography.json, the file morning_weather_gfs was built with.
"""
import argparse
import http.client
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tmp" / "gfs_ncar" / "points"
SERVER = "https://thredds.rda.ucar.edu/thredds/ncss/grid/files/d084001"
LEADS = list(range(21, 49, 3))          # forecast hours 21, 24, ..., 48 of the 00:00 UTC run on D-1
BOX = dict(north=71, south=35, west=-10, east=30)     # holds every weather point (latitude 35.2 to 70.4, longitude -9.1 to 29.0)
TOO_MANY_REQUESTS: list[float] = []      # times the server answered "429 Too Many Requests", for the log
TEMPERATURE = "Temperature_height_above_ground"
WIND_U = "u-component_of_wind_height_above_ground"
WIND_V = "v-component_of_wind_height_above_ground"


def solar_variable(lead: int) -> str:
    """GFS averages solar radiation over 6-hour blocks: 3 hours into a block the file holds the 3-hour average,
    at the end of the block the 6-hour average."""
    return f"Downward_Shortwave_Radiation_Flux_surface_{3 if lead % 6 == 3 else 6}_Hour_Average"


def weather_points() -> pd.DataFrame:
    """The 270 weather points: point_id, zone, latitude, longitude."""
    geography = json.loads((ROOT / "configs" / "live_weather_geography.json").read_text())
    points = [point for zone in geography["zones"].values() for point in zone["points"]]
    return pd.DataFrame(points)[["point_id", "zone", "latitude", "longitude"]]


def download(run: pd.Timestamp, lead: int) -> bytes:
    """One forecast hour of one run, cut to BOX, as netCDF bytes. Retries when the server is busy."""
    variables = [TEMPERATURE, WIND_U, WIND_V, solar_variable(lead)]
    query = "&".join([f"var={name}" for name in variables] + [f"{key}={value}" for key, value in BOX.items()]
                     + ["accept=netcdf"])
    url = f"{SERVER}/{run:%Y}/{run:%Y%m%d}/gfs.0p25.{run:%Y%m%d%H}.f{lead:03d}.grib2?{query}"
    for attempt in range(8):
        try:
            with urlopen(Request(url, headers={"User-Agent": "research-script"}), timeout=180) as response:
                return response.read()
        except HTTPError as error:
            if error.code in (400, 404) or attempt == 7:
                raise
            if error.code == 429:
                # the server asks us to slow down: wait as long as it says, else a few seconds
                TOO_MANY_REQUESTS.append(time.time())
                wait = error.headers.get("Retry-After", "")
                time.sleep(float(wait) if wait.isdigit() else 3 * (attempt + 1))
                continue
        except (URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            # a network error, or a reply cut off in the middle (http.client.IncompleteRead): try again
            if attempt == 7:
                raise
        time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def read_points(data: bytes, run: pd.Timestamp, lead: int, points: pd.DataFrame) -> pd.DataFrame:
    """The four values at every weather point, from one downloaded file, with checks that it is the file asked for."""
    with netcdf_file(io.BytesIO(data), "r", mmap=False) as file:
        variables = file.variables

        def array(name: str) -> np.ndarray:
            return np.array(variables[name].data)

        # the run and the forecast hour: times are "Hour since <the run's day>"
        units = variables["reftime"].units.decode()
        base = pd.Timestamp(units.split("since ")[1])
        if base + pd.Timedelta(hours=float(array("reftime"))) != run:
            raise ValueError(f"{run} f{lead}: the file is for another run ({units})")

        # the grid cell nearest to each point (longitudes come as 0 to 360)
        latitudes = array("latitude")
        longitudes = (array("longitude") + 180) % 360 - 180
        row = np.abs(latitudes[:, None] - points.latitude.to_numpy()).argmin(axis=0)
        column = np.abs(longitudes[:, None] - points.longitude.to_numpy()).argmin(axis=0)
        if (np.abs(latitudes[row] - points.latitude.to_numpy()) > 0.13).any() or \
                (np.abs(longitudes[column] - points.longitude.to_numpy()) > 0.13).any():
            raise ValueError(f"{run} f{lead}: a weather point is outside the downloaded box")

        def at_height(name: str, height: float) -> np.ndarray:
            """The variable at `height` metres above ground, at every point."""
            time_dimension, height_dimension = variables[name].dimensions[:2]
            if float(array(time_dimension)[0]) - float(array("reftime")) != lead:
                raise ValueError(f"{run} f{lead}: {name} is for another forecast hour")
            level = list(array(height_dimension)).index(height)
            return array(name)[0, level][row, column]

        # the solar average and the hours it covers (from the time bounds of its variable)
        solar_name = solar_variable(lead)
        bounds_name = variables[solar_name].dimensions[0] + "_bounds"
        if bounds_name not in variables:
            bounds_name = "time_bounds"
        start, end = array(bounds_name)[0] - float(array("reftime"))
        if end != lead:
            raise ValueError(f"{run} f{lead}: the solar average ends at hour {end}")

        return pd.DataFrame({
            "point_id": points.point_id, "zone": points.zone, "lead": lead,
            "temperature_2m": at_height(TEMPERATURE, 2.0) - 273.15,
            "wind_u_100m": at_height(WIND_U, 100.0),
            "wind_v_100m": at_height(WIND_V, 100.0),
            "solar_average": array(solar_name)[0][row, column],
            "solar_hours": int(end - start),
            "grid_latitude": latitudes[row], "grid_longitude": longitudes[column],
        })


def one_day(day: str, points: pd.DataFrame) -> str:
    """Download and save the forecast hours of one delivery day. Returns a status line."""
    path = OUTPUT / f"{day}.parquet"
    if path.exists():
        return f"{day} already there"

    run = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1)
    frames = []
    for lead in LEADS:
        try:
            frames.append(read_points(download(run, lead), run, lead, points))
        except HTTPError as error:
            if error.code in (400, 404):
                # NCAR does not have this forecast hour (404), or cannot read its file (400, the same on every try):
                # keep the day, with this hour empty
                # (scripts/build_gfs_ncar.py fills it from the forecast hours around it)
                with open(OUTPUT.parent / "missing.txt", "a") as missing:
                    missing.write(f"{day} f{lead:03d}\n")
                frames.append(points[["point_id", "zone"]].assign(
                    lead=lead, temperature_2m=np.nan, wind_u_100m=np.nan, wind_v_100m=np.nan, solar_average=np.nan,
                    solar_hours=3 if lead % 6 == 3 else 6, grid_latitude=np.nan, grid_longitude=np.nan))
                continue
            return f"{day} FAILED f{lead:03d}: {error}"
        except Exception as error:          # still failing after every retry: skip the day, a rerun tries it again
            return f"{day} FAILED f{lead:03d}: {type(error).__name__} {error}"

    # write under a temporary name first, so an interrupted run never leaves half a file
    partial = path.with_suffix(".partial")
    pd.concat(frames, ignore_index=True).to_parquet(partial, index=False)
    partial.replace(path)
    return f"{day} ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first-day", required=True, help="first delivery day, YYYY-MM-DD")
    parser.add_argument("--last-day", required=True, help="last delivery day, YYYY-MM-DD")
    parser.add_argument("--workers", type=int, default=4, help="days downloaded at the same time (be kind to the server)")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    points = weather_points()
    days = [day.strftime("%Y-%m-%d") for day in pd.date_range(args.first_day, args.last_day)]
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, status in enumerate(pool.map(lambda day: one_day(day, points), days), 1):
            if "ok" not in status or count % 20 == 0 or count == len(days):
                print(f"{count}/{len(days)}  {status}  ({time.time() - started:.0f}s, "
                      f"{len(TOO_MANY_REQUESTS)} times asked to slow down)", flush=True)


if __name__ == "__main__":
    main()

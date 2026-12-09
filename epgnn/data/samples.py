"""Samples: one sample per (zone, delivery day). Every model is trained and scored on the same samples.

For a zone and a delivery day D (a calendar day in Brussels time), a sample holds:
  - the target: the prices of the hours of D, and a mask that says which hours have a price
  - the day-D inputs: for every hour of D, the values known at the cutoff            (day_inputs())
  - the history: the last hours before the cutoff (168 = one week)                    (history())

A delivery day has 24 hours, except on the two days the clocks change (23 and 25 hours), so every sample has 25
hour slots; the slots a day does not have are empty (NaN, or -1 in Samples.hours).

build(split) makes the samples of a split. epgnn.prepare saves them next to the model inputs, and from_arrays()
turns a prepared split back into Samples for scoring.
"""
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from epgnn.data import features, tables
from epgnn.data.splits import splits

NUM_HOURS = 25                   # hour slots per delivery day (days with a clock change have 23 or 25 hours)
CUTOFF_UTC = 10                  # forecasts are made at 10:00 UTC on D-1, before the day-ahead auction closes at noon
ONE_HOUR_NS = 3_600_000_000_000  # one hour in nanoseconds, the unit of Samples.hours


@dataclass
class Samples:
    """The samples of one split, ordered by zone: every day of the first zone, then every day of the next zone.
    Row i of every field belongs to the same sample."""
    zone: np.ndarray            # (samples,)      zone code, e.g. "FR"
    day: np.ndarray             # (samples,)      delivery day, "YYYY-MM-DD"
    y: np.ndarray               # (samples, 25)   price in EUR/MWh; NaN where there is none
    mask: np.ndarray            # (samples, 25)   True where the hour exists and has a price
    hours: np.ndarray           # (samples, 25)   UTC time of each hour in nanoseconds; -1 where the hour does not exist

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.zone)


FIELDS = tuple(field.name for field in fields(Samples))     # what epgnn.prepare saves of the samples


def from_arrays(arrays: dict) -> Samples:
    """The Samples of one prepared split (epgnn.prepare keeps their fields in prepared/<name>/<split>.npz)."""
    return Samples(**{name: arrays[name] for name in FIELDS})


def days_of(split: str) -> list[str]:
    """The delivery days of a split that are in the zone table."""
    first_day, last_day = splits()[split]
    all_days = tables.nodes().delivery_date.unique()
    return sorted(day for day in all_days if first_day <= day <= last_day)


def _hour_slot(rows: pd.DataFrame) -> pd.Series:
    """The position of each hour within its (zone, delivery day): 0 to 24."""
    return rows.groupby(["zone", "delivery_date"]).cumcount()


def build(split: str, zones: list[str] | None = None) -> Samples:
    """The samples of every (zone, day) of a split: prices, mask and UTC times of the 25 hour slots."""
    table = tables.nodes()
    days = days_of(split)
    zones = zones or tables.zones()

    # the rows of this split's days and zones, each with its hour slot within the day (0 to 24)
    rows = table[table.delivery_date.isin(days) & table.zone.isin(zones)].copy()
    rows["slot"] = _hour_slot(rows)

    # one row per (zone, day), one column per hour slot
    index = pd.MultiIndex.from_product([zones, days], names=["zone", "delivery_date"])

    def by_slot(column: str) -> pd.DataFrame:
        wide = rows.pivot_table(index=["zone", "delivery_date"], columns="slot", values=column, aggfunc="first")
        return wide.reindex(index).reindex(columns=range(NUM_HOURS))

    # the target prices, which hours have one, and the UTC time of every hour (-1 where the slot is empty)
    price = by_slot("price").to_numpy(dtype="float32")
    has_price = by_slot("has_price").eq(True).to_numpy(dtype=bool)
    rows["time_ns"] = rows.ts_utc.astype("int64")
    hours = by_slot("time_ns").fillna(-1).to_numpy(dtype="int64")

    return Samples(zone=index.get_level_values(0).to_numpy(), day=index.get_level_values(1).to_numpy(),
                   y=price, mask=has_price, hours=hours)


def day_inputs(split_samples: Samples, columns: list[str]) -> np.ndarray:
    """The day-D inputs of every sample and hour: (samples, 25, number of columns). NaN where the hour does not exist.

    A column that is not one of the base columns of the zone table comes from its engineered columns
    (tables.engineered). A column named "has:<column>" is 1 where <column> has a value in that hour and 0 where not.

    The 25-hour day (when the clocks go back) needs care. Its last hour is 24 hours after its first hour, so a
    "24 hours earlier" value in the last hour would be a value of day D itself; for price_lag24 it would be the
    day's own first price, which is a target. So every column in features.LAG24_COLUMNS takes the value of the hour
    before instead (the last hour of D-1). Yesterday's price statistics (features.PRICE_D1) are computed from the
    price_lag24 values of the day, so on those days they are recomputed from the 24 hours that really are D-1.
    """
    table = tables.nodes()

    # the table column behind each requested column ("has:x" reads column x)
    source = [column[len(features.HAS):] if column.startswith(features.HAS) else column for column in columns]
    base_columns = list(dict.fromkeys(column for column in source if column in table.columns))
    engineered_columns = tuple(dict.fromkeys(column for column in source if column not in table.columns))

    frame = table[["zone", "ts_utc"] + base_columns]
    if engineered_columns:
        frame = pd.concat([frame, tables.engineered(engineered_columns)], axis=1)
    frame = frame.set_index(["zone", "ts_utc"])

    # look up every (sample, hour) cell by zone and UTC time
    cell_zone = np.repeat(split_samples.zone, NUM_HOURS)
    cell_time = pd.to_datetime(split_samples.hours.ravel(), utc=True)
    cell_exists = split_samples.hours.ravel() >= 0
    keys = pd.MultiIndex.from_arrays([cell_zone[cell_exists], cell_time[cell_exists]])
    values = features.as_float(frame.reindex(keys), source)
    for position, column in enumerate(columns):
        if column.startswith(features.HAS):
            values[:, position] = np.isfinite(values[:, position])

    out = np.full((len(split_samples), NUM_HOURS, len(columns)), np.nan, dtype="float32")
    out.reshape(-1, len(columns))[cell_exists] = values

    # the 25-hour day: the hour slots that are 24 hours or more after the day's first hour
    first_hour = split_samples.hours[:, :1]
    late = (split_samples.hours >= 0) & (split_samples.hours - 24 * ONE_HOUR_NS >= first_hour)
    late_rows, late_slots = np.nonzero(late)

    # their 24-hour lags take the value of the hour before (the last hour of D-1)
    for position, column in enumerate(source):
        if column in features.LAG24_COLUMNS:
            out[late_rows, late_slots, position] = out[late_rows, late_slots - 1, position]

    # yesterday's price statistics, recomputed from the 24 hours of D-1
    statistics_columns = [column for column in columns if column in features.PRICE_D1]
    if statistics_columns and len(late_rows):
        if "price_lag24" in columns:
            lag24 = out[..., columns.index("price_lag24")]
        else:
            lag24 = day_inputs(split_samples, ["price_lag24"])[..., 0]
        long_days = np.unique(late_rows)
        yesterday = pd.DataFrame(lag24[long_days, :24])          # slots 0 to 23 of a 25-hour day hold the 24 hours of D-1
        statistics = {"price_d1_mean": yesterday.mean(axis=1), "price_d1_min": yesterday.min(axis=1),
                      "price_d1_max": yesterday.max(axis=1), "price_d1_std": yesterday.std(axis=1)}
        for column in statistics_columns:
            out[long_days, :, columns.index(column)] = statistics[column].to_numpy(dtype="float32")[:, None]

    return out


def history(split_samples: Samples, columns: list[str], window: int = 168) -> np.ndarray:
    """The last `window` hours up to and including the cutoff hour (D-1 at CUTOFF_UTC), for every sample:
    (samples, window, number of columns). NaN before the table starts."""
    table = tables.nodes()
    out = np.full((len(split_samples), window, len(columns)), np.nan, dtype="float32")

    # the cutoff of every sample: D-1 at 10:00 UTC, in nanoseconds
    delivery_day = pd.DatetimeIndex(pd.to_datetime(split_samples.day, utc=True))
    cutoff = (delivery_day - pd.Timedelta(days=1) + pd.Timedelta(hours=CUTOFF_UTC)).asi8

    for zone in np.unique(split_samples.zone):
        zone_rows = table[table.zone == zone]
        times = zone_rows.ts_utc.astype("int64").to_numpy()
        values = features.as_float(zone_rows, columns)
        sample_rows = np.flatnonzero(split_samples.zone == zone)

        # the table row just after each sample's cutoff hour, and the `window` rows before it
        end = np.searchsorted(times, cutoff[sample_rows], side="right")
        row_index = end[:, None] + np.arange(-window, 0)[None, :]
        inside_table = row_index >= 0

        windows = values[np.where(inside_table, row_index, 0)]
        windows[~inside_table] = np.nan
        out[sample_rows] = windows

    return out

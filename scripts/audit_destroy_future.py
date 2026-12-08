"""Leak audit, "destroy the future": for a delivery day D0, overwrite everything that cannot be known at the cutoff
with junk values, build the model inputs for D0 again, and count what changed. If our inputs only use values known
at the cutoff, nothing should change.

Run from the repository root:  PYTHONPATH=. python scripts/audit_destroy_future.py

Two modes:
  strict    nothing after the cutoff survives
  lenient   keeps the two documented assumptions of the dataset: the lag-24 weather for the hours of D0 (a stand-in
            for a weather forecast) and the observed values of the hour that starts at the cutoff
The days checked: every day with a clock change, the day after each, and 40 random days, for all 45 zones.
"""
import numpy as np
import pandas as pd
import torch

from epgnn.data import features, graph, samples, tables, tensors
from epgnn.data.splits import splits
from epgnn.models.gat import ZoneGAT

FULL_TABLE = tables.nodes()
ZONES = sorted(FULL_TABLE.zone.unique())
ONE_HOUR = pd.Timedelta(hours=1)
OBSERVED = ["net_import", "temp_pw", "temp_anom", "wind_cf", "low_wind", "solar_cf"]          # values measured in each hour
WEATHER_LAG24 = ["temp_pw_lag24", "temp_anom_lag24", "wind_cf_lag24", "solar_cf_lag24"]
OWN = features.FEATURE_SETS["own"]
KNOWN = [position for position, column in enumerate(OWN) if column in features.KNOWN_AT_CUTOFF]


def split_of(day: str) -> str:
    """The split a delivery day belongs to."""
    return next(name for name, (first_day, last_day) in splits().items() if first_day <= day <= last_day)


def destroy_future(rows: pd.DataFrame, day: str, strict: bool) -> pd.DataFrame:
    """A copy of the table rows in which every value not known at the cutoff of `day` is replaced by junk (9000+)."""
    rows = rows.copy()
    time, delivery_day = rows.ts_utc, rows.delivery_date
    cutoff = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=samples.CUTOFF_UTC)
    day_start = time[delivery_day == day].min()
    rng = np.random.default_rng(1)

    def junk(where: pd.Series, columns: list[str]) -> None:
        for column in columns:
            rows[column] = rows[column].astype("float32")
            rows.loc[where, column] = (9000 + 100 * rng.random(int(where.sum()))).astype("float32")

    junk(delivery_day >= day, ["price"])                            # prices of D0 and later: not auctioned yet
    junk(time - 24 * ONE_HOUR >= day_start, ["price_lag24"])        # stored lags whose source hour is in D0 or later
    junk(time - 168 * ONE_HOUR >= day_start, ["price_lag168"])
    junk(delivery_day > day, ["load_fc"])                           # forecasts for the days after D0
    junk((time >= cutoff) if strict else (time > cutoff), OBSERVED)  # hours not over at the cutoff
    junk((time - 24 * ONE_HOUR >= cutoff) if strict else (delivery_day > day), WEATHER_LAG24)
    junk(time - 48 * ONE_HOUR >= cutoff, ["net_import_lag48"])
    junk(time >= cutoff, ["n_presolved", "min_ram_ratio"])
    return rows


def model_inputs(table: pd.DataFrame, day: str) -> tuple[dict, samples.Samples]:
    """The inputs of every zone on `day`, built from `table` instead of the real zone table."""
    tables.nodes = lambda: table                                    # samples.py reads the zone table through this
    split_samples = samples.build(split_of(day), ZONES)
    on_day = split_samples.day == day
    split_samples = samples.Samples(split_samples.zone[on_day], split_samples.day[on_day], split_samples.y[on_day],
                                    split_samples.mask[on_day], split_samples.hours[on_day])

    # a control: price_lag24 read straight from the table, without the 25-hour-day fix of samples.day_inputs
    exists = split_samples.hours.ravel() >= 0
    keys = pd.MultiIndex.from_arrays([np.repeat(split_samples.zone, samples.NUM_HOURS)[exists],
                                      pd.to_datetime(split_samples.hours.ravel()[exists], utc=True)])
    unguarded = np.full(split_samples.hours.size, np.nan, "float32")
    unguarded[exists] = table.set_index(["zone", "ts_utc"]).price_lag24.reindex(keys).to_numpy("float32")

    inputs = {
        "history": samples.history(split_samples, features.HISTORY, 336),
        "day_inputs": samples.day_inputs(split_samples, OWN),
        "base_price": tensors.base_price(split_samples),
        "unguarded_lag24": unguarded.reshape(len(split_samples), samples.NUM_HOURS),
    }
    return inputs, split_samples


def changed(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """True where a value changed (two NaN count as equal)."""
    return ~((before == after) | (np.isnan(before) & np.isnan(after)))


# ---- the days to check ----
hours_per_day = FULL_TABLE[FULL_TABLE.zone == "FR"].groupby("delivery_date").size()
clock_change_days = [day for day in hours_per_day[hours_per_day != 24].index if "2016-03-01" <= day <= "2026-09-01"]
days_after = [(pd.Timestamp(day) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") for day in clock_change_days]
all_days = [day for day in hours_per_day.index if "2016-03-01" <= day <= "2026-09-01"]
random_days = list(np.random.default_rng(7).choice(all_days, 40, replace=False))
days = sorted(set(str(day) for day in clock_change_days + days_after + random_days))
long_days = set(hours_per_day[hours_per_day == 25].index)
num_long = len([day for day in clock_change_days if day in long_days])
print(f"{len(days)} delivery days x {len(ZONES)} zones: {num_long} 25-hour days, {len(clock_change_days) - num_long} "
      f"23-hour days, {len(days_after)} days after a clock change, 40 random")

# ---- a ZoneGAT with random weights, to see whether any change reaches a forecast ----
torch.manual_seed(0)
model = ZoneGAT(len(features.HISTORY), len(OWN), mixer_columns=KNOWN).eval()
edge_index = torch.as_tensor(graph.zone_graph(ZONES))


def forecast(inputs: dict) -> np.ndarray:
    history = torch.as_tensor(np.nan_to_num(inputs["history"][:, -168:]) / 100)[None]
    day_inputs = torch.as_tensor(np.nan_to_num(inputs["day_inputs"]) / 100)[None]
    with torch.no_grad():
        return model(history, day_inputs, {"edge_index": edge_index}).numpy()


# ---- destroy the future of every day and count what changed ----
totals = {mode: {"day_inputs": np.zeros(len(OWN), int), "history_last": np.zeros(len(features.HISTORY), int),
                 "history_older": np.zeros(len(features.HISTORY), int), "base_price": 0, "unguarded": 0, "forecast": 0.0}
          for mode in ("lenient", "strict")}
values_checked = 0

for day in days:
    start = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=25)
    end = pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=9)
    rows = FULL_TABLE[(FULL_TABLE.ts_utc >= start) & (FULL_TABLE.ts_utc <= end)]

    clean, _ = model_inputs(rows, day)
    clean_forecast = forecast(clean)
    values_checked += clean["day_inputs"].size + clean["history"][:, -168:].size

    for mode in ("lenient", "strict"):
        destroyed, _ = model_inputs(destroy_future(rows, day, strict=(mode == "strict")), day)
        total = totals[mode]
        total["day_inputs"] += changed(clean["day_inputs"], destroyed["day_inputs"]).sum(axis=(0, 1))
        history_changed = changed(clean["history"], destroyed["history"])
        total["history_last"] += history_changed[:, -1].sum(axis=0)
        total["history_older"] += history_changed[:, :-1].sum(axis=(0, 1))
        total["base_price"] += int(changed(clean["base_price"], destroyed["base_price"]).sum())
        total["unguarded"] += int(changed(clean["unguarded_lag24"], destroyed["unguarded_lag24"]).sum())
        total["forecast"] = max(total["forecast"], float(np.abs(forecast(destroyed) - clean_forecast).max()))

tables.nodes = lambda: FULL_TABLE

# ---- report ----
print(f"input values checked: {values_checked:,}")
for mode, total in totals.items():
    print(f"\n== {mode}: input values that changed when the future was destroyed")
    print("  day-D inputs :", {column: int(count) for column, count in zip(OWN, total["day_inputs"])})
    print("  -> columns the hour mixer reads:", int(total["day_inputs"][KNOWN].sum()))
    print("  history, hour starting at the cutoff:", {column: int(count) for column, count in zip(features.HISTORY, total["history_last"])})
    print("  history, all earlier hours          :", int(total["history_older"].sum()))
    print("  base price of the target            :", total["base_price"])
    print("  largest change in any forecast (ZoneGAT with random weights):", total["forecast"])
    print("  [control] price_lag24 read straight from the table, without the clock-change fix:", total["unguarded"])

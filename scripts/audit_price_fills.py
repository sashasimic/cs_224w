"""Leak audit of the gap-filled price lags: where does a filled price_lag24 value come from, the past or the future?

Some hours have no price in the table, but the stored price_lag24 of the next day still has a value: it was filled
in. This script finds, for every filled value, the real price it equals: the same hour a few days earlier (fine), a
few hours earlier (fine), or a LATER hour (a leak). Run from the repository root:
    PYTHONPATH=. python scripts/audit_price_fills.py
"""
import numpy as np
import pandas as pd

from epgnn.data import tables

table = tables.nodes()
ONE_HOUR = pd.Timedelta(hours=1)
by_zone_and_hour = table.set_index(["zone", "ts_utc"])


def value_hours_before(column: str, hours: int) -> np.ndarray:
    """The value of `column` `hours` hours before each row of the table (NaN where there is none)."""
    keys = pd.MultiIndex.from_arrays([table.zone, table.ts_utc - hours * ONE_HOUR])
    return by_zone_and_hour[column].reindex(keys).to_numpy(dtype="float64")


# the filled values: price_lag24 has a value but the price 24 hours earlier does not
stored_lag = table.price_lag24.to_numpy(dtype="float64")
real_lag = value_hours_before("price", 24)
filled = np.isfinite(stored_lag) & ~np.isfinite(real_lag)

# the candidate sources of a filled value
same_hour_earlier = {f"same hour {days} days earlier": value_hours_before("price", 24 + 24 * days) for days in range(1, 15)}
same_hour_later = {f"same hour {days} days LATER": value_hours_before("price", 24 - 24 * days) for days in range(1, 8)}
hours_earlier = {f"{hours} h earlier": value_hours_before("price", 24 + hours) for hours in range(1, 7)}
hours_later = {f"{hours} h LATER": value_hours_before("price", 24 - hours) for hours in range(1, 7)}

# match each filled value to the first candidate it equals
unexplained = filled.copy()
tally = {}
for group, candidates in [("past day", same_hour_earlier), ("past hour", hours_earlier),
                          ("FUTURE day", same_hour_later), ("FUTURE hour", hours_later)]:
    for name, candidate in candidates.items():
        match = unexplained & np.isfinite(candidate) & (np.abs(stored_lag - candidate) < 1e-3)
        if match.any():
            tally[f"{group}: {name}"] = int(match.sum())
            unexplained &= ~match

print("filled rows:", int(filled.sum()))
for name, count in tally.items():
    print("  ", name, count)
print("still unexplained:", int(unexplained.sum()))
unexplained_rows = table[unexplained]
print(unexplained_rows.groupby("zone").agg(rows=("ts_utc", "size"), first=("ts_utc", "min"), last=("ts_utc", "max")).to_string())

# for the unexplained rows: is the value a blend of an earlier and a later price (interpolation)?
price_before, price_after = value_hours_before("price", 48), value_hours_before("price", 0)
both_known = unexplained & np.isfinite(price_before) & np.isfinite(price_after)
print("unexplained rows where both neighbours (t-48h and t) exist:", int(both_known.sum()))
if both_known.any():
    gap = price_after[both_known] - price_before[both_known]
    weight_on_later = (stored_lag[both_known] - price_before[both_known]) / np.where(np.abs(gap) < 1e-6, np.nan, gap)
    share_blended = float(np.nanmean((weight_on_later > 0.05) & (weight_on_later < 0.95)))
    print("  weight on the LATER price if it were a blend: median", np.nanmedian(weight_on_later).round(3),
          "| share within [0.05, 0.95]:", round(share_blended, 3))

# in the splits we train and score on, how many filled lags are there at all?
print("filled price_lag24 rows by split:", table[filled].split.value_counts().to_dict(),
      "| unexplained by split:", unexplained_rows.split.value_counts().to_dict())

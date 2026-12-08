"""Named feature sets and the gate-closure rule.

Forecasts for delivery day D are made at noon on D-1. A column may be used as an input for day D only if
its value is known by then. This module is the single place that encodes which columns those are; model
code asks for a feature set by name and never lists columns itself.
"""
import numpy as np
import pandas as pd

# ---- base columns of the zone table (the 27 columns of zone_nodes_hourly v1.0, tables.NODE_COLUMNS) ----
CALENDAR = ["hour_local", "dow", "month"]
# Known at gate closure for every hour of day D.
OWN = ["price_lag24", "price_lag168", "load_fc",
       "temp_pw_lag24", "temp_anom_lag24", "wind_cf_lag24", "solar_cf_lag24",
       "net_import_lag48"] + CALENDAR
# Strictly known at the cutoff for EVERY hour of day D: the prices of D-1 and D-7 (auction results, published
# the day before they deliver), the day-ahead load forecast, flows two days back and the calendar. The lag-24
# weather columns are deliberately not here: for the afternoon hours of D they are observed after the cutoff
# (the dataset doc treats them as a stand-in for a weather forecast). Anything that passes information
# between the hours of day D (the cross-hour layer in models/gat.py) may read only these columns.
KNOWN_AT_CUTOFF = ["price_lag24", "price_lag168", "load_fc", "net_import_lag48"] + CALENDAR
# Same-hour weather: observed during day D, so never a day-D input (only in the history, up to the cutoff).
WEATHER_PERFECT = ["temp_pw", "temp_anom", "wind_cf", "low_wind", "solar_cf"]
# History columns a GRU may see for hours up to the cutoff (realised values are fine in the past).
HISTORY = ["price_lag24", "price_lag168", "load_fc", "net_import", "temp_pw", "temp_anom", "wind_cf", "solar_cf"]
# Never an input for day D: outcomes of day D itself.
OUTCOMES = ["price", "net_import", "has_price", "price_filled"]

# ---- derived columns of the zone table (built by Sophie-An's feature pipeline, extended in later versions) ----
# samples.day_inputs fetches a column from there (tables.engineered) when a feature set names one that is not a
# base column.
HAS = "has:"                 # "has:<col>" is a 0/1 day-D input: 1 where <col> has a value at that hour
# Observed weather that is known at the cutoff for every hour of day D: the same clock hour one day back
# where that hour was over by the cutoff, two days back otherwise. The cutoff-safe replacement of the
# lag-24 weather in OWN.
WEATHER_ASOF = ["temp_pw_asof", "temp_anom_asof", "wind_cf_asof", "solar_cf_asof"]
OWN_ASOF = ["price_lag24", "price_lag168", "load_fc"] + WEATHER_ASOF + ["net_import_lag48"] + CALENDAR
# Yesterday's prices (auction results of D-2, known at the cutoff): their daily statistics, the change on
# last week, the mean over all zones and over the zone's neighbours.
PRICE_D1 = ["price_d1_mean", "price_d1_min", "price_d1_max", "price_d1_std"]
PRICE_CONTEXT = ["price_wk_change"] + PRICE_D1 + ["europe_price_lag24", "price_lag24_vs_europe", "nb_price_lag24"]
# Shape of the load forecast: last week's, the change on it, the hourly ramp and the level within day D.
LOAD_SHAPE = ["load_fc_lag168", "load_fc_wk_change", "load_fc_ramp", "load_fc_day_rel"]
ENGINEERED = PRICE_CONTEXT + LOAD_SHAPE + ["heat_stress", "is_weekend"]
# Exposure of a Core zone to the flow-based constraints: how many load it and how tight they are. NaN
# outside Core and before June 2022, hence the has: column in the feature sets. The _lag24 versions
# describe the domain of D-1 and are known at the cutoff; they are the constraint inputs of the best model.
# The plain versions (the domain of day D) are columns of the table but no model on main reads them;
# the runs that did are on branch experiments_constraints.
JAO_EXPOSURE = ["jao_n_exposed", "jao_min_ram_exposed", "jao_tightness",
                "jao_amr_share_exposed", "jao_min_ram_grid_exposed", "jao_tightness_grid"]
JAO_EXPOSURE_LAG24 = [f"{column}_lag24" for column in JAO_EXPOSURE]
# Day-ahead wind and solar forecasts as shares of the load forecast: columns of zone_features_hourly from v1.1, computed
# from the raw table entsoe_wind_solar_forecast (the code is on branch experiments_windsolar). The _lag24 columns, the
# forecast for the same hour of D-1 (due on the evening of D-2), are inputs of the best model. The plain columns, the
# forecast for the delivery hour itself, are due by 18:00 Brussels time on D-1, after the cutoff; no model here reads them.
WINDSOLAR = ["ws_solar_share", "ws_wind_share", "ws_residual_rel", "ws_res_share_wk_change", "ws_nb_res_share",
             "ws_europe_res_share"]
WINDSOLAR_LAG24 = [f"{column}_lag24" for column in WINDSOLAR]
WINDSOLAR_HAS_LAG24 = [HAS + "ws_solar_share_lag24", HAS + "ws_wind_share_lag24"]    # which of the two types has a value
# The morning weather forecast (NOAA GFS run of 00:00 UTC on D-1; raw table morning_weather_gfs, Arsen's build) as zone
# inputs: columns of zone_features_hourly (all 45 zones from May 2021 in v1.4; ten zones in v1.3), computed from that raw
# table and entsoe_wind_solar_forecast (the code is on branch experiments_windsolar). A forecast of the delivery hour
# itself from a run that starts ten hours before the cutoff; of the 1,978 runs behind the table, 1,976 were in NOAA's
# public archive before the cutoff (the two late ones are in the training period).
GFS = ["gfs_temp", "gfs_wind_cf", "gfs_solar_cf", "gfs_solar_share", "gfs_wind_share", "gfs_residual_rel",
       "gfs_res_share_wk_change", "gfs_nb_res_share", "gfs_europe_res_share"]
GFS_HAS = [HAS + "gfs_wind_cf"]                                            # 1 where the zone has GFS data at that hour
# Columns built from a 24-hour lag. On the 25-hour day of the autumn clock change their last slot would
# read day D's own first hour; samples.day_inputs gives that slot the previous slot's value (and rebuilds
# PRICE_D1, which is computed from the day's price_lag24 values, from the 24 slots that do read D-1).
LAG24_COLUMNS = ["price_lag24", "price_wk_change", "europe_price_lag24", "price_lag24_vs_europe",
                 "nb_price_lag24"] + JAO_EXPOSURE_LAG24 + WINDSOLAR_LAG24
# Engineered columns the cross-hour layer may read (mixer_inputs: all in the gat config): none of them is
# observed after the cutoff.
ENGINEERED_AT_CUTOFF = (WEATHER_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                        + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24
                        + GFS + GFS_HAS)

# The feature sets of the runs on main. The sets of the steps toward the best model (cutoff-safe weather, engineered
# columns, constraint summaries) are on branch experiments_misc_explorations, and those of its ablations (without the
# morning weather, without the wind and solar forecast) on branch experiments_bestmodel_ablations.
FEATURE_SETS: dict[str, list[str]] = {
    # the baselines: lagged prices, load forecast, yesterday's weather, flows two days back, calendar
    "own": OWN,
    # the best model (ZoneGAT): cutoff-safe weather, engineered price and load columns, the constraint summaries of
    # D-1, the ENTSO-E wind and solar forecast for D-1 and the morning weather forecast for day D (GFS run of D-1)
    "own_asof+engineered+jao_lag24+ws_lag24+gfs": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                                   + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24 + GFS + GFS_HAS),
}


def day_d_columns(feature_set: str) -> list[str]:
    """The day-D input columns of a named feature set. Fails if the set holds an outcome of day D."""
    columns = FEATURE_SETS[feature_set]
    outcomes = [column for column in columns if column in OUTCOMES]
    assert not outcomes, f"feature set {feature_set!r} contains outcomes of day D: {outcomes}"
    return columns


def neighbour_means(nodes: pd.DataFrame, links: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The average of `columns` over each zone's linked neighbours, for every hour (the extra inputs of
    baseline_xgb_neighbours). Returns one row per (zone, ts_utc) with columns nb_<column>."""
    # one row per (zone, neighbour): the neighbour sends its values to the zone
    neighbours = links.rename(columns={"to_zone": "zone", "from_zone": "neighbour"})
    values = nodes[["zone", "ts_utc"] + columns].rename(columns={"zone": "neighbour"})

    # one row per (zone, neighbour, hour), then the average over the neighbours
    joined = neighbours.merge(values, on="neighbour")
    averages = joined.groupby(["zone", "ts_utc"])[columns].mean(numeric_only=True)
    return averages.rename(columns=lambda column: f"nb_{column}").reset_index()


def as_float(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """The columns as a float32 matrix; True/False become 1/0, and missing values stay NaN."""
    return frame[columns].astype("float32").to_numpy()

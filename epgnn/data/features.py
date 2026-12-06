"""Named feature sets and the gate-closure rule.

Forecasts for delivery day D are made at noon on D-1. A column may be used as an input for day D only if
its value is known by then. This module is the single place that encodes which columns those are; model
code asks for a feature set by name and never lists columns itself.
"""
import numpy as np
import pandas as pd

# ---- zone (node) columns of zone_nodes_hourly -------------------------------------------------------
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
# JAO Core summaries (zone-level); null outside Core, see the zone_nodes_hourly doc.
JAO_SUMMARIES = ["n_presolved", "min_ram_ratio", "in_core"]
# Same-hour weather: observed, so only allowed as the "perfect forecast" ablation.
WEATHER_PERFECT = ["temp_pw", "temp_anom", "wind_cf", "low_wind", "solar_cf"]
# History columns a GRU may see for hours up to the cutoff (realised values are fine in the past).
HISTORY = ["price_lag24", "price_lag168", "load_fc", "net_import", "temp_pw", "temp_anom", "wind_cf", "solar_cf"]
# Never an input for day D: outcomes of day D itself.
OUTCOMES = ["price", "net_import", "has_price", "price_filled"]

# ---- engineered zone columns of zone_features_hourly (built by epgnn.pipeline on branch skl) --------
# Same rows as zone_nodes_hourly plus 40 derived columns (52 from v1.1, 61 from v1.2, 70 from v1.3); samples.day_inputs fetches a column from there
# when a feature set names one that the node table does not have.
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
# describe the domain of D-1 and are known at the cutoff. The plain versions describe the domain of day D:
# JAO publishes it at 10:30 local time on D-1 (see EDGE_CAPACITY), an auction input, not a result, but
# without a publication time per hour, so a run that uses them is conditional on on-time publication.
JAO_EXPOSURE = ["jao_n_exposed", "jao_min_ram_exposed", "jao_tightness",
                "jao_amr_share_exposed", "jao_min_ram_grid_exposed", "jao_tightness_grid"]
JAO_EXPOSURE_LAG24 = [f"{c}_lag24" for c in JAO_EXPOSURE]
# Columns built from a 24-hour lag. On the 25-hour day of the autumn clock change their last slot would
# read day D's own first hour; samples.day_inputs gives that slot the previous slot's value (and rebuilds
# PRICE_D1, which is computed from the day's price_lag24 values, from the 24 slots that do read D-1).
# Day-ahead wind and solar forecasts as shares of the load forecast: columns of zone_features_hourly from v1.1,
# computed by epgnn.data.windsolar from the raw table entsoe_wind_solar_forecast and appended by
# scripts/datasets/add_windsolar_to_zone_features.py. The plain columns are
# the forecast for the delivery hour itself. ENTSO-E must publish it by 18:00 Brussels time on D-1, after the
# cutoff, and the raw table has no publication time, so a run that uses them is conditional on on-time
# publication. The _lag24 columns are the forecast for the same hour of D-1, due on the evening of D-2.
WINDSOLAR = ["ws_solar_share", "ws_wind_share", "ws_residual_rel", "ws_res_share_wk_change", "ws_nb_res_share",
             "ws_europe_res_share"]
WINDSOLAR_LAG24 = [f"{c}_lag24" for c in WINDSOLAR]
WINDSOLAR_HAS = [HAS + "ws_solar_share", HAS + "ws_wind_share"]              # which of the two types has a value
WINDSOLAR_HAS_LAG24 = [HAS + "ws_solar_share_lag24", HAS + "ws_wind_share_lag24"]
# Generation capacity that is out, as announced by the cutoff: columns of zone_features_hourly from v1.2, computed by
# epgnn.data.outages from the raw table entsoe_generation_outages and appended by
# scripts/datasets/add_outages_to_zone_features.py. For an hour of day D the raw table uses only outage-record versions
# published by 10:00 UTC on D-1 (the source has the publication time of every version), so these are known at the
# cutoff without any condition and have no lagged twin.
OUTAGES = ["outage_share", "outage_load_rel", "outage_wk_change", "outage_forced_rel", "outage_nuclear_rel",
           "outage_fossil_rel", "outage_hydro_rel", "outage_nb_rel", "outage_europe_rel"]
OUTAGES_HAS = [HAS + "outage_load_rel"]                                    # 0 before the zone's first published record
# The morning weather forecast (NOAA GFS run of 00:00 UTC on D-1; raw table morning_weather_gfs, Arsen's build) as zone
# inputs: columns of zone_features_hourly from v1.3, computed by epgnn.data.gfs and appended by
# scripts/datasets/add_gfs_to_zone_features.py. A forecast of the delivery hour itself from a run that starts ten hours
# before the cutoff and is normally complete five hours later; the archive's publication times were not available, so
# "known at the cutoff" rests on that schedule. Ten zones from May 2021; the last two columns exist for every zone.
GFS = ["gfs_temp", "gfs_wind_cf", "gfs_solar_cf", "gfs_solar_share", "gfs_wind_share", "gfs_residual_rel",
       "gfs_res_share_wk_change", "gfs_nb_res_share", "gfs_europe_res_share"]
GFS_HAS = [HAS + "gfs_wind_cf"]                                            # 1 where the zone has GFS data at that hour
LAG24_COLUMNS = ["price_lag24", "price_wk_change", "europe_price_lag24", "price_lag24_vs_europe",
                 "nb_price_lag24"] + JAO_EXPOSURE_LAG24 + WINDSOLAR_LAG24
# Engineered columns the cross-hour layer may read (mixer_inputs: all in the gat config): none of them is
# observed after the cutoff. The day-D JAO exposure is in the list on the condition stated above.
# The day-D wind and solar forecast is in the list on the same kind of condition (see WINDSOLAR).
ENGINEERED_AT_CUTOFF = (WEATHER_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + JAO_EXPOSURE
                        + [HAS + JAO_EXPOSURE_LAG24[0], HAS + JAO_EXPOSURE[0]]
                        + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24 + WINDSOLAR + WINDSOLAR_HAS
                        + OUTAGES + OUTAGES_HAS + GFS + GFS_HAS)

FEATURE_SETS: dict[str, list[str]] = {
    "calendar": CALENDAR,
    "own": OWN,
    "own+jao": OWN + JAO_SUMMARIES,
    "own+weather_perfect": OWN + WEATHER_PERFECT,
    "own_asof": OWN_ASOF,
    "own_asof+engineered": OWN_ASOF + ENGINEERED,
    "own_asof+engineered+jao_lag24": OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]],
    "own_asof+engineered+jao_day": OWN_ASOF + ENGINEERED + JAO_EXPOSURE + [HAS + JAO_EXPOSURE[0]],
    # wind and solar forecasts, without and with the six constraint summaries of D-1; _day is conditional on
    # on-time publication, _lag24 is not
    "own_asof+engineered+ws_day": OWN_ASOF + ENGINEERED + WINDSOLAR + WINDSOLAR_HAS,
    "own_asof+engineered+ws_lag24": OWN_ASOF + ENGINEERED + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24,
    "own_asof+engineered+jao_lag24+ws_day": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                             + WINDSOLAR + WINDSOLAR_HAS),
    "own_asof+engineered+jao_lag24+ws_lag24": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                               + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24),
    # generation outages as announced by the cutoff: alone, with the constraint summaries, and with the wind and solar
    # forecasts on top (ws_lag24: every input is safe; ws_day: conditional on on-time publication of that forecast)
    "own_asof+engineered+outages": OWN_ASOF + ENGINEERED + OUTAGES + OUTAGES_HAS,
    "own_asof+engineered+jao_lag24+outages": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                              + OUTAGES + OUTAGES_HAS),
    "own_asof+engineered+jao_lag24+ws_lag24+outages": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                                       + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24 + OUTAGES + OUTAGES_HAS),
    "own_asof+engineered+jao_lag24+ws_day+outages": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                                     + WINDSOLAR + WINDSOLAR_HAS + OUTAGES + OUTAGES_HAS),
    # the morning weather forecast: alone, with the constraint summaries, and with the safe ENTSO-E wind and solar forecast
    # of one day earlier on top
    "own_asof+engineered+gfs": OWN_ASOF + ENGINEERED + GFS + GFS_HAS,
    "own_asof+engineered+jao_lag24+gfs": OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]] + GFS + GFS_HAS,
    "own_asof+engineered+jao_lag24+ws_lag24+gfs": (OWN_ASOF + ENGINEERED + JAO_EXPOSURE_LAG24 + [HAS + JAO_EXPOSURE_LAG24[0]]
                                                   + WINDSOLAR_LAG24 + WINDSOLAR_HAS_LAG24 + GFS + GFS_HAS),
}

# ---- edge columns of zone_edges_hourly --------------------------------------------------------------
EDGE_FEATURES = ["flow_phys_lag48", "flow_phys_lag168", "flow_sched_lag24", "maxbex"]
EDGE_OUTCOMES = ["flow_phys", "flow_sched"]
# Link columns known at the cutoff for every hour of day D: flows observed two and seven days back, and the
# exchange scheduled for the same hour of D-1 (a result of the D-2 auction). maxbex is not in this list, see
# EDGE_CAPACITY.
EDGE_KNOWN_AT_CUTOFF = ["flow_phys_lag48", "flow_phys_lag168", "flow_sched_lag24"]
# Capacity of a link for the delivery hour itself (opt-in: edge_capacity in the gat config). maxbex is JAO's
# maximum bilateral exchange, computed from the capacities handed to the auction and published at 10:30 local
# time on D-1 (JAO Core Publication Tool handbook v2.2, section 5.6): an input of the auction, not a result,
# 30 minutes (winter) to 90 minutes (summer) before the cutoff. It is kept apart from EDGE_KNOWN_AT_CUTOFF
# because the table has no publication time per hour, so late or corrected publications cannot be ruled out:
# results that use the day-D value are conditional on on-time publication. Core borders only, from June 2022.
EDGE_CAPACITY = ["maxbex"]


def day_d_columns(feature_set: str) -> list[str]:
    """Columns allowed as day-D inputs for the named set (raises on an unknown name)."""
    cols = FEATURE_SETS[feature_set]
    bad = [c for c in cols if c in OUTCOMES]
    assert not bad, f"feature set {feature_set!r} contains day-D outcomes {bad}"
    return cols


def neighbour_means(nodes: pd.DataFrame, pairs: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean of `cols` over each zone's interconnected neighbours, per hour (checkpoint 2 features).
    Returns a frame keyed like `nodes` on (zone, ts_utc) with columns `nb_<col>`."""
    nb = pairs.rename(columns={"to_zone": "zone", "from_zone": "nb"})
    src = nodes[["zone", "ts_utc"] + cols].rename(columns={"zone": "nb"})
    j = nb.merge(src, on="nb")                       # one row per (zone, neighbour, hour)
    out = j.groupby(["zone", "ts_utc"])[cols].mean(numeric_only=True)
    return out.rename(columns=lambda c: f"nb_{c}").reset_index()


def as_float(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Columns to a float32 matrix; booleans and nullable ints become 0/1 with NaN preserved."""
    return df[cols].astype("float32").to_numpy()

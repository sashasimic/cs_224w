"""Load the pinned model tables, once per process.

The zone table is zone_features_hourly: one row per (zone, hour). It carries the 27 columns of zone_nodes_hourly v1.0
(Sophie-An's base table: prices, load forecast, weather, flows, calendar) unchanged, in the same rows, plus the
derived inputs. nodes() returns the base columns and engineered() any of the others, in the same row order.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from epgnn.paths import dataset_path

# the columns of zone_nodes_hourly v1.0, in its order
NODE_COLUMNS = ["ts_utc", "zone", "delivery_date", "hour_local", "dow", "month", "price", "price_filled", "load_fc",
                "temp_pw", "temp_anom", "wind_cf", "low_wind", "solar_cf", "net_import", "n_presolved", "min_ram_ratio",
                "price_lag24", "price_lag168", "temp_pw_lag24", "temp_anom_lag24", "wind_cf_lag24", "solar_cf_lag24",
                "net_import_lag48", "has_price", "in_core", "split"]


def _zone_table() -> Path:
    try:
        return dataset_path("zone_features_hourly", "zone_features_hourly.parquet")
    except KeyError as e:
        raise KeyError("zone_features_hourly is not pinned; run: scripts/datasets/datasets.py pull zone_features_hourly@v1.4 --pin") from e


@lru_cache(maxsize=1)
def nodes() -> pd.DataFrame:
    """The base columns of the zone table (NODE_COLUMNS): one row per (zone, hour), sorted by zone then ts_utc."""
    df = pd.read_parquet(_zone_table(), columns=NODE_COLUMNS)
    return df.sort_values(["zone", "ts_utc"]).reset_index(drop=True)


@lru_cache(maxsize=4)
def engineered(cols: tuple[str, ...]) -> pd.DataFrame:
    """Derived columns of the zone table, in the row order of nodes(): the engineered columns built by
    epgnn.pipeline on branch skl (v1.0) plus, from v1.1, the wind and solar forecast columns of
    epgnn.data.windsolar, from v1.2 nine generation-outage columns (code on branch experiments_outages) and,
    from v1.3, the morning-weather columns of epgnn.data.gfs (ten zones in v1.3, all 45 from v1.4)."""
    df = pd.read_parquet(_zone_table(), columns=["zone", "ts_utc", *cols]).sort_values(["zone", "ts_utc"]).reset_index(drop=True)
    n = nodes()
    assert len(df) == len(n) and (df.zone == n.zone).all() and (df.ts_utc == n.ts_utc).all(), \
        "engineered columns not in the row order of nodes()"
    return df[list(cols)]


@lru_cache(maxsize=1)
def edges() -> pd.DataFrame:
    """zone_edges_hourly: one row per (from_zone, to_zone, hour)."""
    return pd.read_parquet(dataset_path("zone_edges_hourly", "zone_edges_hourly.parquet"))


@lru_cache(maxsize=1)
def edge_pairs() -> pd.DataFrame:
    """The directed interconnector list: distinct (from_zone, to_zone)."""
    return edges()[["from_zone", "to_zone"]].drop_duplicates().reset_index(drop=True)


@lru_cache(maxsize=1)
def cnec() -> pd.DataFrame:
    """jao_cnec_hourly: one row per physical constraint per hour (constraint nodes). Must be pinned:
    scripts/datasets/datasets.py pull jao_cnec_hourly@v1.0 --pin"""
    try:
        return pd.read_parquet(dataset_path("jao_cnec_hourly", "jao_cnec_hourly.parquet"))
    except KeyError as e:
        raise KeyError("jao_cnec_hourly is not pinned; run: scripts/datasets/datasets.py pull jao_cnec_hourly@v1.0 --pin") from e


@lru_cache(maxsize=1)
def zones() -> list[str]:
    return sorted(nodes().zone.unique())

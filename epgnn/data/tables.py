"""Load the pinned model tables, once per process.

The zone table is zone_features_hourly: one row per (zone, hour). It carries the 27 columns of zone_nodes_hourly v1.0
(the base table: prices, load forecast, weather, flows, calendar) unchanged, in the same rows, plus the
derived inputs. nodes() returns the base columns and engineered() any of the others, in the same row order.
Of zone_edges_hourly only the interconnector list is read (edge_pairs): the links of the zone graph and the
pairs of the spread loss and scores.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

from epgnn.data.paths import dataset_path

# the columns of zone_nodes_hourly v1.0, in its order
NODE_COLUMNS = ["ts_utc", "zone", "delivery_date", "hour_local", "dow", "month", "price", "price_filled", "load_fc",
                "temp_pw", "temp_anom", "wind_cf", "low_wind", "solar_cf", "net_import", "n_presolved", "min_ram_ratio",
                "price_lag24", "price_lag168", "temp_pw_lag24", "temp_anom_lag24", "wind_cf_lag24", "solar_cf_lag24",
                "net_import_lag48", "has_price", "in_core", "split"]


def _zone_table() -> Path:
    """Local path of the pinned zone_features_hourly parquet."""
    try:
        return dataset_path("zone_features_hourly", "zone_features_hourly.parquet")
    except KeyError as error:
        raise KeyError("zone_features_hourly is not pinned; run: scripts/datasets.py pull zone_features_hourly@v1.4 --pin") from error


@lru_cache(maxsize=1)
def nodes() -> pd.DataFrame:
    """The base columns of the zone table (NODE_COLUMNS): one row per (zone, hour), sorted by zone then ts_utc."""
    # read only the base columns; the table has about 100
    table = pd.read_parquet(_zone_table(), columns=NODE_COLUMNS)

    # every zone's hours in time order: samples.py relies on this order to find a zone's history
    return table.sort_values(["zone", "ts_utc"]).reset_index(drop=True)


@lru_cache(maxsize=4)
def engineered(cols: tuple[str, ...]) -> pd.DataFrame:
    """Derived columns of the zone table, in the row order of nodes(): the engineered columns built by
    the project's feature pipeline (v1.0) plus the wind and solar forecast columns (v1.1), nine generation-outage columns
    (v1.2) and the morning-weather columns (v1.3, ten zones; all 45 from v1.4). The code that computed the last three
    groups is on branches experiments_windsolar and experiments_outages."""
    # read only the columns asked for, in the same order as nodes()
    table = pd.read_parquet(_zone_table(), columns=["zone", "ts_utc", *cols])
    table = table.sort_values(["zone", "ts_utc"]).reset_index(drop=True)

    # the two must line up row by row, because callers put them side by side
    base = nodes()
    assert len(table) == len(base) and (table.zone == base.zone).all() and (table.ts_utc == base.ts_utc).all(), \
        "engineered columns not in the row order of nodes()"
    return table[list(cols)]


@lru_cache(maxsize=1)
def edge_pairs() -> pd.DataFrame:
    """The directed interconnector list: distinct (from_zone, to_zone) of zone_edges_hourly, in table order."""
    # the table has one row per link and hour; only the list of distinct links is needed
    links = pd.read_parquet(dataset_path("zone_edges_hourly", "zone_edges_hourly.parquet"), columns=["from_zone", "to_zone"])
    return links.drop_duplicates().reset_index(drop=True)


@lru_cache(maxsize=1)
def zones() -> list[str]:
    """Every zone of the zone table, sorted: the zone order of all model tensors."""
    return sorted(nodes().zone.unique())

"""Load the pinned model tables, once per process."""
from functools import lru_cache

import pandas as pd

from epgnn.paths import dataset_path


@lru_cache(maxsize=1)
def nodes() -> pd.DataFrame:
    """zone_nodes_hourly: one row per (zone, hour), sorted by zone then ts_utc."""
    df = pd.read_parquet(dataset_path("zone_nodes_hourly", "zone_nodes_hourly.parquet"))
    return df.sort_values(["zone", "ts_utc"]).reset_index(drop=True)


@lru_cache(maxsize=4)
def engineered(cols: tuple[str, ...]) -> pd.DataFrame:
    """Columns of zone_features_hourly, in the row order of nodes(): the engineered zone table built by
    epgnn.pipeline on branch skl (v1.0) plus, from v1.1, the wind and solar forecast columns of
    epgnn.data.windsolar, from v1.2 the generation-outage columns of epgnn.data.outages and, from v1.3, the
    morning-weather columns of epgnn.data.gfs (ten zones in v1.3, all 45 from v1.4). Must be pinned:
    scripts/datasets/datasets.py pull zone_features_hourly@v1.4 --pin"""
    try:
        path = dataset_path("zone_features_hourly", "zone_features_hourly.parquet")
    except KeyError as e:
        raise KeyError("zone_features_hourly is not pinned; run: scripts/datasets/datasets.py pull zone_features_hourly@v1.4 --pin") from e
    df = pd.read_parquet(path, columns=["zone", "ts_utc", *cols]).sort_values(["zone", "ts_utc"]).reset_index(drop=True)
    n = nodes()
    assert len(df) == len(n) and (df.zone == n.zone).all() and (df.ts_utc == n.ts_utc).all(), \
        "zone_features_hourly does not have the rows of zone_nodes_hourly"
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

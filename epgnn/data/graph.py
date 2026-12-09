"""The zone graph used by ZoneGAT and baseline_gat: a link for every physical interconnector, in both directions.

zone_graph(zones) returns an edge_index as in PyG: an array of shape (2, number of links) of zone positions, where
row 0 is the sending zone and row 1 the receiving zone. The graph is the same for every hour; the model copies it
once per (day, hour) snapshot (epgnn.models.gat.batch_snapshots).

The graph controls (the links switched off, rewired at random, or rewired to join distant zones) are on branch
experiments_bestmodel_graph_controls.
"""
import numpy as np

from epgnn.data import tables


def zone_graph(zones: list[str]) -> np.ndarray:
    """The links between `zones` from the interconnector list, each in both directions: (2, number of links)."""
    # each zone's position in the model's zone order (the order of its tensors)
    position = {zone: i for i, zone in enumerate(zones)}

    # keep only the links between the zones of this run (all 45 unless the config names fewer)
    links = tables.edge_pairs()
    links = links[links.from_zone.isin(position) & links.to_zone.isin(position)]

    # row 0: the zone a message comes from, row 1: the zone it goes to
    return np.array([[position[zone] for zone in links.from_zone],
                     [position[zone] for zone in links.to_zone]], dtype="int64")

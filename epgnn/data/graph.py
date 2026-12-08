"""The zone graph used by ZoneGAT and the GAT baselines, and its shuffled control.

zone_graph(zones)                  the real graph: a link for every physical interconnector, in both directions
zone_graph(zones, shuffled=True)   the control graph: the same number of links per zone, but random partners

Both return an edge_index as in PyG: an array of shape (2, number of links) of zone positions, where row 0 is the
sending zone and row 1 the receiving zone. The graph is the same for every hour; the model copies it once per
(day, hour) snapshot (epgnn.models.gat.batch_snapshots).
"""
import numpy as np

from epgnn.data import tables


def zone_graph(zones: list[str], shuffled: bool = False, seed: int = 0) -> np.ndarray:
    """The links between `zones` from the interconnector list, each in both directions: (2, number of links).
    With shuffled=True, the links are rewired at random (see rewire), so only *which* zones are linked changes."""
    position = {zone: i for i, zone in enumerate(zones)}
    links = tables.edge_pairs()
    links = links[links.from_zone.isin(position) & links.to_zone.isin(position)]

    edge_index = np.array([[position[zone] for zone in links.from_zone],
                           [position[zone] for zone in links.to_zone]], dtype="int64")
    if shuffled:
        return rewire(edge_index, seed)
    return edge_index


def rewire(edge_index: np.ndarray, seed: int = 0, swaps_per_link: int = 10) -> np.ndarray:
    """A random graph in which every zone has as many links as in `edge_index`.

    Method (double edge swaps): pick two links at random, A-B and C-D, and swap their ends to get A-D and C-B.
    Every zone keeps its number of links. A swap is skipped when it would link a zone to itself or create a link
    that already exists. After 10 swaps per link, the graph has little left of the real one."""
    # every link once, as (smaller zone, larger zone)
    links = sorted({(min(sender, receiver), max(sender, receiver)) for sender, receiver in edge_index.T.tolist()})
    assert 2 * len(links) == edge_index.shape[1] and all(first != second for first, second in links), \
        "expects every link once in each direction, and no self-links"

    rng = np.random.default_rng(seed)
    current = set(links)
    swaps_done, tries, swaps_wanted = 0, 0, swaps_per_link * len(links)

    while swaps_done < swaps_wanted and tries < 200 * swaps_wanted:
        tries += 1

        # pick two links, A-B and C-D (the second one in a random direction)
        i, j = rng.choice(len(links), 2, replace=False)
        (zone_a, zone_b), (zone_c, zone_d) = links[i], links[j]
        if rng.random() < 0.5:
            zone_c, zone_d = zone_d, zone_c

        # the swapped links: A-D and C-B
        new_link_1 = (min(zone_a, zone_d), max(zone_a, zone_d))
        new_link_2 = (min(zone_c, zone_b), max(zone_c, zone_b))
        if len({zone_a, zone_b, zone_c, zone_d}) < 4 or new_link_1 in current or new_link_2 in current:
            continue                              # it would make a self-link or a duplicate

        current -= {links[i], links[j]}
        current |= {new_link_1, new_link_2}
        links[i], links[j] = new_link_1, new_link_2
        swaps_done += 1

    # back to both directions
    one_way = np.array(sorted(current), dtype="int64").T
    return np.concatenate([one_way, one_way[::-1]], axis=1)

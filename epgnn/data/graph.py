"""The zone graph of checkpoint 3 and its shuffled control.

zone_graph   the zone-zone graph over the physical interconnector list (zone_edges_hourly), every link in
             both directions; the same graph for every delivery hour
rewire       the shuffled control graph: same number of links per zone, random partners

Both return plain numpy edge_index arrays over zone positions; the model copies the graph once per
(day, hour) snapshot of a batch (epgnn.models.gat).
"""
import numpy as np

from epgnn.data import tables


def zone_graph(zones: list[str], shuffled: bool = False, seed: int = 0) -> np.ndarray:
    """Directed edge_index (2, E) over `zones` from the interconnector list: every link in both directions.
    `shuffled` is the control graph: the links are rewired at random (see rewire), so only *which* zones are
    connected changes."""
    zi = {z: i for i, z in enumerate(zones)}
    p = tables.edge_pairs()
    p = p[p.from_zone.isin(zi) & p.to_zone.isin(zi)]
    ei = np.array([[zi[a] for a in p.from_zone], [zi[b] for b in p.to_zone]], dtype="int64")
    return rewire(ei, seed) if shuffled else ei


def rewire(ei: np.ndarray, seed: int = 0, swaps_per_link: int = 10) -> np.ndarray:
    """Random graph with the same number of links at every node as `ei` (double-edge swaps: links a-b and
    c-d become a-d and c-b). Links stay two-way, and no self-link or duplicate is created, so the result
    differs from the real graph only in which nodes are connected."""
    links = sorted({(min(a, b), max(a, b)) for a, b in ei.T.tolist()})
    assert 2 * len(links) == ei.shape[1] and all(a != b for a, b in links), "expects every link once per direction"
    rng = np.random.default_rng(seed)
    have, done, tries, target = set(links), 0, 0, swaps_per_link * len(links)
    while done < target and tries < 200 * target:
        tries += 1
        i, j = rng.choice(len(links), 2, replace=False)
        (a, b), (c, d) = links[i], links[j]
        if rng.random() < 0.5:
            c, d = d, c
        new1, new2 = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if len({a, b, c, d}) < 4 or new1 in have or new2 in have:
            continue
        have -= {links[i], links[j]}
        have |= {new1, new2}
        links[i], links[j] = new1, new2
        done += 1
    one_way = np.array(sorted(have), dtype="int64").T
    return np.concatenate([one_way, one_way[::-1]], axis=1)

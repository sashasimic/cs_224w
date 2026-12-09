"""The zone graph used by ZoneGAT and the GAT baselines, and its two rewired controls.

zone_graph(zones)                  the real graph: a link for every physical interconnector, in both directions
zone_graph(zones, shuffled=True)   control: the same number of links per zone, but random partners
zone_graph(zones, wrong=True)      control, close to the worst case: the same number of links per zone, but every
                                   link joins two zones that are at least 3 links apart on the real graph

All return an edge_index as in PyG: an array of shape (2, number of links) of zone positions, where row 0 is the
sending zone and row 1 the receiving zone. The graph is the same for every hour; the model copies it once per
(day, hour) snapshot (epgnn.models.gat.batch_snapshots).
"""
import math
from collections import deque

import numpy as np

from epgnn.data import tables


def zone_graph(zones: list[str], shuffled: bool = False, wrong: bool = False, seed: int = 0) -> np.ndarray:
    """The links between `zones` from the interconnector list, each in both directions: (2, number of links).
    With shuffled=True, the links are rewired at random (see rewire); with wrong=True, they are rewired to join zones
    that are far apart (see rewire_wrong). Either way only *which* zones are linked changes."""
    position = {zone: i for i, zone in enumerate(zones)}
    links = tables.edge_pairs()
    links = links[links.from_zone.isin(position) & links.to_zone.isin(position)]

    edge_index = np.array([[position[zone] for zone in links.from_zone],
                           [position[zone] for zone in links.to_zone]], dtype="int64")
    if shuffled:
        return rewire(edge_index, seed)
    if wrong:
        return rewire_wrong(edge_index, seed)
    return edge_index


def hop_distances(edge_index: np.ndarray, num_zones: int) -> np.ndarray:
    """The number of links on the shortest path between every two zones: (num_zones, num_zones).
    Found by breadth-first search from every zone."""
    neighbours = {zone: set() for zone in range(num_zones)}
    for sender, receiver in edge_index.T.tolist():
        neighbours[sender].add(receiver)

    hops = np.zeros((num_zones, num_zones), dtype="int64")
    for start in range(num_zones):
        distance = {start: 0}
        queue = deque([start])
        while queue:
            zone = queue.popleft()
            for neighbour in neighbours[zone]:
                if neighbour not in distance:
                    distance[neighbour] = distance[zone] + 1
                    queue.append(neighbour)
        for zone, hop_count in distance.items():
            hops[start, zone] = hop_count
    return hops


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


def rewire_wrong(edge_index: np.ndarray, seed: int = 0, min_hops: int = 3, steps: int = 400_000) -> np.ndarray:
    """The wrong graph, a control close to the worst case: every zone keeps its number of links, but each link joins
    two zones that are at least `min_hops` links apart on the real graph. So no zone is linked to a real neighbour, or to a
    neighbour's neighbour: France, for example, is linked to Croatia, Serbia, Slovakia and zones in Norway and Sweden.

    Method: the same double edge swaps as rewire (A-B and C-D become A-D and C-B), but a swap is kept when it makes
    the links longer, counting every link of `min_hops` or more as long enough. Swaps that make the links shorter are
    sometimes kept too, more often at the start (simulated annealing), so the search does not get stuck. With 3 hops
    every link reaches the target; 4 is not possible, because DE_LU has 14 links and only 8 zones 4 or more hops away."""
    hops = hop_distances(edge_index, int(edge_index.max()) + 1)
    score = np.minimum(hops, min_hops)                    # a link counts as long enough from min_hops on

    # every link once, as (smaller zone, larger zone)
    links = sorted({(min(sender, receiver), max(sender, receiver)) for sender, receiver in edge_index.T.tolist()})
    rng = np.random.default_rng(seed)
    current = set(links)

    for step in range(steps):
        temperature = 2.0 * (0.01 / 2.0) ** (step / steps)          # from 2 down to 0.01

        # pick two links, A-B and C-D (the second one in a random direction), and swap their ends: A-D and C-B
        i, j = rng.choice(len(links), 2, replace=False)
        (zone_a, zone_b), (zone_c, zone_d) = links[i], links[j]
        if rng.random() < 0.5:
            zone_c, zone_d = zone_d, zone_c
        new_link_1 = (min(zone_a, zone_d), max(zone_a, zone_d))
        new_link_2 = (min(zone_c, zone_b), max(zone_c, zone_b))
        if len({zone_a, zone_b, zone_c, zone_d}) < 4 or new_link_1 in current or new_link_2 in current:
            continue                              # it would make a self-link or a duplicate

        # keep the swap if the links get longer; if they get shorter, only sometimes
        gain = score[new_link_1] + score[new_link_2] - score[links[i]] - score[links[j]]
        if gain < 0 and rng.random() >= math.exp(gain / temperature):
            continue

        current -= {links[i], links[j]}
        current |= {new_link_1, new_link_2}
        links[i], links[j] = new_link_1, new_link_2

    shortest = min(int(hops[link]) for link in current)
    assert shortest >= min_hops, f"could not make every link {min_hops} hops long (shortest: {shortest})"

    # back to both directions
    one_way = np.array(sorted(current), dtype="int64").T
    return np.concatenate([one_way, one_way[::-1]], axis=1)

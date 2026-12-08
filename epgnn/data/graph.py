"""Per-day graphs.

zone_graph            the static zone-zone graph (interconnects) with its per-day edge features; checkpoint 3
rewire                the shuffled control graph: same number of links per zone, random partners
laplacian_pe          Laplacian-eigenvector positional encoding of the zones (config zone_pe)
edge_inputs           lagged flows on the links, per delivery hour (config edge_feats: flows)

Both return plain numpy so the model files decide how to build the torch_geometric batch.
"""
import numpy as np
import pandas as pd

HOUR_NS = 3_600_000_000_000

from epgnn.data import features as F
from epgnn.data import tables


def zone_index(zones: list[str]) -> dict[str, int]:
    return {z: i for i, z in enumerate(zones)}


def zone_graph(zones: list[str], shuffled: bool = False, seed: int = 0) -> np.ndarray:
    """Directed edge_index (2, E) over `zones` from the interconnector list: every link in both directions.
    `shuffled` is the control graph: the links are rewired at random (see rewire), so only *which* zones are
    connected changes."""
    zi = zone_index(zones)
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


def laplacian_pe(zones: list[str], k: int = 8, fix_signs: bool = False) -> np.ndarray:
    """Zone positional encoding (lectures 7, 8, 13), (len(zones), k): the eigenvectors of L = D - A of the
    undirected interconnector graph with the k smallest non-zero eigenvalues (the constant one is dropped).
    Row i says where zone i sits: centre vs periphery, and which region. Signs are arbitrary: by default the
    model flips them at random in training (pe_signs: random). With fix_signs each eigenvector is turned so
    that its largest entry is positive, and the model uses it as it is (pe_signs: fixed): on one fixed graph
    the encoding is then the same in training and evaluation. That is well defined only if the k eigenvalues
    are distinct (on the 45-zone graph they are). Always built from the real graph, also for the shuffled and
    no-graph controls, so those controls still differ from checkpoint 3 only in the messages."""
    ei = zone_graph(zones)
    a = np.zeros((len(zones), len(zones)))
    a[ei[0], ei[1]] = 1.0
    a = np.maximum(a, a.T)
    val, vec = np.linalg.eigh(np.diag(a.sum(1)) - a)
    pe = vec[:, 1:k + 1]
    if fix_signs:
        if np.any(np.diff(val[1:k + 1]) < 1e-6):
            raise ValueError("fixed signs need distinct eigenvalues")
        big = np.abs(pe).argmax(axis=0)
        pe = pe * np.sign(pe[big, np.arange(pe.shape[1])])
    return pe.astype("float32")


def _last_hour_of_25h_day(all_hours: np.ndarray) -> np.ndarray:
    """Rows of the hourly grid whose hour 24 elapsed hours earlier lies on the same local day: the last hour
    of the 25-hour day of the autumn clock change. A 24-hour lag of that hour is a value of the day itself."""
    local = pd.DatetimeIndex(all_hours, tz="UTC").tz_convert("Europe/Brussels")
    earlier = pd.DatetimeIndex(all_hours - 24 * HOUR_NS, tz="UTC").tz_convert("Europe/Brussels")
    same_day = np.flatnonzero(local.normalize() == earlier.normalize())
    return same_day[same_day > 0]


def edge_inputs(zones: list[str], hours: np.ndarray, shuffled: bool = False, seed: int = 0) -> np.ndarray:
    """Link features for the delivery hours `hours` (int64 ns), aligned with zone_graph(zones, shuffled, seed):
    (len(hours), E, 2 * len(F.EDGE_KNOWN_AT_CUTOFF)), float32, NaN where the source has no value.

    For the directed link a -> b the first half is the lagged flow a -> b and the second half the lagged flow
    b -> a, both as log1p(MW). All columns are lags that are known at the cutoff (features.EDGE_KNOWN_AT_CUTOFF).
    On the 25-hour day of the autumn clock change the last hour is 24 elapsed hours after the first, so its
    flow_sched_lag24 would be that day's own schedule, an auction outcome; it takes the previous hour's value.

    With `shuffled` the graph is the rewired control. Its links do not exist physically, so each one is given
    the whole feature series of one real link, drawn without replacement: the link data stays, only its
    attachment to zones is destroyed.
    """
    cols = F.EDGE_KNOWN_AT_CUTOFF
    zi = zone_index(zones)
    real = zone_graph(zones)
    n_e = real.shape[1]
    slot = np.full((len(zones), len(zones)), -1, dtype="int64")
    slot[real[0], real[1]] = np.arange(n_e)
    e = tables.edges()
    e = e[e.from_zone.isin(zi) & e.to_zone.isin(zi)]
    t = pd.DatetimeIndex(e.ts_utc).tz_convert("UTC").as_unit("ns").asi8
    all_hours = np.unique(t)
    k = slot[e.from_zone.map(zi).to_numpy(), e.to_zone.map(zi).to_numpy()]
    cube = np.full((len(all_hours), n_e, len(cols)), np.nan, dtype="float32")
    cube[np.searchsorted(all_hours, t)[k >= 0], k[k >= 0]] = e[cols].to_numpy(dtype="float32")[k >= 0]
    if "flow_sched_lag24" in cols:
        same_day = _last_hour_of_25h_day(all_hours)
        j = cols.index("flow_sched_lag24")
        cube[same_day, :, j] = cube[same_day - 1, :, j]
    reverse = slot[real[1], real[0]]
    both = np.log1p(np.clip(np.concatenate([cube, cube[:, reverse]], axis=2), 0, None))
    take = np.arange(n_e)
    if shuffled:
        links = np.array(sorted({(min(a, b), max(a, b)) for a, b in real.T.tolist()}), dtype="int64")
        perm = np.random.default_rng([seed, 1]).permutation(len(links))
        take = np.concatenate([slot[links[perm, 0], links[perm, 1]], slot[links[perm, 1], links[perm, 0]]])
    rows = np.searchsorted(all_hours, hours).clip(max=len(all_hours) - 1)
    out = both[rows][:, take]
    out[all_hours[rows] != hours] = np.nan
    return out

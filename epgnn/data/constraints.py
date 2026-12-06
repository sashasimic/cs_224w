"""Core flow-based constraints as model inputs, in three forms (config key `constraints` of the gat model).

Source: constraints_hourly (one row per presolved constraint and hour, June 2022 on: margins and the PTDF
towards each of the 12 Core zones; built by epgnn.pipeline on branch skl). The per-zone summaries of the same
table are the `jao_*` columns of zone_features_hourly (features.JAO_EXPOSURE_LAG24); the forms here keep
more of the structure:

  links   numbers on the existing interconnector links (link_features): for a link between two Core zones,
          how an exchange across it loads the constraints of the hour
  meta    new links between every pair of Core zones (meta_graph, meta_features): the two hops zone ->
          constraint -> zone folded into one, with a strength summed over the constraints both zones load
  nodes   the constraints themselves as nodes of the hour (node_store): features of each constraint and its
          PTDF towards the Core zones

Timing (source_hours). A delivery hour reads the domain of the same UTC hour one day earlier: for a delivery
day D that is the domain of D-1, published on D-2, so it is known at the cutoff under any reading of the
publication times (the rule of the `_lag24` zone columns). The last hour of the 25-hour day is 24 elapsed
hours after that day's first hour; it reads one hour further back, so no hour reads its own day's domain.
`scramble_seed` is the control: whole UTC days of the domain are permuted, hour of day kept, so a delivery
day reads a real domain of a random other day.

PTDF reference. The published hub PTDFs are zone-to-slack, so one constant can be added to all hubs of a
constraint without changing any flow. Two slack-free quantities are used:
  zone-to-zone   PTDF_a - PTDF_b: the flow on the constraint per MW sent from a to b (links)
  zone-to-rest   PTDF_z - mean of the other hubs' PTDFs: per MW exported from z and taken up evenly by the
                 other Core zones (meta, nodes; the definition of epgnn.pipeline.constraints on branch skl)
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from epgnn.data import graph as G
from epgnn.paths import dataset_path

HOUR_NS = G.HOUR_NS
CORE = ["AT", "BE", "CZ", "DE_LU", "FR", "HR", "HU", "NL", "PL", "RO", "SI", "SK"]
PTDF_MIN = 0.05                     # a zone or an exchange "loads" a constraint from this PTDF on
# scale-free features of one constraint (the set of epgnn.models.gat_constraints on branch skl)
NODE_FEATURES = ["ram_fmax", "ram_grid_fmax", "amr_fmax", "min_ram_factor", "frm_fmax", "f0core_fmax", "fltn_fmax", "log_fmax"]
LINK_COLUMNS = ["n_loaded", "min_ram_fmax", "tightness", "room"]         # per direction of a link
META_COLUMNS = ["co_signed", "co_abs", "n_shared", "min_ram_shared", "has"]
CHUNK_HOURS = 2000


def rest_ptdf(p: np.ndarray) -> np.ndarray:
    """Zone-to-rest PTDFs from hub PTDFs, (..., Zc) -> (..., Zc). A missing hub is left out of the means and
    stays NaN."""
    p = np.asarray(p, dtype=np.float64)
    ok = np.isfinite(p)
    n = ok.sum(-1, keepdims=True)
    s = np.where(ok, p, 0.0).sum(-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        rest_mean = np.where(n > 1, (s - np.where(ok, p, 0.0)) / (n - 1), np.nan)
    return np.where(ok, p - rest_mean, np.nan)


def _arrays(df: pd.DataFrame) -> dict:
    """The table as arrays, rows grouped by hour: hours (Hc,) sorted, start (Hc + 1,) row offsets, and per row
    raw / rest PTDF (12), ram_fmax, ram (MW), scarcity = 1 - min(RAM/Fmax, 1) in [0, 1], x (8 node features)."""
    df = df.sort_values("ts_utc", kind="stable")
    ts = pd.DatetimeIndex(df.ts_utc).tz_convert("UTC").as_unit("ns").asi8
    hours, start = np.unique(ts, return_index=True)
    raw = df[[f"ptdf_{z}" for z in CORE]].to_numpy(dtype=np.float64)
    fmax = df.fmax.where(df.fmax > 0)
    x = np.stack([df.ram_fmax, df.ram_grid_fmax, df.amr_fmax, df.min_ram_factor, df.frm / fmax, df.f0core / fmax,
                  (df.fltn / fmax).clip(-3, 3), np.log1p(df.fmax.clip(lower=0)) / 8], axis=1)
    ram_fmax = df.ram_fmax.to_numpy(dtype=np.float32)
    return {"hours": hours, "start": np.append(start, len(df)).astype("int64"), "raw": raw.astype(np.float32),
            "rest": rest_ptdf(raw).astype(np.float32), "ram_fmax": ram_fmax, "ram": df.ram.to_numpy(dtype=np.float32),
            "scarcity": np.nan_to_num(1 - np.clip(ram_fmax, None, 1), nan=0.0).clip(0, 1).astype(np.float32),
            "x": np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clip(-8, 8).astype(np.float32)}


@lru_cache(maxsize=1)
def table() -> dict:
    """constraints_hourly as arrays (see _arrays), cached."""
    cols = ["ts_utc", "ram_fmax", "ram", "fmax", "frm", "f0core", "fltn", "amr", "min_ram_factor", "ram_grid_fmax",
            "amr_fmax"] + [f"ptdf_{z}" for z in CORE]
    return _arrays(pq.read_table(dataset_path("constraints_hourly", "constraints_hourly.parquet"), columns=cols).to_pandas())


# ---- which hour's domain a delivery hour reads ------------------------------------------------------------

def _local_day(hours: np.ndarray) -> np.ndarray:
    return pd.DatetimeIndex(hours, tz="UTC").tz_convert("Europe/Brussels").normalize().asi8


def source_hours(hours: np.ndarray, lag_hours: int = 24, scramble_seed: int | None = None,
                 domain_hours: np.ndarray | None = None) -> np.ndarray:
    """For each delivery hour (int64 ns UTC) the hour whose domain it reads; see the module doc. With
    `scramble_seed`, the whole UTC days of `domain_hours` that have all 24 hours are permuted."""
    if lag_hours < 24:
        raise ValueError("the domain of the delivery day itself is not a safe input: lag_hours must be >= 24")
    hours = np.asarray(hours, dtype="int64")
    src = hours - lag_hours * HOUR_NS
    src = np.where(_local_day(hours) == _local_day(src), src - HOUR_NS, src)     # never the delivery day's own domain
    if scramble_seed is not None:
        assert domain_hours is not None
        day_ns = 24 * HOUR_NS
        days, counts = np.unique(domain_hours // day_ns, return_counts=True)
        full = days[counts == 24]
        new = dict(zip(full.tolist(), np.random.default_rng([scramble_seed, 3]).permutation(full).tolist()))
        d = src // day_ns
        src = np.array([new.get(x, x) for x in d.tolist()], dtype="int64") * day_ns + src % day_ns
    return src


def _rows(t: dict, src: np.ndarray) -> np.ndarray:
    """Position of each source hour in the table's hours, -1 where the table has no domain for it."""
    i = np.searchsorted(t["hours"], src).clip(max=len(t["hours"]) - 1)
    return np.where(t["hours"][i] == src, i, -1)


def _chunks(t: dict):
    """(first hour, last hour + 1, first row, last row + 1, row starts within the chunk) over the table."""
    n = len(t["hours"])
    for a in range(0, n, CHUNK_HOURS):
        b = min(a + CHUNK_HOURS, n)
        r0, r1 = t["start"][a], t["start"][b]
        yield a, b, r0, r1, t["start"][a:b] - r0


# ---- links: numbers on the interconnector links -----------------------------------------------------------

def _link_table(t: dict, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """(Hc, len(ia), 4) per table hour and directed Core pair a -> b (positions in CORE), LINK_COLUMNS:
    n_loaded      constraints the exchange loads: zone-to-zone PTDF d = PTDF_a - PTDF_b >= PTDF_MIN
    min_ram_fmax  the smallest RAM/Fmax among them
    tightness     sum d+ s / sum d+ with s = scarcity: the PTDF-weighted mean scarcity on the loaded side
    room          min RAM / d among them, MW: the extra exchange a -> b the tightest of them leaves
    NaN where no constraint is loaded (n_loaded = 0)."""
    out = np.full((len(t["hours"]), len(ia), 4), np.nan, dtype=np.float32)
    for a, b, r0, r1, st in _chunks(t):
        d = np.nan_to_num(t["raw"][r0:r1][:, ia] - t["raw"][r0:r1][:, ib], nan=0.0)
        loaded = d >= PTDF_MIN
        dp = np.clip(d, 0, None)
        n = np.add.reduceat(loaded.astype(np.float32), st, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ramf = np.minimum.reduceat(np.where(loaded, t["ram_fmax"][r0:r1, None], np.inf), st, axis=0)
            tight = np.add.reduceat(dp * t["scarcity"][r0:r1, None], st, axis=0) / np.add.reduceat(dp, st, axis=0)
            room = np.minimum.reduceat(np.where(loaded, np.clip(t["ram"][r0:r1, None], 0, None) / np.where(loaded, d, 1.0), np.inf), st, axis=0)
        some = n > 0
        out[a:b, :, 0] = n
        out[a:b, :, 1] = np.where(some, ramf, np.nan)
        out[a:b, :, 2] = np.where(some, tight, np.nan)
        out[a:b, :, 3] = np.where(some, room, np.nan)
    return out


def link_features(zones: list[str], hours: np.ndarray, lag_hours: int = 24, scramble_seed: int | None = None,
                  t: dict | None = None) -> np.ndarray:
    """Constraint numbers for the directed links of G.zone_graph(zones) and the delivery hours `hours`:
    (len(hours), E, 9) float32 = LINK_COLUMNS for the direction a -> b, the same for b -> a, and 1.0 where the
    link joins two Core zones and the hour has a domain, else 0.0. n_loaded is log1p(count), room log1p(MW).
    Links with a non-Core end and hours without a domain are NaN (and 0.0 in the last column)."""
    t = t or table()
    ei = G.zone_graph(zones)
    ci = {z: i for i, z in enumerate(CORE)}
    a, b = [zones[i] for i in ei[0]], [zones[i] for i in ei[1]]
    both = np.array([x in ci and y in ci for x, y in zip(a, b)])
    ia = np.array([ci[x] for x, k in zip(a, both) if k], dtype="int64")
    ib = np.array([ci[y] for y, k in zip(b, both) if k], dtype="int64")
    fwd, rev = _link_table(t, ia, ib), _link_table(t, ib, ia)
    for f in (fwd, rev):
        f[..., 0], f[..., 3] = np.log1p(f[..., 0]), np.log1p(f[..., 3])
    rows = _rows(t, source_hours(hours, lag_hours, scramble_seed, t["hours"]))
    out = np.full((len(hours), ei.shape[1], 9), np.nan, dtype=np.float32)
    out[..., 8] = 0.0
    ok = rows >= 0
    cols = np.flatnonzero(both)
    out[np.ix_(ok, cols, np.arange(4))] = fwd[rows[ok]]
    out[np.ix_(ok, cols, np.arange(4, 8))] = rev[rows[ok]]
    out[np.ix_(ok, cols, [8])] = 1.0
    return out


# ---- meta: zone -> constraint -> zone folded into zone -> zone ----------------------------------------------

def meta_graph(zones: list[str]) -> np.ndarray:
    """Directed edge_index (2, Em) over `zones`: every ordered pair of distinct Core zones (source, target)."""
    core = [zones.index(z) for z in CORE if z in zones]
    return np.array([[a, b] for a in core for b in core if a != b], dtype="int64").T


def meta_features(zones: list[str], hours: np.ndarray, lag_hours: int = 24, scramble_seed: int | None = None,
                  t: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For the edges of meta_graph(zones) and the delivery hours `hours`, with P the zone-to-rest PTDF and the
    sums running over the constraints c of the source hour:

    features (len(hours), Em, 5), META_COLUMNS
      co_signed       sum_c s_c P_ca P_cb     > 0: a and b load the same tight constraints in the same direction
      co_abs          sum_c s_c |P_ca| |P_cb|
      n_shared        log1p of the number of constraints both load (|P| >= PTDF_MIN at both)
      min_ram_shared  the smallest RAM/Fmax among those, NaN if none
      has             1.0 where the hour has a domain, else 0.0 (the other columns are then NaN)
    weights (len(hours), Em, 2): co_signed split into its positive and negative part and divided, per target
      zone, by the sum of |co_signed| over its incoming edges: the fixed weights of the "weight" message.
      All zero where the hour has no domain.
    Both are symmetric in a and b except for the per-target normalisation of the weights."""
    t = t or table()
    ei = meta_graph(zones)
    ci = {z: i for i, z in enumerate(CORE)}
    ia = np.array([ci[zones[i]] for i in ei[0]], dtype="int64")
    ib = np.array([ci[zones[i]] for i in ei[1]], dtype="int64")
    tab = np.full((len(t["hours"]), ei.shape[1], 4), np.nan, dtype=np.float32)
    for a, b, r0, r1, st in _chunks(t):
        p = np.nan_to_num(t["rest"][r0:r1], nan=0.0)
        pa, pb, s = p[:, ia], p[:, ib], t["scarcity"][r0:r1, None]
        shared = (np.abs(pa) >= PTDF_MIN) & (np.abs(pb) >= PTDF_MIN)
        n = np.add.reduceat(shared.astype(np.float32), st, axis=0)
        tab[a:b, :, 0] = np.add.reduceat(s * pa * pb, st, axis=0)
        tab[a:b, :, 1] = np.add.reduceat(s * np.abs(pa * pb), st, axis=0)
        tab[a:b, :, 2] = np.log1p(n)
        tab[a:b, :, 3] = np.where(n > 0, np.minimum.reduceat(np.where(shared, t["ram_fmax"][r0:r1, None], np.inf), st, axis=0), np.nan)
    rows = _rows(t, source_hours(hours, lag_hours, scramble_seed, t["hours"]))
    ok = rows >= 0
    feats = np.full((len(hours), ei.shape[1], 5), np.nan, dtype=np.float32)
    feats[..., 4] = 0.0
    feats[ok, :, :4] = tab[rows[ok]]
    feats[ok, :, 4] = 1.0
    co = np.nan_to_num(feats[..., 0], nan=0.0)
    total = np.zeros((len(hours), len(zones)), dtype=np.float32)
    np.add.at(total, (slice(None), ei[1]), np.abs(co))
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.stack([np.clip(co, 0, None), np.clip(-co, 0, None)], axis=2) / total[:, ei[1], None]
    return feats, np.nan_to_num(w, nan=0.0, posinf=0.0).astype(np.float32)


# ---- nodes: the constraints of the hour as nodes -----------------------------------------------------------

def node_store(zones: list[str], hours: np.ndarray, lag_hours: int = 24, scramble_seed: int | None = None,
               t: dict | None = None) -> dict:
    """The constraints each delivery hour reads, padded to the largest hour:
      row    (len(hours),) position of the hour's source hour in the arrays below, -1 = no domain
      x      (Hs, Cmax, len(NODE_FEATURES)) float16, zeros in the padding
      p      (Hs, Cmax, Zc) float16: zone-to-rest PTDF towards core, zeros where absent
      n      (Hs,) number of constraints of the hour
      core   (Zc,) positions in `zones` of the Core zones the PTDF columns refer to
    Only the source hours that some delivery hour reads are stored."""
    t = t or table()
    rows = _rows(t, source_hours(hours, lag_hours, scramble_seed, t["hours"]))
    used = np.unique(rows[rows >= 0])
    pos = np.full(len(t["hours"]), -1, dtype="int64")
    pos[used] = np.arange(len(used))
    keep = [i for i, z in enumerate(CORE) if z in zones]
    n = (t["start"][used + 1] - t["start"][used]).astype("int64")
    cmax = int(n.max()) if len(n) else 0
    x = np.zeros((len(used), cmax, len(NODE_FEATURES)), dtype=np.float16)
    p = np.zeros((len(used), cmax, len(keep)), dtype=np.float16)
    for k, h in enumerate(used):
        r0, r1 = t["start"][h], t["start"][h + 1]
        x[k, :r1 - r0] = t["x"][r0:r1]
        p[k, :r1 - r0] = np.nan_to_num(t["rest"][r0:r1][:, keep], nan=0.0)
    return {"row": np.where(rows >= 0, pos[rows.clip(min=0)], -1), "x": x, "p": p, "n": n,
            "core": np.array([zones.index(CORE[i]) for i in keep], dtype="int64")}

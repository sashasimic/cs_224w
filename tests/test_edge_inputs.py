"""Link features: aligned with the graph, known at the cutoff, and attached as intended on the shuffled control.
Run from the repository root: python -m pytest tests/test_edge_inputs.py

  1. values equal the edge table (log1p MW), forward and reverse direction of every link
  2. on the 25-hour day the last hour's scheduled exchange does not come from that day's own schedule
  3. overwriting everything unknown at the cutoff leaves the features of that day unchanged
  4. the shuffled graph carries every real link's series exactly once
  5. in the model, the link features of one hour move only that hour's forecasts (both message types)

Link capacity (edge_inputs(capacity=...), features.EDGE_CAPACITY):
  6. "day" appends the delivery hour's maxbex in both directions and a 0/1 column; nothing before June 2022
  7. "day" reads no flow or schedule of the delivery day and no capacity of a later day
  8. "lag24" is the capacity of the day before and reads nothing of the delivery day, also on the 25-hour day
  9. "scrambled" keeps every link's values and its 0/1 column but moves them to other days
"""
import numpy as np
import pandas as pd
import torch

from epgnn.data import features as F
from epgnn.data import graph as G
from epgnn.data import samples as S
from epgnn.data import tables
from epgnn.models.gat import ZoneGAT

ZONES = ["BE", "DE_LU", "FR", "NL"]          # Core zones: the scheduled exchange exists from June 2022
COLS = F.EDGE_KNOWN_AT_CUTOFF
H1 = pd.Timedelta(hours=1)


def _hours(day: str) -> np.ndarray:
    n = tables.nodes()
    return pd.DatetimeIndex(n[(n.zone == "FR") & (n.delivery_date == day)].ts_utc).tz_convert("UTC").as_unit("ns").asi8


def _edges() -> pd.DataFrame:
    e = tables.edges()
    return e[e.from_zone.isin(ZONES) & e.to_zone.isin(ZONES)].copy()


def test_values_match_the_table() -> None:
    hours = _hours("2024-07-10")
    x, ei = G.edge_inputs(ZONES, hours), G.zone_graph(ZONES)
    e = _edges().set_index(["from_zone", "to_zone", "ts_utc"])
    assert x.shape == (len(hours), ei.shape[1], 2 * len(COLS))
    for k in range(ei.shape[1]):
        a, b = ZONES[ei[0, k]], ZONES[ei[1, k]]
        for t in (0, 11, 23):
            ts = pd.Timestamp(hours[t], tz="UTC")
            want = np.log1p(np.concatenate([e.loc[(a, b, ts), COLS].to_numpy("float32"), e.loc[(b, a, ts), COLS].to_numpy("float32")]))
            assert np.allclose(x[t, k], want, equal_nan=True, atol=1e-5)


def test_scheduled_exchange_never_comes_from_day_d() -> None:
    hours = _hours("2024-10-27")
    assert len(hours) == 25
    x, ei, j = G.edge_inputs(ZONES, hours), G.zone_graph(ZONES), COLS.index("flow_sched_lag24")
    e = _edges().set_index(["from_zone", "to_zone", "ts_utc"])
    last, first = pd.Timestamp(hours[24], tz="UTC"), pd.Timestamp(hours[0], tz="UTC")
    stored = np.array([e.loc[(ZONES[a], ZONES[b], last), "flow_sched_lag24"] for a, b in ei.T])
    own_day = np.array([e.loc[(ZONES[a], ZONES[b], first), "flow_sched"] for a, b in ei.T])
    assert np.allclose(stored, own_day, equal_nan=True)                 # the table's lag IS the day's own schedule
    assert np.array_equal(x[24, :, j], x[23, :, j], equal_nan=True)     # we pass on the previous hour's value
    assert not np.allclose(x[24, :, j], np.log1p(stored), equal_nan=True)


def test_destroying_the_future_changes_nothing() -> None:
    for day in ("2024-10-27", "2025-01-15", "2025-03-30"):
        hours = _hours(day)
        clean = G.edge_inputs(ZONES, hours)                              # also fills the cached link list
        small = _edges()
        t = pd.DatetimeIndex(small.ts_utc)
        cut = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=S.CUTOFF_UTC)
        start = pd.Timestamp(hours[0], tz="UTC")
        small.loc[t >= cut, "flow_phys"] = 9e3                           # flows of hours not finished at the cutoff
        small.loc[t - 48 * H1 >= cut, "flow_phys_lag48"] = 9e3
        small.loc[t - 168 * H1 >= cut, "flow_phys_lag168"] = 9e3
        small.loc[t >= start, ["flow_sched", "maxbex"]] = 9e3            # schedules of day D and later: auction outcomes
        small.loc[t - 24 * H1 >= start, "flow_sched_lag24"] = 9e3
        original = tables.edges
        tables.edges = lambda: small
        try:
            bad = G.edge_inputs(ZONES, hours)
        finally:
            tables.edges = original
        assert np.isfinite(clean).any() and np.array_equal(clean, bad, equal_nan=True), day


def test_shuffled_graph_gets_every_real_series_once() -> None:
    zones, hours = tables.zones(), _hours("2024-07-10")
    real, shuf = G.edge_inputs(zones, hours), G.edge_inputs(zones, hours, shuffled=True, seed=0)
    fingerprint = lambda x: sorted(np.round(np.nan_to_num(x, nan=-1.0).sum(axis=(0, 2)), 3).tolist())
    assert real.shape == shuf.shape and fingerprint(real) == fingerprint(shuf)
    assert not np.array_equal(real, shuf, equal_nan=True)


def test_link_features_move_only_their_own_hour() -> None:
    torch.manual_seed(0)
    cols = F.FEATURE_SETS["own"]
    known = [i for i, c in enumerate(cols) if c in F.KNOWN_AT_CUTOFF]
    B, Z, H, hour = 2, 4, S.H, 7
    zz = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    hist, xday = torch.randn(B, Z, 24, len(F.HISTORY)), torch.randn(B, Z, H, len(cols))
    edge_x, hidx = torch.randn(B * H, zz.shape[1], 6), torch.arange(B * H).reshape(B, H)
    for message in ("gat", "pair"):
        model = ZoneGAT(len(F.HISTORY), len(cols), mix_cols=known, edge_dim=6, message=message).eval()
        e2 = edge_x.clone()
        e2[hidx[0, hour]] += 3.0
        with torch.no_grad():
            d = (model(hist, xday, {"zz": zz, "edge_x": e2}, {"hidx": hidx}) - model(hist, xday, {"zz": zz, "edge_x": edge_x}, {"hidx": hidx})).abs()
        assert float(d[0, :, hour].max()) > 1e-4, message
        d[0, :, hour] = 0
        assert float(d.max()) < 1e-6, message


N_FLOW = 2 * len(COLS)                       # the capacity columns follow the lagged flows


def _with_edges(small: pd.DataFrame, hours: np.ndarray, capacity: str) -> np.ndarray:
    """edge_inputs computed from an altered copy of the edge table."""
    original = tables.edges
    tables.edges = lambda: small
    try:
        return G.edge_inputs(ZONES, hours, capacity=capacity)
    finally:
        tables.edges = original


def test_capacity_of_the_delivery_hour() -> None:
    hours = _hours("2024-07-10")
    x, ei = G.edge_inputs(ZONES, hours, capacity="day"), G.zone_graph(ZONES)
    assert x.shape == (len(hours), ei.shape[1], N_FLOW + 3)
    assert np.array_equal(x[..., :N_FLOW], G.edge_inputs(ZONES, hours), equal_nan=True)     # the flows are untouched
    e = _edges().set_index(["from_zone", "to_zone", "ts_utc"])
    for k in range(ei.shape[1]):
        a, b = ZONES[ei[0, k]], ZONES[ei[1, k]]
        for t in (0, 11, 23):
            ts = pd.Timestamp(hours[t], tz="UTC")
            want = np.log1p(np.array([e.loc[(a, b, ts), "maxbex"], e.loc[(b, a, ts), "maxbex"]], dtype="float32"))
            assert np.isfinite(want).all() and np.allclose(x[t, k, N_FLOW:N_FLOW + 2], want, atol=1e-5)
    assert (x[..., -1] == 1).all()
    before = G.edge_inputs(ZONES, _hours("2021-07-10"), capacity="day")                    # Core went live in June 2022
    assert np.isnan(before[..., N_FLOW:N_FLOW + 2]).all() and (before[..., -1] == 0).all()


def test_day_capacity_reads_nothing_else_of_the_delivery_day() -> None:
    for day in ("2024-10-27", "2025-01-15", "2025-03-30"):
        hours = _hours(day)
        clean = G.edge_inputs(ZONES, hours, capacity="day")
        small = _edges()
        t = pd.DatetimeIndex(small.ts_utc)
        cut = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=1) + pd.Timedelta(hours=S.CUTOFF_UTC)
        start, end = pd.Timestamp(hours[0], tz="UTC"), pd.Timestamp(hours[-1], tz="UTC")
        small.loc[t >= cut, "flow_phys"] = 9e3
        small.loc[t - 48 * H1 >= cut, "flow_phys_lag48"] = 9e3
        small.loc[t - 168 * H1 >= cut, "flow_phys_lag168"] = 9e3
        small.loc[t >= start, "flow_sched"] = 9e3                        # the auction's result for day D and later
        small.loc[t - 24 * H1 >= start, "flow_sched_lag24"] = 9e3
        small.loc[t > end, "maxbex"] = 9e3                               # capacities of later days
        assert np.array_equal(clean, _with_edges(small, hours, "day"), equal_nan=True), day
        small.loc[t >= start, "maxbex"] = 9e3                            # and the day's own capacity is what it reads
        assert not np.array_equal(clean, _with_edges(small, hours, "day"), equal_nan=True), day


def test_lagged_capacity_is_the_day_before() -> None:
    hours = _hours("2024-07-10")
    lag, day_before = G.edge_inputs(ZONES, hours, capacity="lag24"), G.edge_inputs(ZONES, hours - 24 * G.HOUR_NS, capacity="day")
    assert np.isfinite(lag[..., N_FLOW:]).all() and np.array_equal(lag[..., N_FLOW:], day_before[..., N_FLOW:])
    for day in ("2024-10-27", "2025-01-15", "2025-03-30"):               # 25-hour, ordinary and 23-hour day
        hours = _hours(day)
        clean = G.edge_inputs(ZONES, hours, capacity="lag24")
        small = _edges()
        small.loc[pd.DatetimeIndex(small.ts_utc) >= pd.Timestamp(hours[0], tz="UTC"), "maxbex"] = 9e3
        assert np.isfinite(clean[..., N_FLOW:]).all()
        assert np.array_equal(clean[..., N_FLOW:], _with_edges(small, hours, "lag24")[..., N_FLOW:]), day
    long_day = G.edge_inputs(ZONES, _hours("2024-10-27"), capacity="lag24")
    assert np.array_equal(long_day[24, :, N_FLOW:], long_day[23, :, N_FLOW:])   # the 25th hour repeats the 24th


def test_scrambled_capacity_keeps_values_and_flag() -> None:
    n = tables.nodes()
    hours = pd.DatetimeIndex(n[n.zone == "FR"].ts_utc).tz_convert("UTC").as_unit("ns").asi8
    real, scr = G.edge_inputs(ZONES, hours, capacity="day"), G.edge_inputs(ZONES, hours, capacity="scrambled", seed=0)
    assert np.array_equal(real[..., :N_FLOW], scr[..., :N_FLOW], equal_nan=True)            # flows untouched
    assert np.array_equal(real[..., -1], scr[..., -1]) and real[..., -1].any()              # same 0/1 column
    for j in (N_FLOW, N_FLOW + 1):
        assert np.array_equal(np.sort(real[..., j], axis=0), np.sort(scr[..., j], axis=0), equal_nan=True)   # same values per link
    has = real[..., -1] == 1
    assert (real[..., N_FLOW][has] != scr[..., N_FLOW][has]).mean() > 0.9                   # on other days
    again = G.edge_inputs(ZONES, hours, capacity="scrambled", seed=0)
    assert np.array_equal(scr, again, equal_nan=True)                                       # reproducible

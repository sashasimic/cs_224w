"""Constraints as model inputs in three forms (epgnn.data.constraints, config key `constraints` of gat).
Run from the repository root: python -m pytest tests/test_constraint_forms.py

  1. timing: a delivery hour reads the domain of an earlier local day, never its own; the scrambled control
     keeps the hour of day and only moves whole days
  2. links: the numbers of a link are those of the exchange across it, by hand on a small table
  3. meta: the folded two-hop strength is the sum over shared constraints, symmetric, and the fixed weights
     into a zone add up to one
  4. nodes: the store returns each hour's constraints, padded with zeros
  5. model: every form runs, has finite gradients, sends nothing where there is no domain, and the
     constraints of one hour change the forecast of that hour only
"""
import numpy as np
import pandas as pd
import pytest
import torch

from epgnn.data import constraints as C
from epgnn.data import graph as G
from epgnn.models import gat

H = C.HOUR_NS


def _hours(first: str, n: int) -> np.ndarray:
    return (np.datetime64(first, "h") + np.arange(n)).astype("datetime64[ns]").astype("int64")


def _local_day(h: np.ndarray) -> np.ndarray:
    return pd.DatetimeIndex(h, tz="UTC").tz_convert("Europe/Brussels").normalize().asi8


def test_a_delivery_hour_never_reads_its_own_days_domain() -> None:
    hours = _hours("2025-01-01T00", 24 * 365)                       # both clock changes of 2025
    src = C.source_hours(hours)
    assert (_local_day(src) < _local_day(hours)).all()               # an earlier local day, for every hour
    lag = (hours - src) // H
    assert set(lag.tolist()) == {24, 25} and (lag == 25).sum() == 1  # only the last hour of the 25-hour day
    assert pd.Timestamp(hours[lag == 25][0], tz="UTC") == pd.Timestamp("2025-10-26T22:00Z")
    with pytest.raises(ValueError):
        C.source_hours(hours, lag_hours=0)


def test_scrambled_control_moves_whole_days_and_keeps_the_hour() -> None:
    domain = _hours("2025-01-01T00", 24 * 40)
    hours = _hours("2025-01-11T00", 24 * 20)
    real, ctl = C.source_hours(hours), C.source_hours(hours, scramble_seed=0, domain_hours=domain)
    assert ((real % (24 * H)) == (ctl % (24 * H))).all()             # same hour of day
    assert (real != ctl).mean() > 0.8 and np.isin(ctl, domain).all()  # other days, still days of the domain
    moved = dict(zip((real // (24 * H)).tolist(), (ctl // (24 * H)).tolist()))
    assert len(set(moved.values())) == len(moved)                    # a permutation of days
    assert (ctl == C.source_hours(hours, scramble_seed=0, domain_hours=domain)).all()


ZONES = ["AT", "CZ", "DE_LU", "IT_NORD"]                             # three Core zones and one outside


def _table() -> dict:
    """Two domain hours. Hour 1: three constraints; hour 2: one. Hub PTDFs only for AT, CZ, DE_LU (others 0)."""
    t1, t2 = pd.Timestamp("2025-03-01T10:00Z"), pd.Timestamp("2025-03-01T11:00Z")
    rows = [  # ts, ram_fmax, ram (MW), AT, CZ, DE_LU
        (t1, 0.20, 100.0, 0.30, 0.10, 0.00),
        (t1, 0.50, 400.0, 0.02, 0.22, 0.10),
        (t1, 1.50, 900.0, 0.40, 0.00, 0.35),
        (t2, 0.80, 300.0, 0.25, 0.05, 0.05)]
    df = pd.DataFrame(rows, columns=["ts_utc", "ram_fmax", "ram", "ptdf_AT", "ptdf_CZ", "ptdf_DE_LU"])
    for z in C.CORE:
        if f"ptdf_{z}" not in df:
            df[f"ptdf_{z}"] = 0.0
    df["fmax"] = df.ram / df.ram_fmax
    for c in ("frm", "f0core", "fltn", "amr", "min_ram_factor", "ram_grid_fmax", "amr_fmax"):
        df[c] = 0.1
    return C._arrays(df)


DELIVERY = (np.array(["2025-03-02T10", "2025-03-02T11", "2025-03-02T12"], dtype="datetime64[h]")).astype("datetime64[ns]").astype("int64")


def test_link_numbers_are_those_of_the_exchange_across_the_link() -> None:
    t = _table()
    f = C.link_features(ZONES, DELIVERY, t=t)
    ei = G.zone_graph(ZONES)
    edge = {(ZONES[a], ZONES[b]): k for k, (a, b) in enumerate(ei.T.tolist())}
    assert f.shape == (3, ei.shape[1], 9)
    at_cz = f[0, edge[("AT", "CZ")]]                                 # d = PTDF_AT - PTDF_CZ = 0.20, -0.20, 0.40
    assert np.isclose(np.expm1(at_cz[0]), 2)                         # constraints 1 and 3 are loaded
    assert np.isclose(at_cz[1], 0.20)                                # the smaller RAM/Fmax of the two
    assert np.isclose(at_cz[2], 0.20 * 0.8 / 0.60)                   # scarcity 0.8 and 0 (RAM/Fmax 1.5), weights 0.2 and 0.4
    assert np.isclose(np.expm1(at_cz[3]), min(100 / 0.20, 900 / 0.40), rtol=1e-4)
    assert np.isclose(np.expm1(at_cz[4]), 1) and np.isclose(at_cz[5], 0.50)   # the other way only constraint 2 is loaded
    assert at_cz[8] == 1.0
    assert np.allclose(f[0, edge[("CZ", "AT")], :4], at_cz[4:8]) and np.allclose(f[0, edge[("CZ", "AT")], 4:8], at_cz[:4])
    out = f[0, edge[("AT", "IT_NORD")]]                              # a link that leaves Core has no numbers
    assert np.isnan(out[:8]).all() and out[8] == 0.0
    assert np.isnan(f[2, :, :8]).all() and (f[2, :, 8] == 0).all()   # no domain 24 h before the third hour
    assert np.isclose(np.expm1(f[1, edge[("AT", "CZ")], 0]), 1)      # the second hour reads the second domain hour


def test_meta_links_fold_the_two_hops_into_one() -> None:
    t = _table()
    feats, w = C.meta_features(ZONES, DELIVERY, t=t)
    ei = C.meta_graph(ZONES)
    assert ei.shape == (2, 6) and set(ei.ravel().tolist()) == {0, 1, 2}        # all ordered pairs of the three Core zones
    edge = {(ZONES[a], ZONES[b]): k for k, (a, b) in enumerate(ei.T.tolist())}
    rows = slice(t["start"][0], t["start"][1])
    p, s = t["rest"][rows].astype(np.float64), t["scarcity"][rows].astype(np.float64)
    ia, ic = C.CORE.index("AT"), C.CORE.index("CZ")
    k = edge[("AT", "CZ")]
    assert np.isclose(feats[0, k, 0], (s * p[:, ia] * p[:, ic]).sum(), atol=1e-6)
    assert np.isclose(feats[0, k, 1], (s * np.abs(p[:, ia] * p[:, ic])).sum(), atol=1e-6)
    both = (np.abs(p[:, ia]) >= C.PTDF_MIN) & (np.abs(p[:, ic]) >= C.PTDF_MIN)
    assert np.isclose(np.expm1(feats[0, k, 2]), both.sum()) and feats[0, k, 4] == 1.0
    assert np.allclose(feats[0, k], feats[0, edge[("CZ", "AT")]], equal_nan=True)     # symmetric
    into = np.zeros(len(ZONES))
    np.add.at(into, ei[1], w[0].sum(1))
    assert np.allclose(into[:3], 1.0, atol=1e-5) and into[3] == 0                       # weights into a Core zone add up to one
    assert (w[0] >= 0).all() and ((w[0] > 0).sum(1) <= 1).all()                         # a link is positive or negative, not both
    assert (feats[2, :, 4] == 0).all() and np.isnan(feats[2, :, :4]).all() and (w[2] == 0).all()   # no domain


def test_node_store_returns_each_hours_constraints() -> None:
    t = _table()
    st = C.node_store(ZONES, DELIVERY, t=t)
    assert st["row"].tolist() == [0, 1, -1] and st["n"].tolist() == [3, 1]
    assert st["x"].shape == (2, 3, len(C.NODE_FEATURES)) and st["p"].shape == (2, 3, 3)
    assert st["core"].tolist() == [0, 1, 2]                                             # AT, CZ, DE_LU in ZONES
    keep = [C.CORE.index(z) for z in ("AT", "CZ", "DE_LU")]
    assert np.allclose(st["p"][0].astype(np.float32), t["rest"][:3][:, keep], atol=2e-3)
    assert (st["x"][1, 1:] == 0).all() and (st["p"][1, 1:] == 0).all()                  # padding
    assert np.isclose(float(st["x"][0, 0, 0]), 0.20, atol=1e-3)                         # RAM/Fmax of the first constraint


# ---- the model -------------------------------------------------------------------------------------------

B, Z, HS, W = 2, 5, 3, 4                                             # zones 0-2 "Core", 3-4 outside
N_HOURS = B * HS + 1                                                 # the last hour has no domain


def _inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict, dict]:
    g = torch.Generator().manual_seed(seed)
    hist, xday = torch.randn(B, Z, W, 2, generator=g), torch.randn(B, Z, HS, 3, generator=g)
    zz = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]])
    hidx = torch.arange(B * HS).reshape(B, HS)
    hidx[1, 2] = N_HOURS - 1                                         # one snapshot without a domain
    meta_ei = torch.tensor([[a, b] for a in range(3) for b in range(3) if a != b]).T
    has = torch.ones(N_HOURS, dtype=torch.bool)
    has[-1] = False
    w = torch.rand(N_HOURS, meta_ei.shape[1], 2, generator=g) * has[:, None, None]
    n = torch.tensor([4, 2, 3, 4, 1, 2])
    c_row = torch.cat([torch.arange(B * HS), torch.tensor([-1])])
    c_p = torch.randn(B * HS, 4, 3, generator=g) * 0.3
    c_x = torch.randn(B * HS, 4, 8, generator=g)
    for r in range(B * HS):
        c_p[r, n[r]:], c_x[r, n[r]:] = 0, 0
    extra = {"zz": zz, "edge_x": torch.randn(N_HOURS, zz.shape[1], 9, generator=g),
             "meta_ei": meta_ei, "meta_has": has, "meta_x": torch.randn(N_HOURS, meta_ei.shape[1], 5, generator=g), "meta_w": w,
             "c_row": c_row, "c_x": c_x.half(), "c_p": c_p.half(), "c_n": n, "c_core": torch.tensor([0, 1, 2])}
    return hist, xday, extra, {"hidx": hidx}


NODES = {"c_dim": 8, "c_hidden": 16, "c_heads": 4, "ptdf_min": 0.05}
FORMS = {"links_att": {"edge_dim": 9, "message": "gat"}, "links_pair": {"edge_dim": 9, "message": "pair"},
         "meta_att": {"meta": "att", "meta_dim": 5}, "meta_pair": {"meta": "pair", "meta_dim": 5},
         "meta_weight": {"meta": "weight", "meta_dim": 5}, "nodes": {"nodes": NODES}}


def _model(form: str, seed: int = 0) -> gat.ZoneGAT:
    torch.manual_seed(seed)
    return gat.ZoneGAT(n_hist=2, n_day=3, hidden=16, heads=4, layers=2, mlp_hidden=16, dropout=0.0, mix_cols=[0, 1, 2],
                       n_zones=Z, **FORMS[form]).eval()


@pytest.mark.parametrize("form", list(FORMS))
def test_every_form_runs_with_finite_gradients(form: str) -> None:
    hist, xday, extra, batch = _inputs()
    model = _model(form).train()
    out = model(hist, xday, extra, batch)
    assert out.shape == (B, Z, HS) and torch.isfinite(out).all()
    out.abs().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)                        # also with a snapshot that has no domain


@pytest.mark.parametrize("form", ["meta_att", "meta_pair", "meta_weight", "nodes"])
def test_no_domain_and_non_core_zones_get_no_constraint_message(form: str) -> None:
    hist, xday, extra, batch = _inputs()
    model = _model(form)
    with torch.no_grad():
        full = model(hist, xday, extra, batch)
        for blk in model.layers:                                     # the same weights without the constraint part
            blk.meta, blk.cround = None, None
        model.meta, model.nodes = "none", None
        bare = model(hist, xday, extra, batch)
    assert torch.allclose(full[1, :, 2], bare[1, :, 2], atol=1e-6)   # the snapshot without a domain: nothing added
    assert not torch.allclose(full[0, :3, 0], bare[0, :3, 0], atol=1e-5)               # a Core zone with a domain: changed


@pytest.mark.parametrize("form", ["links_att", "meta_att", "meta_weight", "nodes"])
def test_the_constraints_of_one_hour_change_that_hour_only(form: str) -> None:
    hist, xday, extra, batch = _inputs()
    model = _model(form)
    other = dict(extra)
    for key in ("edge_x", "meta_x", "meta_w", "c_x", "c_p"):         # new constraint data for the hour of snapshot (0, 1)
        v = extra[key].clone()
        v[1] = torch.rand_like(v[1].float()).to(v.dtype) * (v[1] != 0)
        other[key] = v
    with torch.no_grad():
        a, b = model(hist, xday, extra, batch), model(hist, xday, other, batch)
    changed = (a - b).abs().amax(dim=1) > 1e-6                       # (B, H): any zone changed
    assert changed[0, 1] and changed.sum() == 1


def test_constraint_config() -> None:
    assert gat.constraint_config({}) is None
    c = gat.constraint_config({"constraints": {"form": "meta", "message": "weight"}})
    assert c["lag_hours"] == 24 and c["control"] == "none" and c["c_hidden"] == 32
    for bad in ({"form": "edges"}, {"form": "links", "message": "weight"}, {"form": "nodes", "control": "shuffled"}, {"form": "meta", "depth": 2}):
        with pytest.raises(ValueError):
            gat.constraint_config({"constraints": bad})

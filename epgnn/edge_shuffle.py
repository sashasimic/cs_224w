"""Edge-shuffle test at evaluation time: how much does a trained GAT rely on *which* zones are linked?

    PYTHONPATH=. python -m epgnn.edge_shuffle c3s_gat_interconnects_curves_rolling            # 20 draws per shuffle
    PYTHONPATH=. python -m epgnn.edge_shuffle c3s_gat_interconnects_curves_rolling{,_s1,_s2} --draws 10
    PYTHONPATH=. python -m epgnn.edge_shuffle c3s_gat_full_curves_rolling --kinds none

The weights of the fit-once model (runs/<run>/model.pt, the one behind pred_<split>_static.npy) are loaded
unchanged into the same architecture with a different edge set, and val/test are scored again:
  true      the edges the model was trained on (reproduces info.static_metrics: a sanity check)
  rewired   degree-preserving rewiring of the true links: each zone keeps its number of neighbours,
            but they are the wrong zones (only ~10 % of links survive)
  random    the same number of links placed uniformly at random: degrees change too
  none      no edges: each zone attends only to itself (the trained self-loop path alone)
GATv2 weights do not depend on the edge set, so every variant is a valid forward pass. The positional
encoding stays the one the model was trained with (part of each zone's identity); the retraining test
(configs/experiments/c5s_*shuffled*) also rebuilds it from the shuffled graph.

Reading it: MAE(rewired) - MAE(true) is how much the model uses the specific neighbours it was given.
If it is ~0 the attention is not carrying neighbour information that the true map provides. Compare
none vs rewired to see whether wrong neighbours are worse than no neighbours.

Writes results/edge_shuffle_<run>.json (every draw) and prints a summary.
"""
import argparse
import json
import time

import numpy as np
import torch

from epgnn import metrics
from epgnn import train as T
from epgnn.data import samples as S
from epgnn.models import gat_scope as GS
from epgnn.models import persistence
from epgnn.paths import ROOT
from epgnn.pipeline import graphs

KINDS = ("rewired", "random", "none")


def load(run: str):
    r = json.loads((ROOT / "results" / f"{run}.json").read_text())
    cfg = r["config"]
    zt, data, hist_cols, day_cols = GS.prepare(cfg, cfg["fit_splits"])
    state = torch.load(ROOT / "runs" / run / "model.pt", map_location="cpu")
    return cfg, zt, data, hist_cols, day_cols, state, r["info"].get("static_metrics", {})


def evaluate(cfg, zt, data, hist_cols, day_cols, state, edges, splits=("val", "test")) -> dict:
    zones = zt.zones
    pe = state["pe"].numpy() if "pe" in state else None
    m = GS.ScopeGAT(len(hist_cols), len(day_cols), edges, len(zones), pe, hidden=cfg.get("hidden", 64),
                    heads=cfg.get("heads", 4), layers=cfg.get("layers", 2), ffn=cfg.get("ffn", 128),
                    mlp_hidden=cfg.get("mlp_hidden", 128), dropout=cfg.get("dropout", 0.1), checkpoint_scores=False)
    m.load_state_dict(state)
    m.eval()
    extra = {"spread_pairs": torch.as_tensor(graphs.spread_pairs(zones))}
    window, bd = cfg.get("history_window", 168), cfg.get("batch_days", 16)
    out = {}
    for sp in splits:
        p = GS.predict_prices(m, data, zt, zt.day_indices(sp), bd, window, extra, cfg.get("device"))
        yhat = p.reshape(-1, p.shape[-1]).astype("float32")
        s = S.build(sp, cfg.get("zones"))
        sc = metrics.score(s, yhat, persistence.predict(s))
        out[sp] = {k: sc[k]["mae"] for k in sc} | {"spread_mae": sc["all"]["spread_mae"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS)
    ap.add_argument("--draws", type=int, default=20)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    for run in args.runs:
        t0 = time.time()
        cfg, zt, data, hc, dc, state, static = load(run)
        true_edges = graphs.edges_for(cfg.get("graph", "interconnects"), zt.zones)
        rows = [{"kind": "true", "draw": 0, **evaluate(cfg, zt, data, hc, dc, state, true_edges)}]
        ref = static.get("test", {}).get("all", {}).get("mae")
        print(f"{run}: true test MAE {rows[0]['test']['all']:.3f} (run reported {ref:.3f})" if ref else
              f"{run}: true test MAE {rows[0]['test']['all']:.3f}", flush=True)
        for kind in args.kinds:
            n = 1 if kind == "none" else args.draws
            for d in range(n):
                e = graphs.shuffled(true_edges, len(zt.zones), kind, seed=d)
                rows.append({"kind": kind, "draw": d, **evaluate(cfg, zt, data, hc, dc, state, e)})
            t = np.array([r["test"]["all"] for r in rows if r["kind"] == kind])
            print(f"  {kind:8s} test MAE {t.mean():.3f} (min {t.min():.3f}, max {t.max():.3f}, n={n})  "
                  f"delta vs true {t.mean() - rows[0]['test']['all']:+.3f}  [{time.time() - t0:.0f}s]", flush=True)
        (ROOT / "results" / f"edge_shuffle_{run}.json").write_text(json.dumps(
            {"run": run, "weights": "model.pt (fit once)", "pe": "as trained", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()

"""Checkpoint 3: ZoneGAT, a GRU + GATv2 over the zone graph. The project's best model is one configuration of it
(configs/experiments/zonegat_seed0_fit.yaml, fine-tuned monthly in zonegat_seed0_finetuned.yaml).

One graph per delivery hour:
  zone nodes     h_v = GRU(168-hour history) joined with the hour's day-D inputs x_t (the gru_mlp encoder)
  interconnects  zone <-> zone over the physical interconnector list (epgnn.data.graph.zone_graph)
`layers` (2) pre-norm residual blocks, each LayerNorm -> GATv2 -> skip, then LayerNorm -> feed-forward -> skip
(Block); a final LayerNorm, then the gru_mlp head -> residual price target (epgnn.data.scaling), masked L1
+ spread loss (epgnn.training.loss). Same data preparation as gru_mlp (epgnn.data.tensors), so the two
differ only in the graph. The graph and its controls:

  graph: interconnects   checkpoint 3   GRU + GATv2 on the zone graph
  graph: shuffled        control: links rewired at random, every zone keeps its number of links
  graph: self            control: every zone attends only to itself. Same layers and weights as the real
                         graph, so (interconnects - self) is the value of the connections alone
  graph: none            the GATv2 layers removed: feed-forward blocks only (fewer parameters)

Cross-hour layer (hour_mixer: bigru, off by default). Without it the 25 hours of day D never exchange
information: each hour sees the week summary and its own inputs. With it, a bidirectional GRU runs over each
zone's 25 delivery hours before the graph blocks and its output is added to every hour's state (skip), so an
hour also knows yesterday's whole price curve and tomorrow's whole load-forecast curve. It reads the week
summary and only the columns in epgnn.data.features.KNOWN_AT_CUTOFF, never the lag-24 weather, so nothing
that is observed after the cutoff can travel from one hour to another (tests/test_no_peek.py). With
mixer_inputs: all it also reads the engineered columns of the feature set (features.ENGINEERED_AT_CUTOFF:
cutoff-safe weather, yesterday's price statistics, load-forecast shape, JAO exposure of D-1, wind and solar
forecasts of D-1, the morning weather forecast), which are known at the cutoff too
(tests/test_engineered_inputs.py, tests/test_weather_inputs.py).

Monthly fine-tuning (rolling, off by default; epgnn.training.rolling): after the fit, the eval splits are
forecast one calendar month at a time and the model is trained a little further before each month on the days
just before it. The forecasts returned are then the rolling ones; those of the initial fit are saved as
runs/<name>/pred_<split>_static.npy and scored in info["static_metrics"].
  init_from: <run>    skip the fit and start from runs/<run>/model.pt, the best-validation weights of an
                      earlier run with the same model settings and fit splits (the input scaling is
                      recomputed from the fit splits, as in that run)

Config keys: as gru_mlp plus graph ("interconnects"), graph_seed (seed of the shuffled graph; the model seed by
default), heads (4), layers (2), ffn_mult (2), hour_mixer ("none"), mixer_inputs ("known"), rolling (off),
init_from. A longer history is just history_window (168 by default): the window still ends at the cutoff and
only reaches further back.
"""
import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from epgnn.data import features as F
from epgnn.data import graph as G
from epgnn.data import tables
from epgnn.data import tensors as TS
from epgnn.evaluation import metrics
from epgnn import prepare as P
from epgnn.models.encoders import HistoryGRU
from epgnn.training import loop as T
from epgnn.training import rolling as R

GRAPHS = ("interconnects", "shuffled", "self", "none")


class Block(nn.Module):
    """One message-passing block, pre-norm residual (the lecture-7 layer recipe of normalisation, dropout,
    activation and skip connections, in the Transformer / GraphGPS order so the residual stream itself is
    never normalised and gradients reach the GRU unchanged):

      u <- u + Drop(GATv2(LN(u)))      messages from interconnected zones, with the zone's own self-loop
      u <- u + Drop(FFN(LN(u)))        per-node feed-forward, 64 -> 128 -> 64 with ELU

    LayerNorm, not BatchNorm: batches mix eras and zones, and LayerNorm keeps no running statistics that
    could differ between training and evaluation. With use_zz=False the message step is skipped.
    """

    def __init__(self, hidden: int, heads: int, dropout: float, use_zz: bool, ffn_mult: int = 2) -> None:
        super().__init__()
        self.ln_u = nn.LayerNorm(hidden)
        self.zz: nn.Module | None = None
        if use_zz:
            self.zz = GATv2Conv(hidden, hidden // heads, heads=heads, dropout=dropout, add_self_loops=True)
        self.ln_ffn = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, ffn_mult * hidden), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_mult * hidden, hidden))
        self.drop = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor, edge_index: torch.Tensor | None) -> torch.Tensor:
        """u: (nodes, hidden) for all (day, hour, zone) nodes of a batch; edge_index: (2, E) over those nodes."""
        if self.zz is not None:
            u = u + self.drop(self.zz(self.ln_u(u), edge_index))
        return u + self.drop(self.ffn(self.ln_ffn(u)))


class ZoneGAT(nn.Module):
    """GRU history encoder -> optional cross-hour bi-GRU -> `layers` GATv2 blocks over each hour's zone graph
    -> shared MLP head. Input and output shapes follow epgnn.training.loop: (B, Z, ...) -> (B, Z, H)."""

    def __init__(self, n_hist: int, n_day: int, hidden: int = 64, heads: int = 4, layers: int = 2,
                 mlp_hidden: int = 128, dropout: float = 0.1, use_zz: bool = True, ffn_mult: int = 2,
                 mix_cols: list[int] | None = None) -> None:
        super().__init__()
        self.enc = HistoryGRU(n_hist, hidden)
        self.inp = nn.Linear(hidden + n_day, hidden)                 # embedding into the residual stream
        self.mix_cols = list(mix_cols or [])                         # day-D columns the cross-hour layer may read
        if self.mix_cols:
            self.mix_in = nn.Linear(hidden + len(self.mix_cols), hidden)
            self.mix = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(Block(hidden, heads, dropout, use_zz, ffn_mult) for _ in range(layers))
        self.ln_out = nn.LayerNorm(hidden)                           # pre-norm stacks end with a norm
        self.head = nn.Sequential(nn.Linear(hidden, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),   # one head shared by all zones
                                  nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, 1))

    def forward(self, hist: torch.Tensor, xday: torch.Tensor, extra: dict) -> torch.Tensor:
        """hist (B, Z, W, n_hist), xday (B, Z, H, n_day); extra["zz"] is the zone graph (2, E) over zone indices,
        absent for graph: none. Returns the residual target (B, Z, H)."""
        B, Z, H, _ = xday.shape
        h = self.enc(hist.reshape(B * Z, *hist.shape[2:])).reshape(B, Z, 1, -1).expand(-1, -1, H, -1)
        u = self.inp(torch.cat([h, xday], dim=-1))                                    # (B, Z, H, hidden)
        if self.mix_cols:
            # Cross-hour layer: per zone, a GRU walks forwards and backwards over the H delivery hours. Slots
            # that do not exist (23/24-hour days) sit at the end with all-zero inputs; they only change the
            # backward start state, which then depends on the day's length (calendar, not future data).
            seq = torch.cat([h, xday[..., self.mix_cols]], dim=-1).reshape(B * Z, H, -1)
            mixed, _ = self.mix(self.mix_in(seq))                                     # (B*Z, H, hidden)
            u = u + self.drop(mixed.reshape(B, Z, H, -1))
        u = u.permute(0, 2, 1, 3).reshape(B * H * Z, -1)                               # snapshot-major nodes
        edge_index = None
        zz = extra.get("zz")
        if zz is not None:              # the zone graph copied once per (day, hour) snapshot, as one disjoint union
            offs = torch.arange(B * H, device=xday.device) * Z
            edge_index = (zz[:, None, :] + offs[None, :, None]).reshape(2, zz.shape[1] * B * H)
        for layer in self.layers:
            u = layer(u, edge_index)
        out = self.head(self.ln_out(u))
        return out.reshape(B, H, Z).permute(0, 2, 1)


def _graph(cfg: dict, zones: list[str]) -> tuple[torch.Tensor | None, dict]:
    """The zone graph of config key graph, as an edge_index over zone positions, and what to record about it."""
    graph = cfg.get("graph", "interconnects")
    if graph not in GRAPHS:
        raise ValueError(f"unknown graph {graph!r}")
    if graph == "none":
        return None, {}
    if graph == "self":
        return torch.zeros((2, 0), dtype=torch.long), {}             # no links; GATv2 adds each zone's self-loop
    real = G.zone_graph(zones)
    ei = G.zone_graph(zones, shuffled=True, seed=cfg.get("graph_seed", cfg.get("seed", 0))) if graph == "shuffled" else real
    kept = len(set(map(tuple, ei.T.tolist())) & set(map(tuple, real.T.tolist())))
    return torch.as_tensor(ei), {"links": int(ei.shape[1]), "links_shared_with_real_graph": kept}


def _mixer_columns(cfg: dict, xday_cols: list[str]) -> list[int]:
    """Positions of the day-D columns the cross-hour layer may read; [] when the layer is off."""
    mixer = cfg.get("hour_mixer", "none")
    if mixer == "none":
        return []
    if mixer != "bigru":
        raise ValueError(f"unknown hour_mixer {mixer!r}")
    mixer_inputs = cfg.get("mixer_inputs", "known")
    if mixer_inputs not in ("known", "all"):
        raise ValueError(f"unknown mixer_inputs {mixer_inputs!r}")
    readable = F.KNOWN_AT_CUTOFF + (F.ENGINEERED_AT_CUTOFF if mixer_inputs == "all" else [])
    return [i for i, c in enumerate(xday_cols) if c in readable]


# ---- step 2 (epgnn.prepare): what the model reads, per split, and the input scaling ----
PREPARE_FAMILY = "torch"
PREPARE_KEYS = ("feature_set", "history_window")


def prepare(cfg: dict, s) -> dict[str, np.ndarray]:
    return TS.arrays(s, cfg)


def prepare_scaling(fit_parts: list[dict]) -> dict[str, np.ndarray]:
    return TS.fit_scaling(fit_parts)


# ---- step 3 (epgnn.run): fit (or load weights), forecast, and fine-tune every month if the config says so ----
def run(cfg: dict, data: dict) -> dict[str, np.ndarray]:
    torch.manual_seed(cfg.get("seed", 0))
    zones = cfg.get("zones") or tables.zones()
    fit_splits, eval_splits = cfg["fit_splits"], cfg["eval_splits"]
    parts = data["splits"]

    tens = {sp: TS.to_tensors(a, data["scaling"], zones) for sp, a in parts.items()}
    for a in parts.values():                                       # the unscaled copies are not needed any more
        a.pop("hist", None)
        a.pop("xday", None)
    train_t = {k: torch.cat([tens[sp][k] for sp in fit_splits]) for k in tens[fit_splits[0]]}

    extra: dict = {"spread_pairs": TS.spread_pairs(zones)}
    zz, graph_info = _graph(cfg, zones)
    if zz is not None:
        extra["zz"] = zz
    mix_cols = _mixer_columns(cfg, [str(c) for c in parts[fit_splits[0]]["xday_cols"]])

    graph = cfg.get("graph", "interconnects")
    model = ZoneGAT(n_hist=train_t["hist"].shape[-1], n_day=train_t["xday"].shape[-1], hidden=cfg.get("hidden", 64),
                    heads=cfg.get("heads", 4), layers=cfg.get("layers", 2), mlp_hidden=cfg.get("mlp_hidden", 128),
                    dropout=cfg.get("dropout", 0.1), use_zz=graph != "none", ffn_mult=cfg.get("ffn_mult", 2),
                    mix_cols=mix_cols)
    bd = cfg.get("batch_days", 16)
    train_b = T.DayBatches(train_t, bd, shuffle=True, seed=cfg.get("seed", 0))
    val_b = T.DayBatches(tens["val"], bd, shuffle=False) if "val" in tens else None
    init_from = cfg.get("init_from")
    if init_from:                       # the best-validation weights of an earlier run instead of a new fit
        model.load_state_dict(torch.load(T.run_dir(init_from) / "model.pt", map_location="cpu"))
        info = {"epochs": 0, "init_from": init_from}
        print(f"  weights of runs/{init_from}/model.pt, no fit", flush=True)
    else:
        info = T.fit(model, train_b, val_b, cfg, extra, T.run_dir(cfg.get("name", "gat")))
    info.update(n_params=sum(p.numel() for p in model.parameters()), graph=graph, **graph_info,
                hour_mixer=cfg.get("hour_mixer", "none"), history_window=cfg.get("history_window", 168),
                feature_set=cfg.get("feature_set", "own"), mixer_inputs=cfg.get("mixer_inputs", "known"),
                mixer_columns=len(mix_cols), heads=cfg.get("heads", 4), layers=cfg.get("layers", 2))
    run.info = info  # type: ignore[attr-defined]

    out = {sp: TS.to_prices(T.predict(model, T.DayBatches(tens[sp], bd, shuffle=False), extra, cfg.get("device")), parts[sp])
           for sp in eval_splits}
    if init_from:                       # the loaded model must forecast what the run it comes from forecast
        info["init_check"] = {}
        for sp, yhat in out.items():
            f = T.run_dir(init_from) / f"pred_{sp}.npy"
            if f.exists():
                m = parts[sp]["mask"]
                info["init_check"][sp] = float(np.abs(np.load(f)[m] - yhat[m]).max())
                print(f"  {sp}: largest difference from the forecasts of {init_from}: {info['init_check'][sp]:.4f} EUR/MWh", flush=True)
    roll_cfg = R.config(cfg)
    if roll_cfg is not None:
        out = _rolled(model, cfg, roll_cfg, fit_splits, eval_splits, parts, tens, out, extra, bd, info)
    return out


def _rolled(model: nn.Module, cfg: dict, r: dict, fit_splits: list[str], eval_splits: list[str], parts: dict[str, dict],
            tens: dict[str, dict], static: dict[str, np.ndarray], extra: dict, bd: int, info: dict) -> dict[str, np.ndarray]:
    """Monthly fine-tuning over the eval splits (epgnn.training.rolling). Returns the rolling forecasts per split;
    the forecasts of the initial fit are saved as pred_<split>_static.npy and scored in info["static_metrics"]."""
    def split_days(sp: str) -> list[str]:          # the day order of the split's day-major tensors
        day = parts[sp]["day"]
        return [str(d) for d in day[:len(day) // tens[sp]["hist"].shape[1]]]
    order = sorted(dict.fromkeys(fit_splits + eval_splits), key=lambda sp: split_days(sp)[0])
    days = [d for sp in order for d in split_days(sp)]
    if any(a >= b for a, b in zip(days, days[1:])):
        raise ValueError("rolling needs fit and eval splits that do not overlap")
    pos = {d: i for i, d in enumerate(days)}
    where = {sp: np.array([pos[d] for d in split_days(sp)]) for sp in order}
    last_fit = max(int(where[sp].max()) for sp in fit_splits)
    eval_idx = np.concatenate([where[sp] for sp in eval_splits])
    if eval_idx.min() <= last_fit:
        raise ValueError("rolling needs eval splits that start after the last fit day")
    all_t = {k: torch.cat([tens[sp][k] for sp in order]) for k in tens[order[0]]}
    pred, log = R.roll(model, all_t, days, eval_idx, last_fit, r, cfg, extra, bd)
    out = {sp: TS.to_prices(pred[where[sp]], parts[sp]) for sp in eval_splits}
    info["rolling"] = {**r, "months": log}
    info["static_metrics"] = {}
    rdir = T.run_dir(cfg.get("name", "gat"))
    rdir.mkdir(parents=True, exist_ok=True)
    for sp, yhat in static.items():
        np.save(rdir / f"pred_{sp}_static.npy", yhat)
        info["static_metrics"][sp] = metrics.score(P.samples(parts[sp]), yhat, parts[sp]["lag168"])
        print(f"  static {sp}: mae={info['static_metrics'][sp]['all']['mae']:.2f}", flush=True)
    torch.save(model.state_dict(), rdir / "model_rolled.pt")
    return out

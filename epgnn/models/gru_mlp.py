"""Checkpoint 2.5: GRU + MLP per zone, no graph.

The neural counterpart of the XGBoost baseline, and the no-graph case of checkpoint 3: the same history
encoder and head as the GNN, with no message passing between zones. Comparing 3 with this isolates
what the graph adds; comparing this with 1b/2 shows what the sequence model adds over trees.

Per sample (zone, delivery day D):
  history  the 168 hours up to the cutoff (D-1 10:00 UTC) of HISTORY columns -> HistoryGRU -> h (hidden,)
  day-D    for each hour slot t of D, the gate-closure inputs x_t (feature set, e.g. "own")
  output   for each slot t: MLP([h, x_t]) -> residual target r_t = asinh(price_t) - asinh(base_t),
           base_t = price one week earlier (falls back to one day earlier, then 0, when missing)
Prices are recovered as sinh(r_t + asinh(base_t)) * 50. Loss: masked L1 + spread term (epgnn.training.loss).

Data is prepared as day batches (B days x all zones) by epgnn.data.tensors, the same preparation as gat.
Inputs are z-scored with statistics from the fit splits; NaN (missing value or non-existent slot) becomes 0
after scaling.

Config keys: feature_set ("own"), history_window (168), hidden (64), mlp_hidden (128), dropout (0.1),
fit_splits, eval_splits, epochs, lr, patience, batch_days (16), spread_weight, seed, zones.
"""
import numpy as np
import torch
from torch import nn

from epgnn.data import tables
from epgnn.data import tensors as TS
from epgnn.models.encoders import HistoryGRU
from epgnn.training import loop as T


class GRUMLP(nn.Module):
    """HistoryGRU per zone, then for every hour slot an MLP over [history summary, that hour's day-D inputs]."""

    def __init__(self, n_hist: int, n_day: int, hidden: int = 64, mlp_hidden: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.enc = HistoryGRU(n_hist, hidden)
        self.head = nn.Sequential(nn.Linear(hidden + n_day, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(mlp_hidden, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, 1))

    def encode(self, hist: torch.Tensor) -> torch.Tensor:
        """(B, Z, W, n_hist) -> (B, Z, hidden)"""
        b, z, w, f = hist.shape
        return self.enc(hist.reshape(b * z, w, f)).reshape(b, z, -1)

    def forward(self, hist: torch.Tensor, xday: torch.Tensor, extra: dict) -> torch.Tensor:
        h = self.encode(hist)                                                   # (B, Z, hidden)
        hh = h.unsqueeze(2).expand(-1, -1, xday.shape[2], -1)                   # (B, Z, H, hidden)
        return self.head(torch.cat([hh, xday], dim=-1)).squeeze(-1)             # (B, Z, H)


def run(cfg: dict, fit_splits: list[str], eval_splits: list[str]) -> dict[str, np.ndarray]:
    torch.manual_seed(cfg.get("seed", 0))
    zones = cfg.get("zones") or tables.zones()
    extra = {"spread_pairs": TS.spread_pairs(zones)}

    # training data: fit splits concatenated along the day axis; scalers fitted on them only
    fit_raw = [TS.raw(sp, cfg, zones) for sp in fit_splits]
    scalers = TS.fit_scalers(fit_raw)
    parts = [TS.to_tensors(r, scalers, zones) for r in fit_raw]
    train_t = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    ev_raw = {sp: TS.raw(sp, cfg, zones) for sp in eval_splits}
    ev_t = {sp: TS.to_tensors(r, scalers, zones) for sp, r in ev_raw.items()}

    model = GRUMLP(n_hist=train_t["hist"].shape[-1], n_day=train_t["xday"].shape[-1],
                   hidden=cfg.get("hidden", 64), mlp_hidden=cfg.get("mlp_hidden", 128), dropout=cfg.get("dropout", 0.1))
    bd = cfg.get("batch_days", 16)
    train_b = T.DayBatches(train_t, bd, shuffle=True, seed=cfg.get("seed", 0))
    val_b = T.DayBatches(ev_t["val"], bd, shuffle=False) if "val" in ev_t else None
    info = T.fit(model, train_b, val_b, cfg, extra, T.run_dir(cfg.get("name", "gru_mlp")))
    info["n_params"] = sum(p.numel() for p in model.parameters())
    run.info = info  # type: ignore[attr-defined]

    return {sp: TS.to_prices(T.predict(model, T.DayBatches(ev_t[sp], bd, shuffle=False), extra, cfg.get("device")), r)
            for sp, r in ev_raw.items()}

"""Arrays and tensors for the torch models. gru_mlp and gat prepare their data the same way, here.

raw(split, cfg, zones)          the unscaled arrays of one split: samples, history windows, day-D inputs and
                                their column names, base price, residual target and mask
fit_scalers(raws)               z-score statistics from the fit splits only
to_tensors(r, scalers, zones)   scaled, day-major tensors for epgnn.train.DayBatches
to_prices(pred, r)              day-major model output back to prices in EUR/MWh, shaped like Samples.y
spread_pairs(zones)             the interconnected zone pairs of the spread term of the loss

Samples are zone-major (every day of the first zone, then the next zone). The torch models train on
day-major tensors, (days, zones, ...), so that a batch holds every zone of a few delivery days and the
graph and the spread term can be formed inside it.

The models predict a residual target, asinh(price) - asinh(base) (epgnn.data.scaling), where the base is
the price one week earlier, else one day earlier, else 0.
"""
import numpy as np
import torch

from epgnn.data import features as F
from epgnn.data import samples as S
from epgnn.data import scaling as SC
from epgnn.data import tables


def _day_major(s: S.Samples, arr: np.ndarray, zones: list[str]) -> np.ndarray:
    """Samples are zone-major (zones x days); reshape to (days, zones, ...)."""
    n_days = len(s) // len(zones)
    return arr.reshape(len(zones), n_days, *arr.shape[1:]).swapaxes(0, 1)


def base_price(s: S.Samples) -> np.ndarray:
    """Reference price of the residual target, (n, H): lag168, else lag24, else 0."""
    lags = S.day_inputs(s, ["price_lag168", "price_lag24"])
    base = lags[:, :, 0]
    base = np.where(np.isnan(base), lags[:, :, 1], base)
    return np.where(np.isnan(base), 0.0, base).astype("float32")


def raw(split: str, cfg: dict, zones: list[str]) -> dict:
    """Unscaled arrays of a split: samples, history, day inputs (and their column names), base price, target, mask.
    Reads the config keys feature_set ("own") and history_window (168)."""
    s = S.build(split, zones)
    base = base_price(s)
    target = SC.residual_target(s.y, base)
    mask = s.mask & np.isfinite(target)
    cols = F.day_d_columns(cfg.get("feature_set", "own"))
    return {"s": s, "base": base, "mask": mask, "target": np.where(mask, target, 0.0).astype("float32"),
            "hist": S.history(s, F.HISTORY, cfg.get("history_window", 168)), "xday": S.day_inputs(s, cols),
            "xday_cols": list(cols)}


def fit_scalers(raws: list[dict]) -> dict:
    """Z-score statistics over all fit splits (train rows only, never val/test)."""
    return {k: SC.ZScaler().fit(np.concatenate([r[k] for r in raws])) for k in ("hist", "xday")}


def to_tensors(r: dict, scalers: dict, zones: list[str]) -> dict:
    """Scaled, day-major tensors for epgnn.train.DayBatches. A missing value becomes 0 after scaling."""
    t = {"hist": scalers["hist"].transform(r["hist"]), "xday": scalers["xday"].transform(r["xday"]),
         "target": r["target"], "mask": r["mask"]}
    return {k: torch.as_tensor(_day_major(r["s"], v, zones)) for k, v in t.items()}


def to_prices(pred: np.ndarray, r: dict) -> np.ndarray:
    """Model output for the days of split `r`, (days, zones, H) residual target, as prices (n, H) in zone-major order."""
    pred = pred.swapaxes(0, 1).reshape(len(r["s"]), S.H)
    return SC.residual_to_price(pred, r["base"]).astype("float32")


def spread_pairs(zones: list[str]) -> torch.Tensor:
    """(2, P) zone indices of the interconnected pairs, each pair once."""
    zi = {z: i for i, z in enumerate(zones)}
    p = tables.edge_pairs()
    p = p[p.from_zone.isin(zi) & p.to_zone.isin(zi) & (p.from_zone < p.to_zone)]
    return torch.as_tensor(np.array([[zi[a] for a in p.from_zone], [zi[b] for b in p.to_zone]], dtype="int64"))

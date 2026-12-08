"""Arrays and tensors for the torch models. gru_mlp and gat prepare their data the same way, here.

arrays(s, cfg)                  the unscaled arrays of one split's samples: history windows, day-D inputs and
                                their column names, base price, residual target and its mask (step 2, epgnn.prepare)
fit_scaling(parts)              z-score statistics from the fit splits only (step 2, epgnn.prepare)
to_tensors(a, scaling, zones)   scaled, day-major tensors for epgnn.training.loop.DayBatches (step 3)
to_prices(pred, a)              day-major model output back to prices in EUR/MWh, shaped like Samples.y (step 3)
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


def _day_major(n: int, arr: np.ndarray, zones: list[str]) -> np.ndarray:
    """Samples are zone-major (zones x days); reshape the arrays of n samples to (days, zones, ...)."""
    n_days = n // len(zones)
    return arr.reshape(len(zones), n_days, *arr.shape[1:]).swapaxes(0, 1)


def base_price(s: S.Samples) -> np.ndarray:
    """Reference price of the residual target, (n, H): lag168, else lag24, else 0."""
    lags = S.day_inputs(s, ["price_lag168", "price_lag24"])
    base = lags[:, :, 0]
    base = np.where(np.isnan(base), lags[:, :, 1], base)
    return np.where(np.isnan(base), 0.0, base).astype("float32")


def arrays(s: S.Samples, cfg: dict) -> dict:
    """Unscaled arrays of a split's samples: history windows, day-D inputs and their column names, base price,
    residual target and its mask ("tmask": the sample mask where the target is finite).
    Reads the config keys feature_set ("own") and history_window (168)."""
    base = base_price(s)
    target = SC.residual_target(s.y, base)
    tmask = s.mask & np.isfinite(target)
    cols = F.day_d_columns(cfg.get("feature_set", "own"))
    return {"base": base, "tmask": tmask, "target": np.where(tmask, target, 0.0).astype("float32"),
            "hist": S.history(s, F.HISTORY, cfg.get("history_window", 168)), "xday": S.day_inputs(s, cols),
            "xday_cols": np.array(cols)}


def fit_scaling(parts: list[dict]) -> dict:
    """Z-score statistics of the history and the day-D inputs over the fit splits only (never val/test)."""
    out = {}
    for k in ("hist", "xday"):
        z = SC.ZScaler().fit(np.concatenate([a[k] for a in parts]))
        out[f"{k}_mean"], out[f"{k}_std"] = z.mean, z.std
    return out


def to_tensors(a: dict, scaling: dict, zones: list[str]) -> dict:
    """Scaled, day-major tensors of a prepared split for DayBatches. A missing value becomes 0 after scaling."""
    t = {k: SC.ZScaler.from_stats(scaling[f"{k}_mean"], scaling[f"{k}_std"]).transform(a[k]) for k in ("hist", "xday")}
    t["target"], t["mask"] = a["target"], a["tmask"]
    return {k: torch.as_tensor(_day_major(len(a["zone"]), v, zones)) for k, v in t.items()}


def to_prices(pred: np.ndarray, a: dict) -> np.ndarray:
    """Model output for the days of prepared split `a`, (days, zones, H) residual target, as prices (n, H) in zone-major order."""
    pred = pred.swapaxes(0, 1).reshape(len(a["zone"]), S.H)
    return SC.residual_to_price(pred, a["base"]).astype("float32")


def spread_pairs(zones: list[str]) -> torch.Tensor:
    """(2, P) zone indices of the interconnected pairs, each pair once."""
    zi = {z: i for i, z in enumerate(zones)}
    p = tables.edge_pairs()
    p = p[p.from_zone.isin(zi) & p.to_zone.isin(zi) & (p.from_zone < p.to_zone)]
    return torch.as_tensor(np.array([[zi[a] for a in p.from_zone], [zi[b] for b in p.to_zone]], dtype="int64"))

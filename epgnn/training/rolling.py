"""Monthly fine-tuning over the evaluation period ("rolling"): the model is kept and updated, never rebuilt.

Sophie-An's method (`rolling` in epgnn/models/gat_scope.py on her branch skl), for the models here. After the
normal fit, the evaluation days (all eval splits together, in date order) are taken one calendar month at a
time: the month is forecast with the current weights, and before the next month the same weights are trained
a little further on the `window_days` days that end the day before that month. Every price in that window is
published before the month's first cutoff, so nothing from the month itself is used. There is no early
stopping inside the roll (no held-out data that is not in the future): a fixed number of epochs at a low
learning rate instead. The inputs keep the scaling of the initial fit.

Config, read by the model module (epgnn.models.gat):
  rolling: true            the defaults below, or a dict with any of
    window_days  730       days before a month that its update trains on
    epochs       2         passes over that window per update
    lr           0.0001    learning rate of the updates (the initial fit uses cfg lr)
    start        continue  keep updating the same weights and optimiser | base: restart every month from the
                           weights of the initial fit
The first evaluation month follows the fit days directly, so it is forecast by the initial fit without an
update. The alternative, a new model built from scratch for every block (Tschora et al.'s protocol), is on branch
experiments_tschora.
"""
import copy
import time
from datetime import date, timedelta

import numpy as np
import torch
from torch import nn

from epgnn.training import loop as T

DEFAULTS = {"window_days": 730, "epochs": 2, "lr": 1e-4, "start": "continue"}


def config(cfg: dict) -> dict | None:
    """The rolling settings of a run config, with defaults filled in; None when rolling is off."""
    spec = cfg.get("rolling", False)
    if not spec:
        return None
    r = dict(DEFAULTS, weight_decay=cfg.get("weight_decay", 0.0))
    if isinstance(spec, dict):
        unknown = set(spec) - set(r)
        if unknown:
            raise ValueError(f"unknown rolling keys {sorted(unknown)}")
        r.update(spec)
    if r["start"] not in ("continue", "base") or r["window_days"] < 1 or r["epochs"] < 0:
        raise ValueError(f"rolling: need start continue or base, window_days >= 1 and epochs >= 0, got {r}")
    return r


def schedule(days: list[str], eval_idx: np.ndarray, last_fit: int, window_days: int) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """[(month, positions to forecast, positions to train on first or None)] over the eval days, month by month.
    `days` are all delivery days in date order (YYYY-MM-DD) and positions index into them; `last_fit` is the
    position of the last day the model has trained on. An update happens before a month only when days have
    passed since the model last trained, on the days of the `window_days` calendar days that end the day
    before the month starts."""
    ev = np.unique(eval_idx)
    months = np.array([days[i][:7] for i in ev])
    out, seen = [], last_fit
    for m in dict.fromkeys(months):
        pred = ev[months == m]
        first = int(pred[0])
        ft = None
        if first - 1 > seen:
            start = (date.fromisoformat(days[first]) - timedelta(days=window_days)).isoformat()
            ft = np.array([i for i in range(first) if days[i] >= start], dtype="int64")
            seen = first - 1
        out.append((m, pred, ft))
    return out


class Gather:
    """Day batches of a subset of days, taken from day-major tensors without copying the subset first.
    Same interface and shuffling as epgnn.training.loop.DayBatches."""

    def __init__(self, tensors: dict[str, torch.Tensor], idx: np.ndarray, batch_days: int, shuffle: bool, seed: int = 0) -> None:
        self.t, self.idx, self.b, self.shuffle = tensors, np.asarray(idx), batch_days, shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        order = self.rng.permutation(len(self.idx)) if self.shuffle else np.arange(len(self.idx))
        for i in range(0, len(order), self.b):
            sel = torch.as_tensor(self.idx[order[i:i + self.b]])
            yield {k: v[sel] for k, v in self.t.items()}

    def __len__(self) -> int:
        return (len(self.idx) + self.b - 1) // self.b


def roll(model: nn.Module, tensors: dict[str, torch.Tensor], days: list[str], eval_idx: np.ndarray, last_fit: int,
         r: dict, cfg: dict, extra: dict, batch_days: int) -> tuple[np.ndarray, list[dict]]:
    """Forecast the eval days month by month, updating the model before every month but the first.
    `tensors` are the scaled day-major tensors of all `days` (fit and eval splits together, in date order).
    Returns the model outputs as (len(days), Z, H), NaN on the days that are not forecast, and a log with one
    entry per month. The model is left with its last weights."""
    dev = T.device(cfg.get("device"))
    sched = schedule(days, eval_idx, last_fit, r["window_days"])
    base_state = copy.deepcopy(model.state_dict())
    ex = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in extra.items()}
    model.to(dev)
    opt = None
    pred: np.ndarray | None = None
    log = []
    print(f"  rolling: {len(sched)} months, window {r['window_days']} days, {r['epochs']} epochs at lr {r['lr']}, "
          f"start={r['start']}", flush=True)
    for k, (m, pdays, ft) in enumerate(sched):
        t0, losses = time.time(), []
        if ft is not None:
            assert ft.max() < pdays.min(), "an update must end before the month it precedes"
            if r["start"] == "base":
                model.load_state_dict(base_state)
            if opt is None or r["start"] == "base":
                opt = torch.optim.Adam(model.parameters(), lr=r["lr"], weight_decay=r["weight_decay"])
            b = Gather(tensors, ft, batch_days, shuffle=True, seed=cfg.get("seed", 0) * 1000 + k)
            for _ in range(r["epochs"]):
                losses.append(T.run_epoch(model, b, dev, ex, cfg, opt))
        p = T.predict(model, Gather(tensors, pdays, batch_days, shuffle=False), extra, cfg.get("device"))
        if pred is None:
            pred = np.full((len(days), *p.shape[1:]), np.nan, dtype="float32")
        pred[pdays] = p
        log.append({"month": m, "predict_days": int(len(pdays)),
                    "finetune": None if ft is None else [days[int(ft[0])], days[int(ft[-1])]],
                    "finetune_days": 0 if ft is None else int(len(ft)),
                    "train_loss": losses, "seconds": round(time.time() - t0, 1)})
        print(f"  rolling {m}  finetune {log[-1]['finetune']}  loss {[round(x, 4) for x in losses]}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    assert pred is not None, "no eval days"
    return pred, log

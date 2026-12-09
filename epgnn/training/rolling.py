"""Monthly fine-tuning over the evaluation period ("rolling"). The model is kept and trained a little more every
month; it is never rebuilt from scratch.

How it works:
  1. After the normal fit, we go through the evaluation days (validation and test together, in date order) one
     calendar month at a time.
  2. Each month is forecast with the weights the model has at that point.
  3. Before the next month, the same weights train a little more on the `window_days` days that end the day before
     that month. All of those prices are published before the month's first forecast, so nothing from the month
     itself is used.
There is no early stopping here, because there are no held-out days that are not in the future. We train for a
fixed number of epochs at a low learning rate instead. The inputs keep the scaling of the first fit, and the same
Adam optimiser is carried from month to month. The first evaluation month comes right after the training days,
so it is forecast by the first fit, without an update.

Config (read by epgnn/models/gat.py):
  rolling: true            the defaults below, or a dict with any of
    window_days  730       how many days before a month its update trains on
    epochs       2         passes over those days per update (the best model uses 8)
    lr           0.0001    learning rate of the updates (the first fit uses the config's lr)

The other way to do it, a new model trained from scratch for every block of days (Tschora et al.'s protocol), is on
branch experiments_tschora.
"""
import time
from datetime import date, timedelta

import numpy as np
import torch
from torch import nn

from epgnn.training import loop

DEFAULTS = {"window_days": 730, "epochs": 2, "lr": 1e-4}


def config(cfg: dict) -> dict | None:
    """The fine-tuning settings of a run config, with the defaults filled in; None when fine-tuning is off."""
    spec = cfg.get("rolling", False)
    if not spec:
        return None

    # the defaults, overridden by whatever the config sets; a misspelled key is an error, not ignored
    settings = dict(DEFAULTS, weight_decay=cfg.get("weight_decay", 0.0))
    if isinstance(spec, dict):
        unknown = set(spec) - set(settings)
        if unknown:
            raise ValueError(f"unknown rolling keys {sorted(unknown)}")
        settings.update(spec)

    if settings["window_days"] < 1 or settings["epochs"] < 0:
        raise ValueError(f"rolling: need window_days >= 1 and epochs >= 0, got {settings}")
    return settings


def schedule(days: list[str], eval_positions: np.ndarray, last_fit_day: int,
             window_days: int) -> list[tuple[str, np.ndarray, np.ndarray | None]]:
    """The plan of the fine-tuning, month by month: [(month, days to forecast, days to train on first, or None)].

    `days` are all delivery days in date order ("YYYY-MM-DD"); the other arguments are positions in that list.
    `last_fit_day` is the last day the model has trained on. A month gets an update only when new days have passed
    since the model last trained; the update uses the days of the `window_days` calendar days before the month."""
    # the evaluation days, and the calendar month ("YYYY-MM") of each
    eval_days = np.unique(eval_positions)
    month_of = np.array([days[i][:7] for i in eval_days])

    plan = []
    trained_until = last_fit_day
    for month in dict.fromkeys(month_of):
        forecast_days = eval_days[month_of == month]
        first_day = int(forecast_days[0])

        # train first only if the model has not seen the days just before this month yet; the window is the
        # `window_days` calendar days before the month, so it never reaches into the month itself
        train_days = None
        if first_day - 1 > trained_until:
            window_start = (date.fromisoformat(days[first_day]) - timedelta(days=window_days)).isoformat()
            train_days = np.array([i for i in range(first_day) if days[i] >= window_start], dtype="int64")
            trained_until = first_day - 1

        plan.append((month, forecast_days, train_days))
    return plan


class Gather:
    """Batches of a chosen set of days, taken from tensors ordered by day without copying them first.
    Works like epgnn.training.loop.DayBatches."""

    def __init__(self, tensors: dict[str, torch.Tensor], day_positions: np.ndarray, batch_days: int, shuffle: bool,
                 seed: int = 0) -> None:
        self.tensors = tensors
        self.day_positions = np.asarray(day_positions)
        self.batch_days = batch_days
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        """Yields one batch at a time: {name: tensor (batch_days, zones, ...)} for the chosen days."""
        if self.shuffle:
            order = self.rng.permutation(len(self.day_positions))
        else:
            order = np.arange(len(self.day_positions))

        for start in range(0, len(order), self.batch_days):
            days = torch.as_tensor(self.day_positions[order[start:start + self.batch_days]])
            yield {name: values[days] for name, values in self.tensors.items()}

    def __len__(self) -> int:
        """Number of batches."""
        return (len(self.day_positions) + self.batch_days - 1) // self.batch_days


def roll(model: nn.Module, tensors: dict[str, torch.Tensor], days: list[str], eval_positions: np.ndarray,
         last_fit_day: int, settings: dict, cfg: dict, extra: dict, batch_days: int) -> tuple[np.ndarray, list[dict]]:
    """Forecast the evaluation days month by month, training the model before every month but the first.

    tensors: the scaled tensors of all `days` (fit and eval splits together, in date order).
    Returns the model output (days, zones, 25), NaN on the days that are not forecast, and a log with one entry per
    month. The model keeps its last weights."""
    # the month-by-month plan, and the model and shared tensors on the device
    dev = loop.device(cfg.get("device"))
    plan = schedule(days, eval_positions, last_fit_day, settings["window_days"])
    extra_on_device = {name: (value.to(dev) if isinstance(value, torch.Tensor) else value) for name, value in extra.items()}
    model.to(dev)

    optimizer = None
    output: np.ndarray | None = None
    log = []
    print(f"  rolling: {len(plan)} months, window {settings['window_days']} days, {settings['epochs']} epochs "
          f"at lr {settings['lr']}", flush=True)

    for month_number, (month, forecast_days, train_days) in enumerate(plan):
        start = time.time()
        losses = []

        # 1. train a little more on the days before this month (not for the first month)
        if train_days is not None:
            assert train_days.max() < forecast_days.min(), "an update must end before the month it precedes"
            if optimizer is None:                       # one optimiser, kept from month to month
                optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])

            batches = Gather(tensors, train_days, batch_days, shuffle=True, seed=cfg.get("seed", 0) * 1000 + month_number)
            for _ in range(settings["epochs"]):
                losses.append(loop.run_epoch(model, batches, dev, extra_on_device, cfg, optimizer))

        # 2. forecast the month with the current weights
        month_output = loop.predict(model, Gather(tensors, forecast_days, batch_days, shuffle=False), extra, cfg.get("device"))
        # collect the month's output in one array over all days (NaN on days that are not forecast)
        if output is None:
            output = np.full((len(days), *month_output.shape[1:]), np.nan, dtype="float32")
        output[forecast_days] = month_output

        # 3. log the month: which days were trained on, and the training loss of every pass
        log.append({"month": month, "predict_days": int(len(forecast_days)),
                    "finetune": None if train_days is None else [days[int(train_days[0])], days[int(train_days[-1])]],
                    "finetune_days": 0 if train_days is None else int(len(train_days)),
                    "train_loss": losses, "seconds": round(time.time() - start, 1)})
        print(f"  rolling {month}  finetune {log[-1]['finetune']}  loss {[round(x, 4) for x in losses]}  "
              f"({time.time() - start:.0f}s)", flush=True)

    assert output is not None, "no evaluation days"
    return output, log

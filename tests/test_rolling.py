"""Monthly fine-tuning (epgnn.training.rolling): the schedule never trains on the month it is about to forecast, and
the roll forecasts with the weights it has at that point."""
from datetime import date, timedelta

import numpy as np
import pytest
import torch
from torch import nn

from epgnn.training import rolling as R


def _days(first: str, n: int) -> list[str]:
    a = date.fromisoformat(first)
    return [(a + timedelta(days=i)).isoformat() for i in range(n)]


def test_schedule_updates_only_on_days_before_the_month():
    days = _days("2022-01-01", 1000)                       # to 2024-09-26
    last_fit = days.index("2024-03-31")
    ev = np.arange(last_fit + 1, len(days))                # April 2024 onwards
    sched = R.schedule(days, ev, last_fit, window_days=730)
    assert [m for m, _, _ in sched] == ["2024-04", "2024-05", "2024-06", "2024-07", "2024-08", "2024-09"]
    assert sched[0][2] is None                             # the first month follows the fit days directly
    assert np.array_equal(np.concatenate([p for _, p, _ in sched]), ev)      # every eval day forecast once, in order
    for m, pred, ft in sched[1:]:
        first = date.fromisoformat(days[int(pred[0])])
        assert days[int(ft[-1])] == (first - timedelta(days=1)).isoformat()  # ends the day before the month
        assert days[int(ft[0])] == (first - timedelta(days=730)).isoformat() and len(ft) == 730
        assert ft.max() < pred.min()                       # nothing from the month itself or later


def test_schedule_window_is_cut_at_the_first_day_and_skips_missing_days():
    days = [d for d in _days("2024-01-01", 120) if d != "2024-03-15"]        # one day missing from the table
    last_fit = days.index("2024-02-29")
    sched = R.schedule(days, np.arange(last_fit + 1, len(days)), last_fit, window_days=730)
    m, pred, ft = sched[1]
    assert m == "2024-04" and days[int(ft[0])] == "2024-01-01" and days[int(ft[-1])] == "2024-03-31"
    assert "2024-03-15" not in [days[int(i)] for i in ft] and len(ft) == 90  # 91 calendar days, one missing


def test_config_defaults_and_unknown_keys():
    assert R.config({}) is None and R.config({"rolling": False}) is None
    assert R.config({"rolling": True}) == {"window_days": 730, "epochs": 2, "lr": 1e-4, "start": "continue", "weight_decay": 0.0}
    assert R.config({"rolling": {"epochs": 4}, "weight_decay": 0.1})["epochs"] == 4
    with pytest.raises(ValueError):
        R.config({"rolling": {"window": 365}})
    with pytest.raises(ValueError):
        R.config({"rolling": {"start": "scratch"}})


class _Toy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 1)

    def forward(self, hist: torch.Tensor, xday: torch.Tensor, extra: dict) -> torch.Tensor:
        return self.lin(xday).squeeze(-1) + hist.mean(dim=(2, 3))[..., None]


def _toy_data(n_days: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    xday = torch.randn(n_days, 4, 5, 3, generator=g)
    return {"hist": torch.randn(n_days, 4, 6, 2, generator=g), "xday": xday,
            "target": xday.sum(-1) * 0.5, "mask": torch.ones(n_days, 4, 5, dtype=torch.bool)}


def _static(model: nn.Module, t: dict[str, torch.Tensor]) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(t["hist"], t["xday"], {}).numpy()


def test_roll_forecasts_each_month_with_the_weights_it_has_then():
    days = _days("2024-01-01", 152)                        # January to May 2024
    t = _toy_data(len(days))
    last_fit = days.index("2024-02-29")
    ev = np.arange(last_fit + 1, len(days))
    cfg = {"device": "cpu", "seed": 0}
    torch.manual_seed(0)
    model = _Toy()
    before = _static(model, t)
    r = {"window_days": 30, "epochs": 2, "lr": 0.0, "start": "continue", "weight_decay": 0.0}
    pred, log = R.roll(model, t, days, ev, last_fit, r, cfg, {}, batch_days=8)
    assert np.isnan(pred[:last_fit + 1]).all() and np.isfinite(pred[ev]).all()
    assert np.allclose(pred[ev], before[ev], atol=1e-6)    # a zero learning rate leaves the forecasts alone
    assert [x["finetune"] for x in log] == [None, ["2024-03-02", "2024-03-31"], ["2024-04-01", "2024-04-30"]]

    torch.manual_seed(0)
    model = _Toy()
    pred, log = R.roll(model, t, days, ev, last_fit, dict(r, lr=0.05), cfg, {}, batch_days=8)
    march = [i for i in ev if days[i].startswith("2024-03")]
    april = [i for i in ev if days[i].startswith("2024-04")]
    assert np.allclose(pred[march], before[march], atol=1e-6)        # the first month: the initial fit, no update
    assert not np.allclose(pred[april], before[april], atol=1e-4)    # later months: updated weights
    assert all(len(x["train_loss"]) == (0 if x["finetune"] is None else 2) for x in log)
    after = _static(model, t)                              # the model keeps its last weights (start: continue)
    may = [i for i in ev if days[i].startswith("2024-05")]
    assert np.allclose(pred[may], after[may], atol=1e-6)


def test_roll_start_base_restarts_from_the_initial_fit():
    days = _days("2024-01-01", 152)
    t = _toy_data(len(days))
    last_fit = days.index("2024-02-29")
    ev = np.arange(last_fit + 1, len(days))
    cfg = {"device": "cpu", "seed": 0}
    r = {"window_days": 30, "epochs": 1, "lr": 0.05, "weight_decay": 0.0}
    out = {}
    for start in ("continue", "base"):
        torch.manual_seed(0)
        out[start], _ = R.roll(_Toy(), t, days, ev, last_fit, dict(r, start=start), cfg, {}, batch_days=8)
    april = [i for i in ev if days[i].startswith("2024-04")]
    may = [i for i in ev if days[i].startswith("2024-05")]
    assert np.allclose(out["continue"][april], out["base"][april], atol=1e-6)    # one update either way
    assert not np.allclose(out["continue"][may], out["base"][may], atol=1e-5)    # two updates against one

"""Monthly fine-tuning (epgnn/training/rolling.py): the plan never trains on the month it is about to forecast, and
each month is forecast with the weights the model has at that point.
Run from the repository root: python -m pytest tests/test_rolling.py
"""
from datetime import date, timedelta

import numpy as np
import pytest
import torch
from torch import nn

from epgnn.training import rolling


def _days(first: str, count: int) -> list[str]:
    """`count` consecutive days from `first`, as "YYYY-MM-DD"."""
    start = date.fromisoformat(first)
    return [(start + timedelta(days=i)).isoformat() for i in range(count)]


def test_schedule_updates_only_on_days_before_the_month():
    """Over six months the plan forecasts every eval day once, in order. The first month uses the first fit as it is;
    every later month first trains on exactly the 730 days before it, ending the day before the month starts."""
    days = _days("2022-01-01", 1000)                               # to 2024-09-26
    last_fit_day = days.index("2024-03-31")
    eval_days = np.arange(last_fit_day + 1, len(days))             # April 2024 onwards
    plan = rolling.schedule(days, eval_days, last_fit_day, window_days=730)

    assert [month for month, _, _ in plan] == ["2024-04", "2024-05", "2024-06", "2024-07", "2024-08", "2024-09"]
    assert plan[0][2] is None                                      # the first month follows the fit days directly
    forecast_order = np.concatenate([forecast_days for _, forecast_days, _ in plan])
    assert np.array_equal(forecast_order, eval_days)               # every eval day forecast once, in order

    for _, forecast_days, train_days in plan[1:]:
        first_day = date.fromisoformat(days[int(forecast_days[0])])
        assert days[int(train_days[-1])] == (first_day - timedelta(days=1)).isoformat()     # ends the day before
        assert days[int(train_days[0])] == (first_day - timedelta(days=730)).isoformat()    # starts 730 days before
        assert len(train_days) == 730
        assert train_days.max() < forecast_days.min()              # nothing from the month itself or later


def test_schedule_window_is_cut_at_the_first_day_and_skips_missing_days():
    """When there are fewer than 730 days of data, the window starts at the first day; a day missing from the data is
    skipped, not filled."""
    days = [day for day in _days("2024-01-01", 120) if day != "2024-03-15"]       # one day missing from the table
    last_fit_day = days.index("2024-02-29")
    plan = rolling.schedule(days, np.arange(last_fit_day + 1, len(days)), last_fit_day, window_days=730)

    month, _, train_days = plan[1]
    assert month == "2024-04"
    assert days[int(train_days[0])] == "2024-01-01" and days[int(train_days[-1])] == "2024-03-31"
    assert "2024-03-15" not in [days[int(i)] for i in train_days]
    assert len(train_days) == 90                                   # 91 calendar days, one of them missing


def test_config_defaults_and_unknown_keys():
    """Fine-tuning is off unless the config asks for it; rolling: true gives the defaults, which a config can override;
    an unknown key or an impossible value is an error instead of being ignored."""
    assert rolling.config({}) is None and rolling.config({"rolling": False}) is None
    assert rolling.config({"rolling": True}) == {"window_days": 730, "epochs": 2, "lr": 1e-4, "weight_decay": 0.0}
    assert rolling.config({"rolling": {"epochs": 4}, "weight_decay": 0.1})["epochs"] == 4
    with pytest.raises(ValueError):
        rolling.config({"rolling": {"window": 365}})               # unknown key
    with pytest.raises(ValueError):
        rolling.config({"rolling": {"epochs": -1}})                # impossible value


class _TinyModel(nn.Module):
    """A one-layer model with the same inputs and outputs as ZoneGAT, to test the fine-tuning quickly."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, history: torch.Tensor, day_inputs: torch.Tensor, extra: dict) -> torch.Tensor:
        return self.linear(day_inputs).squeeze(-1) + history.mean(dim=(2, 3))[..., None]


def _tiny_data(num_days: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random tensors for `num_days` days, 4 zones, 5 hours."""
    generator = torch.Generator().manual_seed(seed)
    day_inputs = torch.randn(num_days, 4, 5, 3, generator=generator)
    return {"history": torch.randn(num_days, 4, 6, 2, generator=generator), "day_inputs": day_inputs,
            "target": day_inputs.sum(-1) * 0.5, "mask": torch.ones(num_days, 4, 5, dtype=torch.bool)}


def _forecast(model: nn.Module, data: dict[str, torch.Tensor]) -> np.ndarray:
    """The model's output for every day, without any training."""
    model.eval()
    with torch.no_grad():
        return model(data["history"], data["day_inputs"], {}).numpy()


def test_roll_forecasts_each_month_with_the_weights_it_has_then():
    """With a tiny model: at a learning rate of 0 the fine-tuning changes nothing. At a real learning rate the first
    month keeps the first fit's forecast, later months use the updated weights, and the model ends with the weights of
    the last update."""
    days = _days("2024-01-01", 152)                                # January to May 2024
    data = _tiny_data(len(days))
    last_fit_day = days.index("2024-02-29")
    eval_days = np.arange(last_fit_day + 1, len(days))
    cfg = {"device": "cpu", "seed": 0}
    settings = {"window_days": 30, "epochs": 2, "lr": 0.0, "weight_decay": 0.0}

    # with a learning rate of 0 the forecasts do not change
    torch.manual_seed(0)
    model = _TinyModel()
    before = _forecast(model, data)
    output, log = rolling.roll(model, data, days, eval_days, last_fit_day, settings, cfg, {}, batch_days=8)
    assert np.isnan(output[:last_fit_day + 1]).all() and np.isfinite(output[eval_days]).all()
    assert np.allclose(output[eval_days], before[eval_days], atol=1e-6)
    assert [entry["finetune"] for entry in log] == [None, ["2024-03-02", "2024-03-31"], ["2024-04-01", "2024-04-30"]]

    # with a real learning rate
    torch.manual_seed(0)
    model = _TinyModel()
    output, log = rolling.roll(model, data, days, eval_days, last_fit_day, dict(settings, lr=0.05), cfg, {}, batch_days=8)
    march = [i for i in eval_days if days[i].startswith("2024-03")]
    april = [i for i in eval_days if days[i].startswith("2024-04")]
    may = [i for i in eval_days if days[i].startswith("2024-05")]

    assert np.allclose(output[march], before[march], atol=1e-6)            # the first month: the first fit, no update
    assert not np.allclose(output[april], before[april], atol=1e-4)        # later months: updated weights
    assert all(len(entry["train_loss"]) == (0 if entry["finetune"] is None else 2) for entry in log)

    after = _forecast(model, data)                                          # the model keeps its last weights
    assert np.allclose(output[may], after[may], atol=1e-6)

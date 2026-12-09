"""baseline_gru_mlp: a GRU and an MLP for each zone, with no graph.

It has the same history encoder as ZoneGAT, but no hour mixer and no message passing: the hours of a day and the
zones never share information. It reads the same 11 basic inputs as baseline_gat, so comparing the two shows what
the GAT network adds (the hour mixer and the message passing), and comparing it with the XGBoost baselines shows
what a neural sequence model adds over trees.

For each zone and delivery day D:
  1. a GRU reads the zone's last 168 hours up to the cutoff (D-1 10:00 UTC) and sums them up in one vector
  2. for every hour of day D, an MLP reads [that week summary, the hour's inputs known at the cutoff]
  3. the MLP predicts the change from the base price in that hour (last week's price, or yesterday's if that is
     missing), in asinh units (epgnn/data/scaling.py)
The loss is the same as ZoneGAT's: L1 on the change plus a spread term between linked zones (epgnn/training/loss.py).

The data is prepared once by epgnn.prepare (step 2 of the pipeline) with prepare() and prepare_scaling() below,
in exactly the same way as for ZoneGAT (epgnn/data/tensors.py).

Config keys: feature_set ("own"), history_window (168), hidden (64), mlp_hidden (128), dropout (0.1),
fit_splits, eval_splits, epochs, lr, patience, batch_days (16), spread_weight, seed, zones.
"""
import numpy as np
import torch
from torch import nn

from epgnn.data import samples, tables, tensors
from epgnn.models.encoders import HistoryGRU
from epgnn.training import loop


class GRUMLP(nn.Module):
    """A GRU sums up each zone's last week; an MLP then predicts every hour from [week summary, hour's inputs]."""

    def __init__(self, history_dim: int, day_dim: int, hidden_dim: int = 64, mlp_hidden_dim: int = 128,
                 dropout: float = 0.1) -> None:
        super().__init__()

        # the week summary of every zone (the same encoder as ZoneGAT)
        self.history_encoder = HistoryGRU(history_dim, hidden_dim)

        # week summary + the hour's inputs -> predicted change for that hour
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + day_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(mlp_hidden_dim, 1),
        )

    def forward(self, history: torch.Tensor, day_inputs: torch.Tensor, extra: dict) -> torch.Tensor:
        """history (days, zones, 168, history_dim), day_inputs (days, zones, 25, day_dim) -> (days, zones, 25).
        `extra` holds the zone pairs of the spread loss; the model itself does not use it."""
        num_days, num_zones, window, _ = history.shape
        num_hours = day_inputs.shape[2]

        # sum up each zone's last week: (days, zones, hidden)
        week = self.history_encoder(history.reshape(num_days * num_zones, window, -1))
        week = week.reshape(num_days, num_zones, -1)

        # copy the summary to every hour and predict each hour from [summary, the hour's inputs]
        week = week.unsqueeze(2).expand(-1, -1, num_hours, -1)
        return self.mlp(torch.cat([week, day_inputs], dim=-1)).squeeze(-1)


# ---- Step 2 of the pipeline (epgnn.prepare): what the model reads, and the input scaling ----
PREPARE_FAMILY = "torch"
PREPARE_KEYS = ("feature_set", "history_window")


def prepare(cfg: dict, split_samples: samples.Samples) -> dict[str, np.ndarray]:
    """The arrays this model reads for one split: history windows, day-D inputs and the target."""
    return tensors.arrays(split_samples, cfg)


def prepare_scaling(fit_arrays: list[dict]) -> dict[str, np.ndarray]:
    """The mean and standard deviation of every input, from the training splits only."""
    return tensors.fit_scaling(fit_arrays)


# ---- Step 3 of the pipeline (epgnn.run): train and forecast ----
def run(cfg: dict, data: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Train on the fit splits with early stopping on val, then forecast the eval splits.
    Returns ({split: forecast prices (samples, 25)}, info about the run for the results file)."""
    torch.manual_seed(cfg.get("seed", 0))
    zones = cfg.get("zones") or tables.zones()
    extra = {"spread_pairs": tensors.spread_pairs(zones)}
    fit_splits, eval_splits = cfg["fit_splits"], cfg["eval_splits"]
    split_arrays = data["splits"]

    # the training data: the fit splits, scaled and joined along the day axis
    fit_tensors = [tensors.to_tensors(split_arrays[split], data["scaling"], zones) for split in fit_splits]
    train_tensors = {name: torch.cat([part[name] for part in fit_tensors]) for name in fit_tensors[0]}
    eval_tensors = {split: tensors.to_tensors(split_arrays[split], data["scaling"], zones) for split in eval_splits}

    # the model
    model = GRUMLP(
        history_dim=train_tensors["history"].shape[-1],
        day_dim=train_tensors["day_inputs"].shape[-1],
        hidden_dim=cfg.get("hidden", 64),
        mlp_hidden_dim=cfg.get("mlp_hidden", 128),
        dropout=cfg.get("dropout", 0.1),
    )

    # train with early stopping on the validation split
    batch_days = cfg.get("batch_days", 16)
    train_batches = loop.DayBatches(train_tensors, batch_days, shuffle=True, seed=cfg.get("seed", 0))
    val_batches = None
    if "val" in eval_tensors:
        val_batches = loop.DayBatches(eval_tensors["val"], batch_days, shuffle=False)
    info = loop.fit(model, train_batches, val_batches, cfg, extra, loop.run_dir(cfg.get("name", "gru_mlp")))
    info["n_params"] = sum(parameter.numel() for parameter in model.parameters())

    # forecast every eval split, as prices
    forecasts = {}
    for split in eval_splits:
        batches = loop.DayBatches(eval_tensors[split], batch_days, shuffle=False)
        output = loop.predict(model, batches, extra, cfg.get("device"))
        forecasts[split] = tensors.to_prices(output, split_arrays[split])

    return forecasts, info

"""The training loop of the two neural networks (ZoneGAT and baseline_gru_mlp).

Batches. A batch holds every zone of a few delivery days, so the tensors are (days, zones, ...). Then the zone
graph of every hour and the spreads between linked zones can be formed inside one batch:
    history     (days, zones, window, history columns)   scaled history windows
    day_inputs  (days, zones, 25, day columns)           scaled inputs of every hour of day D
    target      (days, zones, 25)                        what the model should predict (epgnn/data/scaling.py)
    mask        (days, zones, 25)                        True where the hour exists and has a target
The tensors are made by epgnn/data/tensors.py.

A model is any nn.Module with forward(history, day_inputs, extra) -> (days, zones, 25). `extra` holds the tensors
that every batch shares: the linked zone pairs of the spread loss, and for the GNN the zone graph (edge_index).

fit() is a standard training loop: one optimiser step per batch, the validation loss after every epoch, early
stopping, and a copy of the best weights (copy.deepcopy).
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from epgnn.data.paths import ROOT
from epgnn.training.loss import masked_loss


def device(name: str | None = None) -> torch.device:
    """The device to train on: the config's choice ("cpu", "mps", "cuda") if given, else the fastest available."""
    if name:
        return torch.device(name)

    # otherwise Apple's GPU (mps), then an NVIDIA GPU (cuda), then the CPU; the GAT configs ask for the CPU
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DayBatches:
    """Splits tensors ordered by day into batches of `batch_days` days (every zone of those days).
    With shuffle=True the days come in a new random order every epoch."""

    def __init__(self, tensors: dict[str, torch.Tensor], batch_days: int, shuffle: bool, seed: int = 0) -> None:
        self.tensors = tensors
        self.num_days = next(iter(tensors.values())).shape[0]
        self.batch_days = batch_days
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        """Yields one batch at a time: {name: tensor (batch_days, zones, ...)}."""
        if self.shuffle:
            order = self.rng.permutation(self.num_days)
        else:
            order = np.arange(self.num_days)

        for start in range(0, self.num_days, self.batch_days):
            days = torch.as_tensor(order[start:start + self.batch_days])
            yield {name: values[days] for name, values in self.tensors.items()}

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return (self.num_days + self.batch_days - 1) // self.batch_days


def run_epoch(model: nn.Module, batches, dev: torch.device, extra: dict, cfg: dict,
              optimizer: torch.optim.Optimizer | None) -> float:
    """One pass over all batches. With an optimizer the model trains; without one it is only evaluated.
    Returns the average loss per day."""
    training = optimizer is not None
    model.train(training)
    spread_pairs = extra.get("spread_pairs")
    total_loss, num_days = 0.0, 0

    with torch.set_grad_enabled(training):
        for batch in batches:
            batch = {name: values.to(dev) for name, values in batch.items()}

            # 1. forward pass: the model's prediction for every zone and hour of the batch
            prediction = model(batch["history"], batch["day_inputs"], extra)

            # 2. the loss: L1 error on the hours that have a target, plus the spread term
            loss = masked_loss(prediction, batch["target"], batch["mask"], spread_pairs, cfg.get("spread_weight", 0.0))

            # 3. backward pass and one optimiser step (training only)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))   # keeps the steps small
                optimizer.step()

            total_loss += float(loss.detach()) * len(batch["target"])
            num_days += len(batch["target"])

    return total_loss / max(num_days, 1)


def fit(model: nn.Module, train_batches: DayBatches, val_batches: DayBatches | None, cfg: dict, extra: dict,
        run_dir: Path | None = None) -> dict:
    """Train with Adam and early stopping on the validation loss.

    After every epoch the validation loss is computed. When it has not improved for `patience` epochs, training
    stops. The weights of the best epoch are put back into the model and saved as run_dir/model.pt.
    Returns {"epochs": number of epochs run, "best_val": best validation loss, "history": the loss of every epoch}."""
    dev = device(cfg.get("device"))
    num_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"  training on {dev}, {num_params:,} parameters, {len(train_batches)} batches of {train_batches.batch_days} "
          f"days per epoch", flush=True)

    # the model and the shared tensors (the zone graph, the spread pairs) on the training device
    model.to(dev)
    extra = {name: (value.to(dev) if isinstance(value, torch.Tensor) else value) for name, value in extra.items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))

    # the best validation loss so far, and a copy of the weights that reached it
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    epoch_log = []

    for epoch in range(cfg.get("epochs", 50)):
        start = time.time()

        # train on every batch, then measure the loss on the validation days
        train_loss = run_epoch(model, train_batches, dev, extra, cfg, optimizer)
        if val_batches is not None:
            val_loss = run_epoch(model, val_batches, dev, extra, cfg, None)
        else:
            val_loss = train_loss

        epoch_log.append({"epoch": epoch + 1, "train": train_loss, "val": val_loss, "seconds": round(time.time() - start, 1)})
        print(f"  epoch {epoch + 1:3d}  train {train_loss:.4f}  val {val_loss:.4f}  ({time.time() - start:.0f}s)", flush=True)

        # keep the best weights; stop when the validation loss has not improved for `patience` epochs
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.get("patience", 8):
                break

    # end with the best weights, not the last ones, and save them
    model.load_state_dict(best_weights)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_weights, run_dir / "model.pt")

    return {"epochs": len(epoch_log), "best_val": best_val_loss, "history": epoch_log}


def predict(model: nn.Module, batches, extra: dict, dev_name: str | None = None) -> np.ndarray:
    """The model output for every batch, joined along the day axis: (days, zones, 25)."""
    dev = device(dev_name)
    model.to(dev).eval()
    extra = {name: (value.to(dev) if isinstance(value, torch.Tensor) else value) for name, value in extra.items()}

    # no gradients are needed to forecast
    outputs = []
    with torch.no_grad():
        for batch in batches:
            batch = {name: values.to(dev) for name, values in batch.items()}
            outputs.append(model(batch["history"], batch["day_inputs"], extra).cpu().numpy())

    return np.concatenate(outputs)


def run_dir(name: str) -> Path:
    """runs/<name>: the forecasts and weights of a run (not in git)."""
    return ROOT / "runs" / name

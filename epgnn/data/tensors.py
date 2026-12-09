"""The arrays and tensors of the two neural networks (ZoneGAT and baseline_gru_mlp). Both prepare their data here.

Step 2 of the pipeline (epgnn.prepare) calls:
  arrays(samples, cfg)     the unscaled inputs and the target of one split
  fit_scaling(arrays)      the mean and standard deviation of every input, from the training splits only
Step 3 (epgnn.run) calls:
  to_tensors(arrays, ...)  scaled torch tensors, ordered by day, for the training loop
  to_prices(output, ...)   the model output turned back into prices in EUR/MWh
  spread_pairs(zones)      the linked zone pairs, for the spread part of the loss

Samples are ordered by zone (every day of the first zone, then the next zone). The networks want the data ordered
by day, (days, zones, ...), so that a batch holds every zone of a few delivery days: then the zone graph and the
spreads between zones can be formed inside the batch.

What the networks predict: the change from a base price, in asinh units, asinh(price) - asinh(base price)
(epgnn/data/scaling.py). The base price is the price one week earlier, or one day earlier if that is missing,
or 0 if both are missing.
"""
import numpy as np
import torch

from epgnn.data import features, samples, scaling, tables


def _by_day(num_samples: int, values: np.ndarray, zones: list[str]) -> np.ndarray:
    """Reorder an array of samples from (zones x days, ...) to (days, zones, ...)."""
    # the samples come as all days of zone 1, then all days of zone 2, ...: split them into (zones, days, ...)
    # and swap the first two axes, so that one row holds every zone of the same day
    num_days = num_samples // len(zones)
    return values.reshape(len(zones), num_days, *values.shape[1:]).swapaxes(0, 1)


def base_price(split_samples: samples.Samples) -> np.ndarray:
    """The base price of the target, (samples, 25): last week's price, else yesterday's, else 0."""
    lags = samples.day_inputs(split_samples, ["price_lag168", "price_lag24"])
    last_week, yesterday = lags[:, :, 0], lags[:, :, 1]

    base = np.where(np.isnan(last_week), yesterday, last_week)
    return np.where(np.isnan(base), 0.0, base).astype("float32")


def arrays(split_samples: samples.Samples, cfg: dict) -> dict:
    """The unscaled inputs and the target of one split, as epgnn.prepare saves them:

      history      (samples, window, history columns)   the last `history_window` hours up to the cutoff
      day_inputs   (samples, 25, day columns)           the inputs of every hour of day D (the config's feature set)
      day_columns  (day columns,)                       the names of those columns
      base_price   (samples, 25)                        the price the target is measured from
      target       (samples, 25)                        asinh(price) - asinh(base price); 0 where there is none
      target_mask  (samples, 25)                        True where the target exists

    Reads the config keys feature_set (default "own") and history_window (default 168)."""
    # the target: the change from the base price; it is missing where the price or the base price is
    base = base_price(split_samples)
    target = scaling.residual_target(split_samples.y, base)
    target_mask = split_samples.mask & np.isfinite(target)

    # the input columns of day D, from the config's feature set
    day_columns = features.day_d_columns(cfg.get("feature_set", "own"))

    return {
        "history": samples.history(split_samples, features.HISTORY, cfg.get("history_window", 168)),
        "day_inputs": samples.day_inputs(split_samples, day_columns),
        "day_columns": np.array(day_columns),
        "base_price": base,
        "target": np.where(target_mask, target, 0.0).astype("float32"),
        "target_mask": target_mask,
    }


def fit_scaling(fit_arrays: list[dict]) -> dict:
    """The mean and standard deviation of every history column and day-D column, over the training splits only
    (never validation or test, which would leak information from the future)."""
    stats = {}
    for name in ("history", "day_inputs"):
        # all training splits together (pretrain and train), one mean and standard deviation per column
        scaler = scaling.ZScaler().fit(np.concatenate([arrays[name] for arrays in fit_arrays]))
        stats[f"{name}_mean"], stats[f"{name}_std"] = scaler.mean, scaler.std
    return stats


def to_tensors(split_arrays: dict, stats: dict, zones: list[str]) -> dict:
    """The tensors of one prepared split, scaled and ordered by day, as the training loop reads them:
      history     (days, zones, window, history columns)
      day_inputs  (days, zones, 25, day columns)
      target      (days, zones, 25)
      mask        (days, zones, 25)
    A missing input becomes 0 after scaling (the column's average)."""
    # scale the inputs with the statistics of the training splits (the same for every split)
    tensors = {}
    for name in ("history", "day_inputs"):
        scaler = scaling.ZScaler.from_stats(stats[f"{name}_mean"], stats[f"{name}_std"])
        tensors[name] = scaler.transform(split_arrays[name])

    # the target is already in model units; the mask says which hours count in the loss
    tensors["target"] = split_arrays["target"]
    tensors["mask"] = split_arrays["target_mask"]

    # reorder from (zone, day) samples to (days, zones, ...) and turn into torch tensors
    num_samples = len(split_arrays["zone"])
    return {name: torch.as_tensor(_by_day(num_samples, values, zones)) for name, values in tensors.items()}


def to_prices(output: np.ndarray, split_arrays: dict) -> np.ndarray:
    """Model output for one split, (days, zones, 25) in asinh units, back to prices (samples, 25) in EUR/MWh,
    in the order of the samples (by zone)."""
    # back from (days, zones, hours) to one row per (zone, day) sample, as the samples are ordered
    output = output.swapaxes(0, 1).reshape(len(split_arrays["zone"]), samples.NUM_HOURS)

    # undo the target transform: add the change to the base price, back in EUR/MWh
    return scaling.residual_to_price(output, split_arrays["base_price"]).astype("float32")


def spread_pairs(zones: list[str]) -> torch.Tensor:
    """The linked zone pairs, each pair once: (2, number of pairs) zone positions."""
    # every interconnector once (from_zone < to_zone), between the zones of this run
    position = {zone: i for i, zone in enumerate(zones)}
    links = tables.edge_pairs()
    links = links[links.from_zone.isin(position) & links.to_zone.isin(position) & (links.from_zone < links.to_zone)]
    pairs = [[position[zone] for zone in links.from_zone], [position[zone] for zone in links.to_zone]]
    return torch.as_tensor(np.array(pairs, dtype="int64"))

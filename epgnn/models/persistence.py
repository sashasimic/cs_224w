"""Checkpoint 1a: weekly persistence. Forecast for hour h of day D = price at the same hour of D-7."""
import numpy as np

from epgnn.data import samples as S


# ---- step 2 (epgnn.prepare): nothing beyond the samples, which already hold the price one week earlier ----
PREPARE_FAMILY = "persistence"
PREPARE_KEYS: tuple[str, ...] = ()


def prepare(cfg: dict, s: S.Samples) -> dict[str, np.ndarray]:
    return {}


# ---- step 3 (epgnn.run) ----
def run(cfg: dict, data: dict) -> dict[str, np.ndarray]:
    return {split: data["splits"][split]["lag168"] for split in cfg["eval_splits"]}

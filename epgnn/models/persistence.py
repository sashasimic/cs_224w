"""baseline_persistence: weekly persistence, the simplest forecast.

The forecast for an hour of day D is the price in the same hour one week earlier (D-7). Every other run is also
scored against it (rel_mae in epgnn/evaluation/metrics.py: 1.0 means as good as persistence, lower is better).
"""
import numpy as np

from epgnn.data import samples


# ---- Step 2 of the pipeline (epgnn.prepare): nothing extra, the prepared samples already hold last week's price ----
PREPARE_FAMILY = "persistence"
PREPARE_KEYS: tuple[str, ...] = ()


def prepare(cfg: dict, split_samples: samples.Samples) -> dict[str, np.ndarray]:
    """No inputs beyond the samples: epgnn.prepare already keeps the price one week earlier (lag168)."""
    return {}


# ---- Step 3 of the pipeline (epgnn.run): the forecast ----
def run(cfg: dict, data: dict) -> tuple[dict[str, np.ndarray], dict]:
    """The price one week earlier, for every eval split. Returns ({split: prices (samples, 25)}, {})."""
    forecasts = {split: data["splits"][split]["lag168"] for split in cfg["eval_splits"]}
    return forecasts, {}

"""The target transform (asinh) and the input scaling (z-scores, fitted on the training splits only)."""
import numpy as np

ASINH_SCALE = 50.0   # EUR/MWh: asinh(price / 50) is almost linear below 50 EUR/MWh and grows like a log above


def to_asinh(price: np.ndarray) -> np.ndarray:
    """Price in EUR/MWh -> asinh(price / 50). This squeezes price spikes and keeps the sign of negative prices."""
    return np.arcsinh(price / ASINH_SCALE)


def from_asinh(value: np.ndarray) -> np.ndarray:
    """The inverse of to_asinh: back to EUR/MWh."""
    return np.sinh(value) * ASINH_SCALE


def residual_target(price: np.ndarray, base: np.ndarray) -> np.ndarray:
    """What the neural networks predict: asinh(price) - asinh(base price), the change from (usually) last week's price."""
    return to_asinh(price) - to_asinh(base)


def residual_to_price(change: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The inverse of residual_target: a predicted change back to a price in EUR/MWh."""
    return from_asinh(change + to_asinh(base))


class ZScaler:
    """Scales every input column to mean 0 and standard deviation 1 (a z-score), ignoring missing values.
    Fitted on the training splits only, then applied to every split."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    @classmethod
    def from_stats(cls, mean: np.ndarray, std: np.ndarray) -> "ZScaler":
        """A scaler from saved statistics (epgnn.prepare keeps them in prepared/<name>/scaling.npz)."""
        scaler = cls()
        scaler.mean, scaler.std = mean, std
        return scaler

    def fit(self, values: np.ndarray) -> "ZScaler":
        """The mean and standard deviation of every column (the last axis), ignoring NaN."""
        # one row per (sample, hour), one column per input
        rows = values.reshape(-1, values.shape[-1])

        # missing values are left out; the 1e-6 keeps a column that never changes from dividing by zero
        self.mean = np.nanmean(rows, axis=0)
        self.std = np.nanstd(rows, axis=0) + 1e-6
        return self

    def transform(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """(values - mean) / std as float32. Missing values become `fill` (0, the column's mean)."""
        assert self.mean is not None and self.std is not None, "fit first"
        scaled = (values - self.mean) / self.std

        # a missing value becomes `fill`; 0 is the column's average after scaling, so it adds no signal
        return np.where(np.isnan(scaled), fill, scaled).astype("float32")

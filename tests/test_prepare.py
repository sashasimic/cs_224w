"""Step 2 of the pipeline (epgnn.prepare): the arrays it saves are exactly what the data code builds, they are read
back instead of being built again, and a config change that changes the inputs gives a new folder, so old arrays are
never used by mistake. Run from the repository root: python -m pytest tests/test_prepare.py
"""
import numpy as np
import pytest

from epgnn import prepare
from epgnn.data import samples, tensors

ZONES = ["FR", "BE", "NL"]
CONFIG = {"model": "gat", "feature_set": "own_asof+engineered+jao_lag24+ws_lag24+gfs", "history_window": 168,
          "zones": ZONES, "fit_splits": ["train"], "eval_splits": ["val"]}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """The prepared data of CONFIG, in a temporary folder."""
    monkeypatch.setattr(prepare, "PREPARED", tmp_path)
    return prepare.load(CONFIG)


def test_prepared_arrays_equal_a_fresh_build(prepared):
    """The arrays saved in prepared/ (the samples, last week's price, the model inputs and the input scaling) are
    exactly what the data code builds from scratch."""
    for split in ("train", "val"):
        split_samples = samples.build(split, ZONES)
        saved = prepared["splits"][split]

        # the samples and last week's price
        for field in samples.FIELDS:
            np.testing.assert_array_equal(saved[field], np.asarray(getattr(split_samples, field)).astype(saved[field].dtype))
        np.testing.assert_array_equal(saved["lag168"], samples.day_inputs(split_samples, ["price_lag168"])[:, :, 0])

        # the model's inputs
        for name, values in tensors.arrays(split_samples, CONFIG).items():
            np.testing.assert_array_equal(saved[name], values)

    # the input scaling, from the training split
    fresh = tensors.fit_scaling([tensors.arrays(samples.build("train", ZONES), CONFIG)])
    for name, values in fresh.items():
        np.testing.assert_array_equal(prepared["scaling"][name], values)


def test_prepared_data_is_read_back_not_rebuilt(prepared, monkeypatch):
    """A second load of the same config reads the folder on disk; building the data again fails the test."""
    def fail(cfg):
        """Stands in for prepare.prepare: fails the test if it is called."""
        raise AssertionError("the prepared data was built again although it is on disk and up to date")
    monkeypatch.setattr(prepare, "prepare", fail)

    again = prepare.load(CONFIG)
    assert again["folder"] == prepared["folder"]


def test_a_config_change_gives_a_new_folder(prepared):
    """Changing a setting the data depends on (history_window, fit_splits) gives a new folder name, so old arrays are
    never read by mistake; a setting that does not change the data (epochs) keeps the same folder."""
    folder_name = prepared["folder"].name
    assert prepare.describe({**CONFIG, "history_window": 24})[0] != folder_name
    assert prepare.describe({**CONFIG, "fit_splits": ["pretrain", "train"]})[0] != folder_name
    assert prepare.describe({**CONFIG, "epochs": 3})[0] == folder_name          # not an input: the same data

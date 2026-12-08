"""epgnn.prepare (step 2): the arrays it keeps on disk are exactly what the data code builds, they are read back
instead of rebuilt, and a config change that alters the inputs gives a new folder, so stale arrays are never used."""
import numpy as np
import pytest

from epgnn import prepare as P
from epgnn.data import samples as S
from epgnn.data import tensors as TS

ZONES = ["FR", "BE", "NL"]
GAT = {"model": "gat", "feature_set": "own_asof+engineered+jao_lag24+ws_lag24+gfs", "history_window": 168,
       "zones": ZONES, "fit_splits": ["train"], "eval_splits": ["val"]}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PREPARED", tmp_path)
    return P.load(GAT)


def test_prepared_arrays_equal_a_fresh_build(prepared):
    for sp in ("train", "val"):
        s = S.build(sp, ZONES)
        a = prepared["splits"][sp]
        for f in P.SAMPLE_FIELDS:
            np.testing.assert_array_equal(a[f], np.asarray(getattr(s, f)).astype(a[f].dtype))
        np.testing.assert_array_equal(a["lag168"], S.day_inputs(s, ["price_lag168"])[:, :, 0])
        for k, v in TS.arrays(s, GAT).items():
            np.testing.assert_array_equal(a[k], v)
    fresh = TS.fit_scaling([TS.arrays(S.build("train", ZONES), GAT)])
    for k, v in fresh.items():
        np.testing.assert_array_equal(prepared["scaling"][k], v)


def test_prepared_data_is_read_back_not_rebuilt(prepared, monkeypatch):
    def fail(cfg):
        raise AssertionError("prepared data was rebuilt although it is on disk and up to date")
    monkeypatch.setattr(P, "prepare", fail)
    again = P.load(GAT)
    assert again["folder"] == prepared["folder"]


def test_a_config_change_gives_a_new_folder(prepared):
    assert P.describe({**GAT, "history_window": 24})[0] != prepared["folder"].name
    assert P.describe({**GAT, "fit_splits": ["pretrain", "train"]})[0] != prepared["folder"].name
    assert P.describe({**GAT, "epochs": 3})[0] == prepared["folder"].name          # not an input: same data

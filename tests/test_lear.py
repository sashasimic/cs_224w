"""epgnn.lear on synthetic grids: day shifts, the naive ladder, and that LEAR fits only on its window."""
import numpy as np

from epgnn import lear as LR


def test_shift_moves_days_forward():
    a = np.arange(2 * 5 * 24, dtype=float).reshape(2, 5, 24)
    s = LR.shift(a, 2)
    assert np.isnan(s[:, :2]).all()
    np.testing.assert_array_equal(s[:, 2:], a[:, :3])


def test_similar_day_uses_d7_on_mon_sat_sun():
    D = 21
    P = np.tile(np.arange(D, dtype=float)[None, :, None], (1, 1, 24))       # price = day index
    dow = np.arange(D) % 7                                                 # day 0 is a Monday
    sim = LR.naive(P, dow)["similar day (Mon/Sat/Sun: D-7, else D-1)"]
    assert sim[0, 14, 0] == 7                                              # Monday -> D-7
    assert sim[0, 15, 0] == 14                                             # Tuesday -> D-1


def test_lear_beats_persistence_on_a_mean_reverting_process_and_predicts_only_its_window():
    rng = np.random.default_rng(0)
    Z, D = 2, 400
    P = np.empty((Z, D, 24))
    P[:, 0] = 50 + rng.normal(0, 5, (Z, 24))
    for d in range(1, D):                                                  # AR(1) around 50: E[P_d] = 50 + 0.6 (P_d-1 - 50)
        P[:, d] = 50 + 0.6 * (P[:, d - 1] - 50) + rng.normal(0, 5, (Z, 24))
    L = np.full((Z, D, 24), np.nan)                                        # no load: block skipped
    dow = np.arange(D) % 7
    out = LR.lear(P, L, dow, fit=(10, 299), pred=(300, 399))
    assert np.isnan(out[:, :300]).all()
    err = np.abs(out[:, 300:] - P[:, 300:]).mean()
    naive = np.abs(LR.shift(P, 1)[:, 300:] - P[:, 300:]).mean()
    assert np.isfinite(out[:, 300:]).all()
    assert err < 0.95 * naive                                              # shrinks towards the mean, unlike D-1

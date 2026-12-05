"""The blocks of a walk-forward refit run (epgnn.recalibrate) are laid out as the protocol says.
Run from the repository root: python -m pytest tests/test_recalibrate.py

  1. the blocks cover every day of the period exactly once, in order
  2. each block's model sees only days before the block: its window ends the day before and is window_days long
  3. the window is split into fit days and stop days without overlap; "tail" holds out the last days,
     "random" holds out the same positions of the window in every block, spread over the whole window
  4. a split given as a set of days (epgnn.splits.override) yields exactly those days
"""
from datetime import date, timedelta

from epgnn import splits
from epgnn.data import samples as S
from epgnn.recalibrate import blocks

RC = {"first_day": "2020-01-01", "last_day": "2021-12-31", "step_days": 30, "window_days": 1440, "val_days": 365}
D = date.fromisoformat


def test_blocks_cover_the_period_once() -> None:
    b = blocks(RC)
    assert len(b) == 25 and b[0]["test"] == ["2020-01-01", "2020-01-30"] and b[-1]["test"] == ["2021-12-21", "2021-12-31"]
    days = []
    for x in b:
        a, z = D(x["test"][0]), D(x["test"][1])
        days += [a + timedelta(days=i) for i in range((z - a).days + 1)]
    assert days == [D("2020-01-01") + timedelta(days=i) for i in range(731)]


def test_a_model_sees_only_days_before_its_block() -> None:
    for pick in ("random", "tail"):
        b = blocks({**RC, "val_pick": pick})
        assert b[0]["window"] == ["2016-01-22", "2019-12-31"] and b[-1]["window"] == ["2018-01-11", "2021-12-20"]
        for x in b:
            a, w0, w1 = D(x["test"][0]), D(x["window"][0]), D(x["window"][1])
            assert w1 == a - timedelta(days=1) and (a - w0).days == 1440
            fit, stop = set(x["fit_days"]), set(x["stop_days"])
            assert len(fit) == 1075 and len(stop) == 365 and not fit & stop
            assert fit | stop == {(w0 + timedelta(days=i)).isoformat() for i in range(1440)}
            assert max(fit | stop) < x["test"][0]


def test_tail_and_random_hold_out_different_days() -> None:
    tail, rnd = blocks({**RC, "val_pick": "tail"}), blocks({**RC, "val_pick": "random"})
    assert tail[0]["stop_days"][0] == "2019-01-01" and tail[0]["stop_days"][-1] == "2019-12-31"     # the last 365 days
    assert tail[0]["fit_days"][-1] == "2018-12-31"
    pos = lambda x: [(D(d) - D(x["window"][0])).days for d in x["stop_days"]]
    assert pos(rnd[0]) == pos(rnd[7]) == pos(rnd[-1])                # the same positions of the window every block
    assert min(pos(rnd[0])) < 100 and max(pos(rnd[0])) > 1340        # spread over the whole window
    assert rnd[0]["fit_days"][-1] >= "2019-12-25"                    # so the weights also learn from the latest days


def test_a_split_given_as_days() -> None:
    before = splits.splits()
    try:
        splits.override({"test": ["2020-01-01", "2020-01-30"]}, days={"val": ["2019-03-02", "2018-11-20", "2019-07-15"]})
        assert S.days_of("val") == ["2018-11-20", "2019-03-02", "2019-07-15"]
        assert len(S.days_of("test")) == 30 and splits.day_set("test") is None
    finally:
        splits.override(None)
    assert splits.splits() == before and splits.day_set("val") is None

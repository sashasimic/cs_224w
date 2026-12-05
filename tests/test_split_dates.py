"""split_dates in a run config moves the named splits for that run only.
Run from the repository root: python -m pytest tests/test_split_dates.py
"""
import datetime

import pytest

from epgnn import splits
from epgnn.data import samples as S


def test_override_moves_a_split_and_clears() -> None:
    before = splits.splits()
    try:
        got = splits.override({"val": [datetime.date(2019, 1, 1), "2019-12-31"]})     # YAML gives dates, JSON strings
        assert got == {"val": ["2019-01-01", "2019-12-31"]}
        assert splits.splits()["val"] == ("2019-01-01", "2019-12-31") and splits.splits()["test"] == before["test"]
        days = S.days_of("val")
        assert days[0] == "2019-01-01" and days[-1] == "2019-12-31" and len(days) == 365
        with pytest.raises(ValueError):
            splits.override({"val": ["2019-12-31", "2019-01-01"]})
    finally:
        splits.override(None)
    assert splits.splits() == before

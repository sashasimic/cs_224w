"""The chronological split, read from configs/splits.json. epgnn.data.samples filters by delivery day (Brussels time).

The tables are kept whole. Their `split` column is the same labelling written when they were built, but the
config file is the source of truth, so the split can change without a rebuild.
"""
import json
from functools import lru_cache

from epgnn.data.paths import ROOT

CONFIG = ROOT / "configs" / "splits.json"


@lru_cache(maxsize=1)                                   # read once per process
def _cfg() -> dict:
    """configs/splits.json, read once."""
    return json.loads(CONFIG.read_text())


def splits() -> dict[str, tuple[str, str]]:
    """{name: (first_day, last_day)} inclusive, as YYYY-MM-DD."""
    return {name: (dates[0], dates[1]) for name, dates in _cfg()["splits"].items()}

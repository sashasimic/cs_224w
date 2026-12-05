"""The chronological split, read from configs/splits.json. Loaders filter by delivery day (Brussels time).

Tables are kept whole; the `split` column in zone_nodes_hourly / zone_edges_hourly is the same labelling
written at build time, but the config file is the source of truth so the split can change without a rebuild.
"""
import json
from functools import lru_cache

import pandas as pd

from epgnn.paths import ROOT

CONFIG = ROOT / "configs" / "splits.json"


@lru_cache(maxsize=1)
def _cfg() -> dict:
    return json.loads(CONFIG.read_text())


_OVERRIDE: dict[str, tuple[str, str]] = {}
_DAYS: dict[str, frozenset[str]] = {}


def override(dates: dict | None, days: dict | None = None) -> dict[str, list[str]]:
    """Give named splits other date ranges for this process only: {name: [first_day, last_day]}. For a run
    on another period than the project's (config key split_dates, applied by epgnn.run), e.g. to repeat a
    paper's train / validation / test years. configs/splits.json is not touched; None or {} clears it.
    `days` makes a split an explicit set of delivery days, which need not be consecutive: {name: [day, ...]}
    (epgnn.recalibrate uses it for validation days drawn at random from a window).
    Returns the ranges as strings, the form that goes into the results file."""
    _OVERRIDE.clear()
    _DAYS.clear()
    clean = {str(k): [str(v[0])[:10], str(v[1])[:10]] for k, v in (dates or {}).items()}
    for k, (a, b) in clean.items():
        if not (len(a) == len(b) == 10 and a <= b):
            raise ValueError(f"split_dates {k}: expected [first_day, last_day] as YYYY-MM-DD, got {[a, b]}")
        _OVERRIDE[k] = (a, b)
    for k, ds in (days or {}).items():
        ds = sorted(str(x)[:10] for x in ds)
        if not ds:
            raise ValueError(f"split {k}: no days")
        _DAYS[str(k)], _OVERRIDE[str(k)] = frozenset(ds), (ds[0], ds[-1])
    return clean


def day_set(split: str) -> frozenset[str] | None:
    """The explicit days of a split set with override(days=...), or None when the split is a date range."""
    return _DAYS.get(split)


def splits() -> dict[str, tuple[str, str]]:
    """{name: (first_day, last_day)} inclusive, as YYYY-MM-DD."""
    return {**{k: (v[0], v[1]) for k, v in _cfg()["splits"].items()}, **_OVERRIDE}


def train_all() -> tuple[str, str]:
    a, b = _cfg()["train_all"]
    return a, b


def split_of(delivery_day: pd.Series) -> pd.Series:
    """Label each delivery day (YYYY-MM-DD string or date) with its split; NaN outside all splits."""
    d = pd.to_datetime(delivery_day)
    out = pd.Series(pd.NA, index=d.index, dtype="string")
    for name, (a, b) in splits().items():
        out = out.mask((d >= a) & (d <= b), name)
    return out

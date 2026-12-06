"""The rule of scripts/datasets/build_entsoe_generation_outages.py on a hand-made example: an hour counts an outage only
through the newest record version published by 10:00 UTC on the day before its delivery day (a Brussels calendar day).
Run from the repository root: python -m pytest tests/test_outage_build.py

One plant P of 1000 MW with two units, U1 (600 MW) and U2 (400 MW), January 2026 (Brussels is UTC+1):
  A  U1 planned, version 1 published 1 Jan: out 10 Jan 00:00 to 20 Jan 00:00 UTC. Version 2, published 19 Jan 12:00 UTC
     (after the cutoff for delivery day 20 Jan), prolongs it to 25 Jan 00:00.
  B  U2 planned, version 1 published 1 Jan: out 12 to 14 Jan. Version 2, published 5 Jan, withdraws it.
  C  U2 forced, published 22 Jan 15:00 UTC, an hour after it began: out 22 Jan 14:00 to 24 Jan 00:00 UTC.
  D  the plant itself, planned, published 1 Jan: 500 MW available (500 lost) on 11 Jan, while U1 (600) is out too.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_outages", ROOT / "scripts" / "datasets" / "build_entsoe_generation_outages.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

T = lambda s: pd.Timestamp(s, tz="UTC")                                    # noqa: E731
ROWS = [  # idc, ver, start, end, status, type, asset, asset type, available MW, published
    (1, 1, "2026-01-10 00:00", "2026-01-20 00:00", "Active", "Planned", "U1", "GENERATION", 0.0, "2026-01-01 08:00"),
    (1, 2, "2026-01-10 00:00", "2026-01-25 00:00", "Active", "Planned", "U1", "GENERATION", 0.0, "2026-01-19 12:00"),
    (2, 1, "2026-01-12 00:00", "2026-01-14 00:00", "Active", "Planned", "U2", "GENERATION", 0.0, "2026-01-01 08:00"),
    (2, 2, "2026-01-12 00:00", "2026-01-14 00:00", "Withdrawn", "Planned", "U2", "GENERATION", 0.0, "2026-01-05 09:00"),
    (3, 1, "2026-01-22 14:00", "2026-01-24 00:00", "Active", "Forced", "U2", "GENERATION", 0.0, "2026-01-22 15:00"),
    (4, 1, "2026-01-11 00:00", "2026-01-12 00:00", "Active", "Planned", "P", "PRODUCTION", 500.0, "2026-01-01 08:00"),
]
MASTER = pd.DataFrame({"GenerationUnitCode": ["U1", "U2"], "GenerationUnitInstalledCapacity[MW]": [600.0, 400.0],
                       "ProductionUnitCode": ["P", "P"], "ProductionUnitInstalledCapacity[MW]": [1000.0, 1000.0]})


def _series() -> dict[str, pd.Series]:
    d = pd.DataFrame(ROWS, columns=["idc", "ver", "s", "e", "status", "type", "asset", "atype", "avail", "pub"])
    for c in ("s", "e", "pub"):
        d[c] = pd.to_datetime(d[c], utc=True)
    d["a"], d["area"], d["fuel"] = 0, "X", "Nuclear"
    for c in ("status", "type", "asset", "atype", "area", "fuel"):
        d[c] = d[c].astype("category")
    out = B.area_series(B.prepare(d, MASTER))
    return {k: pd.Series(v, index=B.HOURS) for k, v in out.items() if isinstance(v, np.ndarray)}


def test_cutoff_arithmetic() -> None:
    # published at 10:00 sharp on 14 Jan: the cutoff for delivery day 15 Jan sees it; one second later, only day 16 does
    pub = pd.Series([T("2026-01-14 10:00:00"), T("2026-01-14 10:00:01"), T("2026-01-13 23:00")])
    assert list(B.first_day_knowing(pub)) == [pd.Timestamp("2026-01-15"), pd.Timestamp("2026-01-16"), pd.Timestamp("2026-01-15")]
    # a Brussels day starts at 23:00 UTC in winter and 22:00 UTC in summer
    mid = B.brussels_midnight_utc(pd.Series([pd.Timestamp("2026-01-15"), pd.Timestamp("2026-07-15")]))
    assert list(mid) == [T("2026-01-14 23:00"), T("2026-07-14 22:00")]


def test_a_prolongation_published_after_the_cutoff_is_not_known_yet() -> None:
    s = _series()
    k, f = s["known"], s["final"]
    assert k[T("2026-01-15 12:00")] == 600 and f[T("2026-01-15 12:00")] == 600          # version 1, as planned
    # delivery day 20 Jan runs from 19 Jan 23:00 UTC; its cutoff (19 Jan 10:00) is before version 2 (19 Jan 12:00)
    assert k[T("2026-01-19 23:00")] == 600                                               # still inside version 1's interval
    assert (k[T("2026-01-20 00:00"):T("2026-01-20 22:00")] == 0).all()                   # version 1 said: back at 00:00
    assert (f[T("2026-01-20 00:00"):T("2026-01-20 22:00")] == 600).all()                 # what turned out: still out
    # delivery day 21 Jan (from 20 Jan 23:00 UTC): its cutoff has seen version 2
    assert (k[T("2026-01-20 23:00"):T("2026-01-22 13:00")] == 600).all()
    assert k[T("2026-01-25 00:00")] == 0 and f[T("2026-01-25 00:00")] == 0


def test_a_withdrawn_record_counts_for_nothing() -> None:
    s = _series()
    assert (s["known"][T("2026-01-12 00:00"):T("2026-01-13 23:00")] == 600).all()        # only U1 (record A); B was withdrawn on 5 Jan
    assert (s["final"][T("2026-01-12 00:00"):T("2026-01-13 23:00")] == 600).all()


def test_a_forced_outage_is_seen_from_the_first_cutoff_after_its_publication() -> None:
    s = _series()
    k, f, forced = s["known"], s["final"], s["forced"]
    # it began 22 Jan 14:00 and was published 15:00: the cutoffs of delivery days 22 and 23 Jan (21 and 22 Jan 10:00) missed it
    assert (k[T("2026-01-22 14:00"):T("2026-01-23 22:00")] == 600).all()                 # U1 alone
    assert (f[T("2026-01-22 14:00"):T("2026-01-23 22:00")] == 1000).all()                # in fact both units were out
    # delivery day 24 Jan starts 23 Jan 23:00 UTC; its cutoff (23 Jan 10:00) has it, and it ends at 24 Jan 00:00
    assert k[T("2026-01-23 23:00")] == 1000 and forced[T("2026-01-23 23:00")] == 400
    assert k[T("2026-01-24 00:00")] == 600 and forced[T("2026-01-24 00:00")] == 0


def test_plant_and_unit_records_are_not_added_twice() -> None:
    s = _series()
    # 11 Jan: the plant record says 500 MW lost, unit U1 says 600 MW lost: the plant has 600 out, not 1100
    assert (s["known"][T("2026-01-11 00:00"):T("2026-01-11 23:00")] == 600).all()
    assert (s["known_Nuclear"][T("2026-01-11 00:00"):T("2026-01-11 23:00")] == 600).all()


def test_capacities_listed_in_kw_are_read_as_mw() -> None:
    cap = B.in_mw(pd.Series([938000.0, 13068005.0, 1650.0, 2500.0]), B.MAX_UNIT_MW)
    assert np.allclose(cap, [938.0, 13.068005, 1650.0, 2500.0])

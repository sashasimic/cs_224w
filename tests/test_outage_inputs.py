"""Generation-outage inputs (epgnn.data.outages): what they are, and that a model is given the stored values.
Run from the repository root: python -m pytest tests/test_outage_inputs.py

The raw table already holds capacity out as announced by the cutoff (tests/test_outage_build.py checks that rule).
Here:
  1. every column of an hour depends on that hour and earlier hours of the raw table only
  2. the module never reads the outcome column of the raw table (what turned out)
  3. on the real tables a share is the raw MW over the reporting capacity, and Germany before the split is DE-AT-LU
  4. the week change is the difference to 168 hours earlier
  5. samples.day_inputs returns these values from the stored table, and the has: flag is 0 where a zone has no records
  6. the feature sets hold no outcome, and the columns are in the list the cross-hour layer may read
"""
import numpy as np
import pandas as pd

from epgnn.data import features as F
from epgnn.data import outages as O
from epgnn.data import samples as S
from epgnn.data import tables
from epgnn.paths import dataset_path


def _toy(seed: int = 0, hours: int = 24 * 420, zones: int = 4):
    rng = np.random.default_rng(seed)
    load = 1000 + 300 * rng.random((hours, zones))
    known = 300 * rng.random((hours, zones))
    raw = {"known": known, "forced": 0.3 * known, "nuclear": 0.5 * known, "fossil": 0.3 * known, "hydro": 0.2 * known,
           "capacity": np.full((hours, zones), 2000.0)}
    adj = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], dtype=bool)
    return raw, load, adj


def test_no_column_reads_a_later_hour() -> None:
    raw, load, adj = _toy()
    base = O.compute(raw, load, adj)
    cut = 24 * 400
    raw2 = {k: v.copy() for k, v in raw.items()}
    for k in ("known", "forced", "nuclear", "fossil", "hydro"):
        raw2[k][cut:] = 9e4
    load2 = load.copy()
    load2[cut:] = 7.0
    other = O.compute(raw2, load2, adj)
    for c in F.OUTAGES:
        assert np.array_equal(base[c][:cut], other[c][:cut], equal_nan=True), c
        assert not np.array_equal(base[c][cut:], other[c][cut:], equal_nan=True), c


def test_the_outcome_column_is_never_read() -> None:
    assert "UnavailableFinalMW" not in O.RAW.values()
    assert all("Known" in c or c == "ReportingCapacityMW" for c in O.RAW.values())


def _raw(area: str, hour: str) -> pd.Series:
    raw = pd.read_parquet(dataset_path("entsoe_generation_outages", "entsoe_generation_outages.parquet"),
                          filters=[("AreaName", "==", area), ("DeliveryHourUTC", "==", pd.Timestamp(hour, tz="UTC"))])
    assert len(raw) == 1
    return raw.iloc[0]


def _row(zone: str, hour: str) -> pd.Series:
    n = tables.nodes()
    i = int(np.flatnonzero((n.zone == zone).to_numpy() & (n.ts_utc == pd.Timestamp(hour, tz="UTC")).to_numpy())[0])
    return O.table().iloc[i]


def test_share_is_raw_mw_over_reporting_capacity_and_germany_is_spliced() -> None:
    r, x = _raw("France (FR)", "2026-01-20 12:00"), _row("FR", "2026-01-20 12:00")
    assert np.isclose(x.outage_share, r.UnavailableKnownMW / r.ReportingCapacityMW, rtol=1e-5)
    assert np.isclose(x.outage_nuclear_rel / x.outage_load_rel, r.UnavailableKnownNuclearMW / r.UnavailableKnownMW, rtol=1e-4)
    before, after = "2018-06-15 11:00", "2019-06-15 11:00"
    a, b = _raw("DE-AT-LU", before), _raw("DE-LU", after)
    assert np.isclose(_row("DE_LU", before).outage_share, a.UnavailableKnownMW / a.ReportingCapacityMW, rtol=1e-5)
    assert np.isclose(_row("DE_LU", after).outage_share, b.UnavailableKnownMW / b.ReportingCapacityMW, rtol=1e-5)


def test_week_change_is_the_difference_to_168_hours_earlier() -> None:
    n = tables.nodes()
    x = O.table()[(n.zone == "FR").to_numpy()].reset_index(drop=True)
    rel = x.outage_load_rel.to_numpy()
    want, got = rel[168:] - rel[:-168], x.outage_wk_change.to_numpy()[168:]
    ok = np.isfinite(want) & np.isfinite(got)
    assert ok.sum() > 80_000 and np.allclose(got[ok], want[ok], atol=1e-5)


def test_day_inputs_return_the_stored_values_and_the_flag() -> None:
    s = S.build("val", ["FR", "HR"])
    cols = F.FEATURE_SETS["own_asof+engineered+jao_lag24+ws_lag24+outages"]
    x = S.day_inputs(s, cols)
    n = tables.nodes()
    ser = {c: pd.Series(O.table()[c].to_numpy(), index=pd.MultiIndex.from_arrays([n.zone, n.ts_utc])) for c in F.OUTAGES}
    i = int(np.flatnonzero((s.zone == "FR") & (s.day == "2024-07-10"))[0])
    keys = pd.MultiIndex.from_arrays([np.repeat("FR", 24), pd.to_datetime(s.hours[i, :24], utc=True)])
    for c in F.OUTAGES:                                                 # the stored table is the fresh calculation
        assert np.array_equal(x[i, :24, cols.index(c)], ser[c].reindex(keys).to_numpy(), equal_nan=True), c
    flag = cols.index(F.HAS + "outage_load_rel")
    hr = int(np.flatnonzero((s.zone == "HR") & (s.day == "2024-07-10"))[0])
    assert (x[i, :24, flag] == 1).all() and (x[hr, :24, flag] == 0).all()   # Croatia has no outage records
    assert np.isnan(x[hr, :24, cols.index("outage_load_rel")]).all()


def test_feature_sets_and_the_list_for_the_cross_hour_layer() -> None:
    for name in ("own_asof+engineered+outages", "own_asof+engineered+jao_lag24+outages",
                 "own_asof+engineered+jao_lag24+ws_lag24+outages", "own_asof+engineered+jao_lag24+ws_day+outages"):
        cols = F.day_d_columns(name)
        assert len(cols) == len(set(cols)) and set(F.OUTAGES + F.OUTAGES_HAS) <= set(cols), name
    assert set(F.OUTAGES + F.OUTAGES_HAS) <= set(F.ENGINEERED_AT_CUTOFF)
    assert not set(F.OUTAGES) & set(F.LAG24_COLUMNS)                    # nothing lagged by 24 hours in them

#!/usr/bin/env python
"""Build the dataset entsoe_wind_solar_forecast from the API cache, in the layout of the project's raw ENTSO-E tables.

    scripts/datasets/build_entsoe_wind_solar_forecast.py             # needs every piece of the download in the cache
    scripts/datasets/build_entsoe_wind_solar_forecast.py --partial   # whatever is cached so far, written under tmp/ only

Input: tmp/entsoe_cache/wind_solar_forecast/, written by
    scripts/datasets/pull_entsoe_extra.py --dataset wind_solar_forecast --no-write
(one answer per area and calendar year; an answer of "no data" is a file ending in .empty).

Output:
  staging/entsoe_wind_solar_forecast/entsoe_wind_solar_forecast.parquet and .md   what `datasets.py push` uploads
  tmp/entsoe_wind_solar_forecast_build/issue_log_v1.0.csv, area_summary_v1.0.csv, flagged_values_v1.0.csv

Layout: that of entsoe_load_forecast v1.0. One row per source area and UTC hour over the project's hour grid
(2016-01-01 00:00 to 2026-10-31 22:00 UTC), areas named by the same AreaCode / AreaName / AreaTypeCode, values in MW,
nothing filled. Differences, all forced by the source:
  - three value columns (solar, wind onshore, wind offshore) instead of one;
  - CoverageMinutes is the largest coverage among the three types and SourceRecordCount their sum; a type's value is
    present only when that type covers all 60 minutes of the hour;
  - the API gives no update time, so SourceUpdateTimeMinUTC / MaxUTC are empty;
  - zero is a normal value here (night, calm), so the screen flags negative and extreme values only.
The rules are spelled out in the doc this script writes next to the table.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pull_entsoe_extra as P  # noqa: E402  (the list of requested pieces)

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "tmp" / "entsoe_cache" / "wind_solar_forecast"
SIDE = ROOT / "tmp" / "entsoe_wind_solar_forecast_build"
NAME, VERSION, PREFIX = "entsoe_wind_solar_forecast", "v1.0", "WSF"
HOURS = pd.date_range("2016-01-01 00:00", "2026-10-31 22:00", freq="h", tz="UTC")     # the grid of the other raw tables
PULL_START, PULL_END = pd.Timestamp("2016-01-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
TYPES = {"solar": "SolarForecastMW", "wind_onshore": "WindOnshoreForecastMW", "wind_offshore": "WindOffshoreForecastMW"}
LABEL = {"solar": "Solar", "wind_onshore": "Wind Onshore", "wind_offshore": "Wind Offshore"}
EXTREME_FACTOR, EXTREME_Q = 5.0, 0.99        # flagged: a value above 5 x the area's 99th percentile of positive values
#   (5 x as in the load table's screen; 2 x would flag real fleet growth: Latvia's onshore wind reaches 2.9 x)
FLAT_HOURS, ZERO_HOURS = 24, 72              # warnings: one positive value for 24+ hours, zero for 72+ hours
NOTE = {15: "Duration-weighted mean of four 15-minute forecasts (MW).", 30: "Duration-weighted mean of two 30-minute forecasts (MW).", 60: ""}
PERIODS = {"fit 2016-01 to 2024-03": ("2016-01-01", "2024-04-01"), "validation 2024-04 to 2025-03": ("2024-04-01", "2025-04-01"),
           "test 2025-04 to 2026-09": ("2025-04-01", "2026-10-01")}

# request code (pull_entsoe_extra) -> AreaCode, AreaName, AreaTypeCode exactly as in entsoe_load_forecast / entsoe_prices
AREAS = {
    "AT": ("10YAT-APG------L", "Austria (AT)", "BZN/CTA/CTY"), "BA": ("10YBA-JPCC-----D", "Bosnia and Herz. (BA)", "BZN/CTA/CTY"),
    "BE": ("10YBE----------2", "Belgium (BE)", "BZN/CTA/CTY"), "BG": ("10YCA-BULGARIA-R", "Bulgaria (BG)", "BZN/CTA/CTY"),
    "CH": ("10YCH-SWISSGRIDZ", "Switzerland (CH)", "BZN/CTA/CTY"), "CZ": ("10YCZ-CEPS-----N", "Czech Republic (CZ)", "BZN/CTA/CTY"),
    "DE_LU": ("10Y1001A1001A82H", "DE-LU", "BZN"), "DK_1": ("10YDK-1--------W", "DK1", "BZN"), "DK_2": ("10YDK-2--------M", "DK2", "BZN"),
    "EE": ("10Y1001A1001A39I", "Estonia (EE)", "BZN/CTA/CTY"), "ES": ("10YES-REE------0", "Spain (ES)", "BZN/CTA/CTY"),
    "FI": ("10YFI-1--------U", "Finland (FI)", "BZN/CTA/CTY"), "FR": ("10YFR-RTE------C", "France (FR)", "BZN/CTA/CTY"),
    "GB": ("10YGB----------A", "GB", "BZN/CTA"), "GR": ("10YGR-HTSO-----Y", "Greece (GR)", "BZN/CTA/CTY"),
    "HR": ("10YHR-HEP------M", "Croatia (HR)", "BZN/CTA/CTY"), "HU": ("10YHU-MAVIR----U", "Hungary (HU)", "BZN/CTA/CTY"),
    "IE_SEM": ("10Y1001A1001A59C", "IE(SEM)", "BZN"), "IT_CALA": ("10Y1001C--00096J", "IT-Calabria", "BZN"),
    "IT_CNOR": ("10Y1001A1001A70O", "IT-Centre-North", "BZN"), "IT_CSUD": ("10Y1001A1001A71M", "IT-Centre-South", "BZN"),
    "IT_NORD": ("10Y1001A1001A73I", "IT-North", "BZN"), "IT_SARD": ("10Y1001A1001A74G", "IT-Sardinia", "BZN"),
    "IT_SICI": ("10Y1001A1001A75E", "IT-Sicily", "BZN"), "IT_SUD": ("10Y1001A1001A788", "IT-South", "BZN"),
    "LT": ("10YLT-1001A0008Q", "Lithuania (LT)", "BZN/CTA/CTY"), "LV": ("10YLV-1001A00074", "Latvia (LV)", "BZN/CTA/CTY"),
    "ME": ("10YCS-CG-TSO---S", "Montenegro (ME)", "BZN/CTA/CTY"), "MK": ("10YMK-MEPSO----8", "North Macedonia (MK)", "BZN/CTA/CTY"),
    "NL": ("10YNL----------L", "Netherlands (NL)", "BZN/CTA/CTY"), "NO_1": ("10YNO-1--------2", "NO1", "BZN"),
    "NO_2": ("10YNO-2--------T", "NO2", "BZN"), "NO_3": ("10YNO-3--------J", "NO3", "BZN"), "NO_4": ("10YNO-4--------9", "NO4", "BZN"),
    "NO_5": ("10Y1001A1001A48H", "NO5", "BZN"), "PL": ("10YPL-AREA-----S", "Poland (PL)", "BZN/CTA/CTY"),
    "PT": ("10YPT-REN------W", "Portugal (PT)", "BZN/CTA/CTY"), "RO": ("10YRO-TEL------P", "Romania (RO)", "BZN/CTA/CTY"),
    "RS": ("10YCS-SERBIATSOV", "Serbia (RS)", "BZN/CTA/CTY"), "SE_1": ("10Y1001A1001A44P", "SE1", "BZN"),
    "SE_2": ("10Y1001A1001A45N", "SE2", "BZN"), "SE_3": ("10Y1001A1001A46L", "SE3", "BZN"), "SE_4": ("10Y1001A1001A47J", "SE4", "BZN"),
    "SI": ("10YSI-ELES-----O", "Slovenia (SI)", "BZN/CTA/CTY"), "SK": ("10YSK-SEPS-----K", "Slovakia (SK)", "BZN/CTA/CTY"),
    "DE_AT_LU": ("10Y1001A1001A63L", "DE-AT-LU", "BZN"),
}


def durations(minutes: np.ndarray) -> np.ndarray:
    """Length in minutes (15, 30 or 60) of each source interval of one series, from the spacing of its start times
    (the API answer, as entsoe-py returns it, no longer says). An interval is as long as the gap to its nearer
    neighbour; a start at :15 or :45 is a quarter hour and one at :30 at most a half hour. An interval with no
    neighbour within the hour takes the length of the nearest earlier interval that has one."""
    big = 10 ** 6
    gap = np.minimum(np.diff(minutes, prepend=minutes[0] - big), np.diff(minutes, append=minutes[-1] + big))
    d = np.where(gap <= 15, 15, np.where(gap <= 30, 30, 60))
    minute = minutes % 60
    d = np.where(np.isin(minute, (15, 45)), 15, d)
    d = np.where((minute == 30) & (d > 30), 30, d)
    alone = (gap > 60) & (minute == 0)
    if alone.any():
        d = pd.Series(np.where(alone, np.nan, d)).ffill().bfill().fillna(60).to_numpy()
    return d.astype("int64")


def hourly(s: pd.Series) -> dict[str, np.ndarray]:
    """One production type's source values -> per grid hour: value (duration-weighted mean, NaN unless all 60
    minutes are covered), cov (minutes covered), n (source values), fine (shortest interval), over (covered > 60)."""
    H = len(HOURS)
    out = {"value": np.full(H, np.nan), "cov": np.zeros(H, "int64"), "n": np.zeros(H, "int64"), "fine": np.full(H, 99, "int64"), "over": 0}
    s = s.dropna()
    if s.empty:
        return out
    m = ((s.index - EPOCH) // pd.Timedelta(minutes=1)).to_numpy().astype("int64")
    assert (m % 15 == 0).all(), "a source interval does not start on a quarter hour"
    d, v = durations(m), s.to_numpy("float64")
    k = m // 60 - int((HOURS[0] - EPOCH) // pd.Timedelta(hours=1))
    keep = (k >= 0) & (k < H)
    k, d, v = k[keep], d[keep], v[keep]
    cov = np.bincount(k, weights=d, minlength=H).astype("int64")
    wsum = np.bincount(k, weights=v * d, minlength=H)
    n = np.bincount(k, minlength=H)
    np.minimum.at(out["fine"], k, d)
    single = np.full(H, np.nan)
    single[k] = v                                                   # an hourly value is copied, not recomputed
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(cov >= 60, wsum / np.maximum(cov, 1), np.nan)
    out["value"] = np.where((n == 1) & (cov >= 60), single, val)
    out["over"] = int((cov > 60).sum())
    out["cov"], out["n"] = np.minimum(cov, 60), n
    return out


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[(first, one past last)] of every run of True."""
    edge = np.diff(np.concatenate(([0], mask.astype("int8"), [0])))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def constant_runs(v: np.ndarray, min_len: int, zero: bool) -> list[tuple[int, int]]:
    """Runs of one repeated value over consecutive hours, at least min_len long: zero runs or positive runs."""
    ok = (v == 0) if zero else (np.isfinite(v) & (v > 0))
    same = np.concatenate(([False], (v[1:] == v[:-1]) & ok[1:] & ok[:-1]))
    out = []
    for a, b in runs(same):                                           # same[i] says hour i repeats hour i-1
        if b - (a - 1) >= min_len:
            out.append((a - 1, b))
    return out


def build(partial: bool) -> None:
    expected = [p for z in P.ZONES for p in P.pieces(z, PULL_START, PULL_END)]
    H = len(HOURS)
    issues: list[dict] = []
    flagged: list[pd.DataFrame] = []
    summary, tables, not_downloaded = [], [], []
    n_pieces = n_empty = 0

    def issue(code, name, typ, cat, sev, i0, i1, hours, detail) -> str:
        iid = f"{PREFIX}-{len(issues) + 1:05d}"
        issues.append({"IssueID": iid, "AreaCode": code, "AreaName": name, "ProductionType": typ, "Category": cat, "Severity": sev,
                       "StartHourUTC": HOURS[i0] if i0 is not None else pd.NaT, "EndHourUTC": HOURS[i1 - 1] if i1 is not None else pd.NaT,
                       "Hours": int(hours), "Detail": detail})
        return iid

    for area in sorted(AREAS, key=lambda a: AREAS[a][0]):               # AreaCode order, as in the other raw tables
        code, name, atype = AREAS[area]
        frames, asked = [], np.zeros(H, bool)
        for zone, a, s, e in expected:
            if a != area:
                continue
            asked |= (HOURS >= s) & (HOURS < e)
            stem = f"{zone}__{a}__{s:%Y%m%d}_{e:%Y%m%d}"
            if (CACHE / f"{stem}.parquet").exists():
                df = pd.read_parquet(CACHE / f"{stem}.parquet")
                frames.append(df[(df.index >= s) & (df.index < e)])
                n_pieces += 1
            elif (CACHE / f"{stem}.empty").exists():
                n_pieces += 1
                n_empty += 1
            else:
                not_downloaded.append(stem)
        raw = pd.concat(frames).sort_index() if frames else pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
        assert not raw.index.duplicated().any(), f"{area}: duplicated source intervals"
        unknown = set(raw.columns) - set(TYPES)
        assert not unknown, f"{area}: unexpected columns {unknown}"
        agg = {t: hourly(raw[t]) if t in raw else hourly(pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))) for t in TYPES}
        out = pd.DataFrame({"AreaCode": code, "AreaName": name, "AreaTypeCode": atype, "DeliveryHourUTC": HOURS})
        for t, col in TYPES.items():
            out[col] = agg[t]["value"]
        cov = np.max([agg[t]["cov"] for t in TYPES], axis=0)
        fine = np.min([agg[t]["fine"] for t in TYPES], axis=0)
        has = np.any([np.isfinite(agg[t]["value"]) for t in TYPES], axis=0)
        out["CoverageMinutes"] = cov.astype("int16")
        out["SourceRecordCount"] = np.sum([agg[t]["n"] for t in TYPES], axis=0).astype("int16")

        ids = np.full(H, "", dtype=object)

        def tag(iid: str, where) -> None:
            ids[where] = ids[where] + (";" + iid)

        for a, b in runs(~asked):
            tag(issue(code, name, "", "NotRequested", "info", a, b, b - a,
                      "Not downloaded: DE-AT-LU was requested up to 2018-09-30 22:00 UTC and DE-LU from that hour (the German split)."), slice(a, b))
        row = {"Zone": area, "AreaCode": code, "AreaName": name, "AreaTypeCode": atype, "HoursRequested": int(asked.sum()),
               "HoursWithAnyValue": int(has.sum())}
        ranges, bad = [], np.zeros(H, bool)
        for t in TYPES:
            g, v = agg[t], agg[t]["value"]
            present = np.isfinite(v)
            row[f"{t}_complete_hours"] = int(present.sum())
            row[f"{t}_positive_hours"] = int((present & (v > 0)).sum())
            row[f"{t}_first_hour"] = HOURS[np.flatnonzero(g["cov"] > 0)[0]] if g["n"].sum() else pd.NaT
            row[f"{t}_last_hour"] = HOURS[np.flatnonzero(g["cov"] > 0)[-1]] if g["n"].sum() else pd.NaT
            row[f"{t}_partial_hours"] = int(((g["cov"] > 0) & (g["cov"] < 60)).sum())
            row[f"{t}_overlapping_hours"] = g["over"]
            for res in (15, 30, 60):
                row[f"{t}_hours_from_{res}min"] = int((present & (g["fine"] == res)).sum())
            row[f"{t}_missing_internal_hours"] = 0
            row[f"{t}_screen_p99_mw"] = np.nan
            row[f"{t}_flagged_hours"] = 0
            if not g["n"].sum():
                continue
            first, last = np.flatnonzero(g["cov"] > 0)[[0, -1]]
            for a, b in runs(asked & (g["cov"] == 0)):
                cat = "MissingBeforeFirst" if b <= first else "MissingAfterLast" if a > last else "MissingInternal"
                ranges.append((a, b, t, cat, "No source value."))
                if cat == "MissingInternal":
                    row[f"{t}_missing_internal_hours"] += b - a
            for a, b in runs((g["cov"] > 0) & (g["cov"] < 60)):
                ranges.append((a, b, t, "PartialHour", "Fewer than 60 minutes covered; the hourly value is left blank."))
            pos = v[present & (v > 0)]
            thr = EXTREME_FACTOR * float(np.quantile(pos, EXTREME_Q)) if len(pos) else np.inf
            row[f"{t}_screen_p99_mw"] = thr / EXTREME_FACTOR if len(pos) else np.nan
            for reason, m in (("Negative", present & (v < 0)), ("Extreme", present & (v > thr))):
                if m.any():
                    bad |= m
                    row[f"{t}_flagged_hours"] += int(m.sum())
                    flagged.append(pd.DataFrame({"AreaCode": code, "AreaName": name, "ProductionType": LABEL[t], "DeliveryHourUTC": HOURS[m],
                                                 "ValueMW": v[m], "Reason": reason, "ThresholdMW": thr if reason == "Extreme" else 0.0}))
                    ranges.append((int(np.flatnonzero(m)[0]), int(np.flatnonzero(m)[-1]) + 1, t, f"{reason}Value",
                                   (f"{int(m.sum())} hours below zero." if reason == "Negative" else
                                    f"{int(m.sum())} hours above {thr:,.1f} MW ({EXTREME_FACTOR:g} x the 99th percentile of this area's positive values)."), m))
            for a, b in constant_runs(v, FLAT_HOURS, zero=False):
                ranges.append((a, b, t, "FlatRunWarning", f"The same positive value ({v[a]:,.2f} MW) for {b - a} consecutive hours. Kept; not marked invalid."))
            for a, b in constant_runs(v, ZERO_HOURS, zero=True):
                ranges.append((a, b, t, "ZeroRunWarning", f"Zero for {b - a} consecutive hours. Kept; not marked invalid."))
        for r in sorted(ranges, key=lambda r: (r[0], list(TYPES).index(r[2]), r[3])):
            a, b, t, cat, detail = r[:5]
            where = r[5] if len(r) > 5 else slice(a, b)
            hours = int(r[5].sum()) if len(r) > 5 else b - a
            sev = "warning" if cat.endswith("Warning") else "invalid" if cat.endswith("Value") else "missing"
            tag(issue(code, name, LABEL[t], cat, sev, a, b, hours, detail), where)
        for t in TYPES:
            if not agg[t]["n"].sum() and frames:
                issue(code, name, LABEL[t], "TypeNotReported", "info", None, None, 0,
                      "The area never reports this production type; its column is blank throughout. Not tagged on the rows.")
        if not frames:
            tag(issue(code, name, "", "NoData", "missing", 0, H, int(asked.sum()), "The API returned no data for any requested year."), asked)
        tag(issue(code, name, "", "AvailabilityUnverified", "limitation", 0, H, H,
                  "The API returns the latest revision and no publication time. Publication deadline: 18:00 Brussels time on D-1, "
                  "after the project's cutoff of 10:00 UTC on D-1."), slice(0, H))
        out["IsValidValue"] = has & ~bad
        out["IsAvailabilityVerified"] = False
        out["SourceUpdateTimeMinUTC"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["SourceUpdateTimeMaxUTC"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        out["IssueIDs"] = [x[1:] for x in ids]
        out["TransformationNote"] = np.where(has, pd.Series(fine).map(NOTE).fillna("").to_numpy(), "")
        row["HoursValid"] = int(out["IsValidValue"].sum())
        summary.append(row)
        tables.append(out)

    if not_downloaded and not partial:
        sys.exit(f"{len(not_downloaded)} pieces are not in the cache yet (first: {not_downloaded[0]}); finish the download or pass --partial")
    df = pd.concat(tables, ignore_index=True)
    assert len(df) == len(AREAS) * H and not df.duplicated(["AreaCode", "DeliveryHourUTC"]).any()
    assert not (df["IsValidValue"] & df[list(TYPES.values())].isna().all(axis=1)).any(), "a valid row with no value"
    assert (df.loc[df[list(TYPES.values())].notna().any(axis=1), "CoverageMinutes"] == 60).all()
    log = pd.DataFrame(issues)
    flags = pd.concat(flagged, ignore_index=True) if flagged else pd.DataFrame(columns=["AreaCode", "AreaName", "ProductionType", "DeliveryHourUTC", "ValueMW", "Reason", "ThresholdMW"])
    summ = pd.DataFrame(summary)

    side = SIDE / "partial" if partial else SIDE
    side.mkdir(parents=True, exist_ok=True)
    dest = side if partial else ROOT / "staging" / NAME
    dest.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest / f"{NAME}.parquet", index=False)
    log.to_csv(side / f"issue_log_{VERSION}.csv", index=False)
    summ.to_csv(side / f"area_summary_{VERSION}.csv", index=False)
    flags.to_csv(side / f"flagged_values_{VERSION}.csv", index=False)
    (dest / f"{NAME}.md").write_text(doc(df, log, summ, flags, n_pieces, n_empty, len(not_downloaded), (dest / f"{NAME}.parquet").stat().st_size))
    print(f"-> {(dest / NAME).relative_to(ROOT)}.parquet and .md: {len(df):,} rows, {len(AREAS)} areas x {H:,} hours, "
          f"{int(df[list(TYPES.values())].notna().any(axis=1).sum()):,} rows with a value, {len(log):,} issues, {len(flags):,} flagged values"
          + (f"; PARTIAL: {len(not_downloaded)} pieces not downloaded yet" if not_downloaded else ""))


def zone_view(df: pd.DataFrame) -> pd.DataFrame:
    """The table by project zone: DE-AT-LU before the German split and DE-LU from it, as epgnn.zones.zone_of does."""
    rev = {v[1]: k for k, v in AREAS.items()}
    z = df["AreaName"].map(rev)
    pre = df["DeliveryHourUTC"] < P.DE_SPLIT
    z = z.mask((z == "DE_AT_LU") & pre, "DE_LU").mask((df["AreaName"] == "DE-LU") & pre).mask((df["AreaName"] == "DE-AT-LU") & ~pre)
    return df.assign(zone=z).dropna(subset=["zone"])


def pct(x: float) -> str:
    """A share as a percentage, with one decimal only near 0 and 100 so that 99.7 does not read as 100."""
    if not np.isfinite(x):
        return "–"
    if x == 0:
        return "0"
    if x == 1:
        return "100"
    if x > 0.995:
        return f"{np.floor(1000 * x) / 10:.1f}"                     # 99.96 reads 99.9, never 100
    if x < 0.005:
        return f"{np.ceil(1000 * x) / 10:.1f}"                      # 0.004 reads 0.1, never 0
    return f"{100 * x:.0f}"


def doc(df: pd.DataFrame, log: pd.DataFrame, summ: pd.DataFrame, flags: pd.DataFrame, n_pieces: int, n_empty: int, n_missing: int, size: int) -> str:
    cols = list(TYPES.values())
    H, A = len(HOURS), len(AREAS)
    has = df[cols].notna().any(axis=1)
    res = {r: int(sum(summ[f"{t}_hours_from_{r}min"].sum() for t in TYPES)) for r in (15, 30, 60)}
    cat = log["Category"].value_counts()
    year = df["DeliveryHourUTC"].dt.year
    by_year = has.groupby([df["AreaName"], year]).mean().unstack()
    order = [AREAS[a][1] for a in sorted(AREAS, key=lambda a: AREAS[a][0])]
    years = list(by_year.columns)
    cov_rows = "\n".join(f"| {n} | " + " | ".join(pct(by_year.loc[n, y]) for y in years) + " |" for n in order)

    def first(v) -> str:
        return "–" if pd.isna(v) else f"{pd.Timestamp(v):%Y-%m-%d}"

    s = summ.set_index("AreaName")
    type_rows = "\n".join(
        f"| {n} | {s.loc[n, 'AreaCode']} | " + " | ".join(f"{first(s.loc[n, f'{t}_first_hour'])} | {s.loc[n, f'{t}_complete_hours']:,}" for t in TYPES)
        + f" | {'/'.join(str(r) for r in (15, 30, 60) if sum(s.loc[n, f'{t}_hours_from_{r}min'] for t in TYPES))} |" for n in order)
    zv = zone_view(df)
    zv = zv.assign(solar=zv["SolarForecastMW"].notna(), wind=zv[["WindOnshoreForecastMW", "WindOffshoreForecastMW"]].notna().any(axis=1))
    per = {}
    for label, (a, b) in PERIODS.items():
        m = (zv["DeliveryHourUTC"] >= pd.Timestamp(a, tz="UTC")) & (zv["DeliveryHourUTC"] < pd.Timestamp(b, tz="UTC"))
        per[label] = zv[m].groupby("zone")[["solar", "wind"]].mean()
    zones = sorted(P.ZONES)
    zone_rows = "\n".join(f"| {z} | " + " | ".join(f"{pct(per[p].loc[z, 'solar'])} | {pct(per[p].loc[z, 'wind'])}" for p in PERIODS) + " |" for z in zones)
    test = per["test 2025-04 to 2026-09"]
    val = per["validation 2024-04 to 2025-03"]
    full = [z for z in zones if min(test.loc[z].max(), val.loc[z].max()) >= 0.98]
    none = [z for z in zones if test.loc[z].max() == 0]
    part = [z for z in zones if z not in full and z not in none]
    n_flag = {r: int((flags["Reason"] == r).sum()) for r in ("Negative", "Extreme")}
    never = log[log["Category"] == "TypeNotReported"].groupby("ProductionType")["AreaName"].apply(list).to_dict()
    zero_only = [f"{n} ({LABEL[t]})" for n in order for t in TYPES if s.loc[n, f"{t}_complete_hours"] and not s.loc[n, f"{t}_positive_hours"]]
    partial_note = f"\n> **PARTIAL BUILD: {n_missing} requests were not downloaded yet when this was written. Do not use.**\n" if n_missing else ""
    return f"""# ENTSO-E day-ahead wind and solar generation forecast

| | |
|---|---|
| Dataset id | `{NAME}` |
| Version | **{VERSION}** |
| Bucket | `gs://cs224w-epgnn-datasets/{NAME}/{VERSION}/` |
| Local file(s) | `datasets/{NAME}_{VERSION}.md`, `datasets/{NAME}_{VERSION}.parquet` |
| Source | ENTSO-E Transparency Platform, "Generation Forecasts for Wind and Solar" [14.1.D], day-ahead, through the RESTful API; Jan 2016 – Oct 2026 |

Not pinned in `configs/datasets.json`, like the other raw ENTSO-E tables, so a plain `pull` does not download it:

```bash
scripts/datasets/datasets.py pull {NAME}@{VERSION}     # -> datasets/{NAME}_{VERSION}.parquet and .md
```

```python
df = pd.read_parquet("datasets/{NAME}_{VERSION}.parquet")
```

Version history:

| Version | What |
|---|---|
| v1.0 | first clean build: hourly averaging, negative/extreme screening, availability unverified |
{partial_note}
**Read this first.** These forecasts are **not verified as known at the project's cutoff** (10:00 UTC on the day before
delivery). The regulation only requires them by 18:00 Brussels time on that day, and the API gives no publication
time. See finding G. Use them for experiments that say so, not as a clean model input.

---

Source: ENTSO-E Transparency Platform, RESTful API, document type A69 (wind and solar forecast), process type A01
(day ahead). Downloaded on 5 Dec 2026 with `scripts/datasets/pull_entsoe_extra.py`; built with
`scripts/datasets/build_entsoe_wind_solar_forecast.py`. Layout and rules follow `entsoe_load_forecast` v1.0.

## Raw data description

The item records the system operator's **day-ahead forecast of wind and solar generation in an area during a delivery
interval**, in **MW**, separately for three production types: **Solar**, **Wind Onshore** and **Wind Offshore**.

For example, **12,000 MW of Wind Onshore for DE-LU on 11 January from 10:00 to 10:15** means an expected average
output of 12,000 MW in that quarter hour. It is a forecast. It does not report what was generated.

How this download differs from the bulk files behind the other raw ENTSO-E tables:

| | Bulk files (prices, load forecast, flows) | This table (API) |
|---|---|---|
| Areas | every area ENTSO-E publishes (bidding zones, control areas, countries) | only the {A} areas the project uses: its 45 zones, plus DE-AT-LU before the German split |
| Update time | one per record | none: the API returns the latest revision without a time |
| Interval length | a column of the file | not in the answer as delivered; derived from the spacing of the interval starts |
| Raw unit of download | one file per month | one request per area and calendar year: {n_pieces} requests, of which {n_empty} answered "no data" |

DE-AT-LU was requested up to 2018-09-30 22:00 UTC and DE-LU from that hour, the splice `epgnn/zones.py` applies.
Outside those spans the two areas were not downloaded (issue category `NotRequested`), which is different from
"missing at the source".

## Findings

### A. Basic data quality and duplicates

Every interval starts on a quarter hour. No area has two values for the same interval and type. There are
**{n_flag['Negative']:,} negative hourly values**.

**Transformation used:** area codes, names and area types are written exactly as in `entsoe_load_forecast` and
`entsoe_prices`, so the same joins and `epgnn.zones.zone_of` work unchanged.

### B. Mixed time resolutions

| Source resolution | Hourly values built from it (all three types together) |
|---|---|
| 15 minutes | {res[15]:,} |
| 30 minutes | {res[30]:,} |
| One hour | {res[60]:,} |

Values are in MW, so sub-hourly values are **averaged**, not summed. An hourly value needs all 60 minutes of that
production type; otherwise it is blank.

**Transformation used:** duration-weighted hourly averages, noted in `TransformationNote`. Hourly source values are
copied unchanged. {int(sum(summ[f'{t}_partial_hours'].sum() for t in TYPES)):,} type-hours had some but not all 60
minutes and are blank (issue category `PartialHour`).

### C. Missing history and gaps

The grid has **{len(df):,} rows**: {A} areas × {H:,} hours (2016-01-01 00:00 to 2026-10-31 22:00 UTC, the grid of the
other raw tables).

| | Rows |
|---|---|
| At least one production type has a value | {int(has.sum()):,} |
| No value | {int((~has).sum()):,} |
| ...of which not requested (the German split) | {int(log.loc[log['Category'] == 'NotRequested', 'Hours'].sum()):,} |

Coverage differs a lot by area and year: see the tables at the end. Gaps are logged per area and production type as
`MissingBeforeFirst` ({int(cat.get('MissingBeforeFirst', 0)):,} ranges), `MissingInternal` ({int(cat.get('MissingInternal', 0)):,} ranges) and
`MissingAfterLast` ({int(cat.get('MissingAfterLast', 0)):,} ranges).

**Transformation used:** one row per area and UTC hour. Missing values stay blank. No interpolation, forward filling
or backcasting.

### D. Production types an area does not report

{chr(10).join(f"- **{k}** is never reported by {len(v)} area{'s' if len(v) != 1 else ''}: {', '.join(v)}." for k, v in never.items()) or "- Every area reports all three types."}

A blank column for such an area means "not reported", which is not the same as zero output. Whether the area has
none of that technology or simply does not publish a forecast for it cannot be told from this item alone.

Reported, but zero in every hour: {", ".join(zero_only) or "none"}. These carry no information either.

### E. Negative and extreme values

Zero is a normal value here (solar at night, calm wind), so it is **not** screened, unlike in the load table.
Flagged: values below zero ({n_flag['Negative']:,} hours) and values above {EXTREME_FACTOR:g} × the 99th percentile of that
area's positive values for that type ({n_flag['Extreme']:,} hours). The screen is meant to catch unit errors; it does
not prove a flagged value wrong. Installed capacity was not available to check against.

**Transformation used:** values are kept, and the row gets `IsValidValue = false`. The flagged values are listed in
`flagged_values_{VERSION}.csv`. The percentile uses the full history, for auditing; thresholds for model
preprocessing must be fitted on training data only.

### F. Flat and zero runs

Logged as warnings and **not** marked invalid: {int(cat.get('FlatRunWarning', 0)):,} runs of one positive value for {FLAT_HOURS}+
consecutive hours, and {int(cat.get('ZeroRunWarning', 0)):,} runs of zero for {ZERO_HOURS}+ hours. A long zero run can be real
for a very small fleet or for solar in the polar night.

### G. Availability at the cutoff is unverified

The regulation (Detailed Data Descriptions, article 14.1.d) requires this forecast **"no later than 18.00 Brussels
time, one day before actual delivery"**. The project's cutoff is 10:00 UTC on that day, so the rule does not
guarantee the forecast exists at the cutoff. An operator may publish earlier than the deadline, but the API returns
**no publication time** and **the latest revision** of each value, so neither can be checked from this download.

**Transformation used:** `IsAvailabilityVerified = false` on every row; `SourceUpdateTimeMinUTC` and
`SourceUpdateTimeMaxUTC` are empty. By contrast the day-ahead load forecast [6.1.b] is due two hours before
gate closure.

### H. Validation

- {len(df):,} unique area-hour rows, no gaps in the hour grid, {len(df.columns)} columns.
- No valid row without a value; every row with a value has `CoverageMinutes` = 60.
- Before the full download, prices and the load forecast were pulled the same way for DE_LU, FR and NO_2 (June 2025)
  and matched the project's tables hour by hour, which confirms the area mapping and the UTC alignment.

## Transformations implemented

| # | Transformation | Implementation | Related |
|---|---|---|---|
| 1 | Hourly resolution | Duration-weighted average MW per production type; all 60 minutes required. | B |
| 2 | Complete hourly grid | One row per area × UTC hour over the project grid. | C |
| 3 | Missing and partial hours | Left blank, with a reference to the issue log. | B, C |
| 4 | Negative/extreme screening | Value kept, row marked invalid. Zero is not screened. | E |
| 5 | Flat and zero runs | Logged as warnings only. | F |
| 6 | Area identity | Codes, names and types as in the other raw ENTSO-E tables; DE-AT-LU and DE-LU kept apart. | A |
| 7 | Availability | Marked unverified throughout; no update times exist. | G |

## Schema

| # | Column | Meaning |
|---|---|---|
| 1 | `AreaCode` | ENTSO-E area identifier (EIC). |
| 2 | `AreaName` | Area name, as in the other raw tables. |
| 3 | `AreaTypeCode` | Bidding zone, control area, country, or combination. |
| 4 | `DeliveryHourUTC` | Start of the delivery hour in UTC. |
| 5 | `SolarForecastMW` | Hourly average forecast of solar generation; blank if missing, partial or not reported. |
| 6 | `WindOnshoreForecastMW` | The same for onshore wind. |
| 7 | `WindOffshoreForecastMW` | The same for offshore wind. |
| 8 | `CoverageMinutes` | Minutes of the hour covered by source values, 0 to 60: the largest among the three types. A type's value is present only if that type covers all 60. |
| 9 | `SourceRecordCount` | Number of source values behind the row, all three types together. |
| 10 | `IsValidValue` | At least one type has a value and none of the row's values is flagged (negative or extreme). Says nothing about availability. |
| 11 | `IsAvailabilityVerified` | Whether the value is known to exist at the prediction cutoff. False throughout. |
| 12 | `SourceUpdateTimeMinUTC` | Empty: the API gives no update time. Kept for layout parity. |
| 13 | `SourceUpdateTimeMaxUTC` | Empty, likewise. |
| 14 | `IssueIDs` | References to the issue log (`{PREFIX}-nnnnn`, separated by `;`). |
| 15 | `TransformationNote` | Set where sub-hourly values were averaged. |

Not built in this version: the `MarketDayCET`, `*_input`, `row_status` and `fix_*` columns that v1.1 added to the
load and price tables (masking and short-gap filling for model inputs).

## Files

| File | Purpose |
|---|---|
| `{NAME}.parquet` ({size / 1e6:.0f} MB) | The table. |
| `{NAME}.md` | This doc. |

Companion files, not in the bucket (`tmp/{SIDE.name}/`): `issue_log_{VERSION}.csv` ({len(log):,} issues),
`area_summary_{VERSION}.csv` (coverage, first and last hour, resolution and the screening percentile per area and
type), `flagged_values_{VERSION}.csv` ({len(flags):,} values).

## What is ready to use

By project zone (DE-AT-LU before 2018-09-30 22:00 UTC, DE-LU from then), judged on the validation and test periods:

- **Covered (at least 98% of hours have solar or wind in both periods), {len(full)} zones:** {', '.join(full) or '–'}
- **Partly covered, {len(part)} zones:** {', '.join(part) or '–'}
- **No data in the test period, {len(none)} zones:** {', '.join(none) or '–'}

Share of hours with a value, in %:

| Zone | {' | '.join(f'{p}: solar | wind' for p in PERIODS)} |
|---|{'---:|' * (2 * len(PERIODS))}
{zone_rows}

"wind" means onshore or offshore. "–" would mean the zone has no rows in the period.

## Coverage by area and year

Share of hours in which at least one production type has a value, in %:

| Area | {' | '.join(str(y) for y in years)} |
|---|{'---:|' * len(years)}
{cov_rows}

## Production types by area

First day with a value and number of complete hours per type; last column: source resolutions seen (minutes).

| Area | AreaCode | Solar from | Solar hours | Wind onshore from | Wind onshore hours | Wind offshore from | Wind offshore hours | Resolution |
|---|---|---|---:|---|---:|---|---:|---|
{type_rows}

## Open items

| # | Issue | What can be done |
|---|---|---|
| 1 | **Availability at the cutoff is unverified for every area.** | Find publication times (an archive with timestamps, or the operators' own sites), or describe any experiment as using forecasts that may not have existed at the cutoff. |
| 2 | **Coverage is uneven:** some zones have no forecast in the test period, others start late. | Use a has-value flag per zone and type, or restrict experiments to the covered zones. Do not fill from neighbours. |
| 3 | **A blank type column is "not reported", not zero.** | Decide per zone whether a missing type means no fleet (zero) or no publication (unknown) before building features. |
| 4 | **No capacity check.** | Download installed capacity [14.1.A] to turn MW into capacity factors and to tighten the extreme-value screen. |
| 5 | **Flat and zero runs are only warnings.** | Review `issue_log_{VERSION}.csv` before relying on a zone with many of them. |
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="build from whatever is cached; writes under tmp/ only")
    build(ap.parse_args().partial)

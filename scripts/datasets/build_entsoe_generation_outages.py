#!/usr/bin/env python
"""Build entsoe_generation_outages: generation capacity that is out, per bidding zone and hour, AS ANNOUNCED BY THE CUTOFF.

    scripts/datasets/pull_entsoe_files.py UnavailabilityOfProductionAndGenerationUnits_15.1.A_B_C_D_r3.1 --start 2015-12 --end 2099-12
    scripts/datasets/pull_entsoe_files.py ProductionAndGenerationUnits_r3.1 --all
    scripts/datasets/build_entsoe_generation_outages.py            # -> staging/entsoe_generation_outages/

Source: ENTSO-E's bulk files of item 15.1.A-D (unavailability of generation and production units). Every outage
record is revised, often many times, and the files hold every version with the time it was published. The last
version says what actually happened; a forecast may only use what had been published when it was made.

The rule. The price forecast for delivery day D (a Brussels calendar day) is made at 10:00 UTC on D-1. For every
outage record the build takes the newest version published by that moment, wherever it is filed, and counts it for
an hour of day D only if that version is active and its interval covers the hour. So a record that was shortened
before the cutoff stops counting, one that was prolonged after the cutoff does not yet, and one announced after the
cutoff is not seen at all. `UnavailableFinalMW` is the same sum from the last version of every record: what turned
out, an outcome, for checking and never an input.

How the megawatts are added up
  - lost MW of a record = installed capacity of the unit (master list, with the kW entries of some Italian units turned
    into MW) minus the available capacity it states
  - several records of one unit at one hour: the largest counts once
  - records exist per generation unit and per production unit (plant). For a plant, the loss is the larger of its own
    plant-level record and the sum over its units, cut at the plant's capacity
  - an hour counts when an interval covers at least half of it (interval ends are rounded to the hour)
Areas: the bidding-zone rows of the project's 45 zones and DE-AT-LU, with the AreaCode / AreaName / AreaTypeCode of the
other raw ENTSO-E tables. Hours: the grid of those tables, 2016-01-01 00:00 to 2026-10-31 22:00 UTC. An area's
values are blank until its first outage record has been published.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_entsoe_wind_solar_forecast import AREAS  # noqa: E402  (request code -> AreaCode, AreaName, AreaTypeCode)

ROOT = Path(__file__).resolve().parents[2]
BULK = ROOT / "tmp" / "entsoe_bulk"
FOLDER = "UnavailabilityOfProductionAndGenerationUnits_15.1.A_B_C_D_r3.1"
MASTER = BULK / "ProductionAndGenerationUnits_r3.1" / "ProductionAndGenerationUnits_r3.1.csv.zip"
COMBINED = BULK / "outages_all.parquet"
NAME, VERSION = "entsoe_generation_outages", "v1.0"
HOURS = pd.date_range("2016-01-01 00:00", "2026-10-31 22:00", freq="h", tz="UTC")
H, T0 = len(HOURS), HOURS[0]
CUTOFF_HOUR = 10                                  # the forecast for day D is made at 10:00 UTC on D-1
TIMES = ["StartOutage(UTC)", "EndOutage(UTC)", "StartTimeSeries(UTC)", "EndTimeSeries(UTC)", "VersionPublicationTimestamp(UTC)", "UpdateTime(UTC)"]
GROUPS = ["Nuclear", "Fossil", "Hydro", "WindSolar", "Other"]
MAX_UNIT_MW, MAX_PLANT_MW = 2500.0, 7000.0        # no generation unit or plant in Europe is larger: above this the master list is in kW or W


def in_mw(cap: pd.Series, top: float) -> pd.Series:
    """Capacities of the master list in MW. Several hundred Italian units are listed in kW (938000 for a 938 MW unit)
    and a few in W: a value above `top` is divided by 1000 until it is not."""
    cap = cap.astype("float64").copy()
    for _ in range(3):
        cap = cap.where(~(cap > top), cap / 1000.0)
    return cap


def group_of(fuel: str) -> str:
    f = str(fuel)
    return "Nuclear" if f == "Nuclear" else "Fossil" if f.startswith("Fossil") else "Hydro" if f.startswith("Hydro") else \
        "WindSolar" if f.startswith(("Wind", "Solar")) else "Other"


def combine() -> None:
    """All monthly zips -> one parquet (cached). Quoting is off: a few comments are a lone quote mark, and every line
    has the right number of tabs."""
    files = sorted((BULK / FOLDER).glob("*.zip"))
    if COMBINED.exists() and COMBINED.stat().st_mtime > max(f.stat().st_mtime for f in files):
        return
    writer, cols0 = None, None
    for f in files:
        zf = zipfile.ZipFile(f)
        df = pd.read_csv(zf.open(zf.filelist[0].filename), sep="\t", encoding="utf-8-sig", low_memory=False, quoting=3,
                         dtype={"Comment": "string", "Reason": "string", "AssetName": "string", "AssetCode": "string", "InstanceCode": "string"})
        cols0 = cols0 or list(df.columns)
        assert list(df.columns) == cols0, f.name
        for c in TIMES:
            df[c] = pd.to_datetime(df[c], utc=True, errors="coerce", format="mixed")
        df["OldVersion"] = df["OldVersion"].astype(str).str.lower().eq("true")
        df["file_month"] = f.name[:7]
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype("string")
        t = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            schema = t.schema
            writer = pq.ParquetWriter(COMBINED, schema, compression="zstd")
        writer.write_table(t.cast(schema))
    writer.close()


def brussels_midnight_utc(dates: pd.Series) -> pd.Series:
    """UTC time of local midnight in Brussels for tz-naive dates (NaT stays NaT)."""
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns, UTC]")
    ok = dates.notna()
    out[ok] = pd.DatetimeIndex(dates[ok]).tz_localize("Europe/Brussels").tz_convert("UTC")
    return out


def first_day_knowing(pub: pd.Series) -> pd.Series:
    """First delivery day (tz-naive date) whose cutoff, 10:00 UTC the day before, is at or after `pub`."""
    x = (pub - pd.Timedelta(hours=CUTOFF_HOUR)).dt.tz_localize(None)
    d = x.dt.normalize()
    d = d.where(x == d, d + pd.Timedelta(days=1))                    # the first midnight at or after x
    return d + pd.Timedelta(days=1)


def hour_index(ts: pd.Series, missing: int) -> np.ndarray:
    """Grid position of a time, rounded to the nearest hour and cut to [0, H]; `missing` for NaT."""
    k = ((ts - T0) / pd.Timedelta(hours=1)).round()
    return k.fillna(missing).clip(0, H).to_numpy(dtype="int64")


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    combine()
    codes = {v[0] for v in AREAS.values()}
    cols = ["InstanceCode", "Version", "StartTimeSeries(UTC)", "EndTimeSeries(UTC)", "Status", "Type", "AreaCode", "AssetCode",
            "AssetType", "ProductionType", "AvailableCapacity[MW]", "VersionPublicationTimestamp(UTC)"]
    d = pq.read_table(COMBINED, columns=cols, filters=[("AreaCode", "in", sorted(codes))]).to_pandas(strings_to_categorical=True)
    d.columns = ["id", "ver", "s", "e", "status", "type", "area", "asset", "atype", "fuel", "avail", "pub"]
    d["a"], d["idc"] = d.area.cat.codes.astype("int16"), d.id.cat.codes.astype("int32")       # integer keys: fast and small
    d = d.drop(columns="id").drop_duplicates(["a", "idc", "ver", "s", "e", "asset"]).reset_index(drop=True)
    zf = zipfile.ZipFile(MASTER)
    m = pd.read_csv(zf.open(zf.filelist[0].filename), sep="\t", encoding="utf-8-sig", low_memory=False, quoting=3)
    return d, m


def prepare(d: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Adds per row: lost MW, the plant it belongs to, and the hour ranges in which it counts (known and final)."""
    gcap = in_mw(m.groupby("GenerationUnitCode")["GenerationUnitInstalledCapacity[MW]"].max(), MAX_UNIT_MW)
    pcap = in_mw(m.groupby("ProductionUnitCode")["ProductionUnitInstalledCapacity[MW]"].max(), MAX_PLANT_MW)
    parent = m.dropna(subset=["GenerationUnitCode"]).drop_duplicates("GenerationUnitCode").set_index("GenerationUnitCode").ProductionUnitCode
    cats = d.asset.cat.categories
    code = d.asset.cat.codes.to_numpy()
    gen = (d.atype == "GENERATION").to_numpy()
    own = cats.to_numpy(dtype=object)
    plant_of_unit = parent.reindex(cats).fillna(pd.Series(own, index=cats)).to_numpy(dtype=object)     # a unit without a plant is its own
    d["cap"] = np.where(gen, gcap.reindex(cats).to_numpy()[code], pcap.reindex(cats).to_numpy()[code])
    stated = d.groupby("asset", observed=True).avail.transform("max")        # a unit cannot have more available than installed
    d["cap"] = np.fmax(d.cap, stated)
    d["plant"] = pd.Categorical(np.where(gen, plant_of_unit[code], own[code]))
    d["plant_cap"] = pcap.reindex(d.plant.cat.categories).to_numpy()[d.plant.cat.codes.to_numpy()]
    d["lost"] = (d.cap - d.avail).clip(lower=0).fillna(0.0).astype("float32")
    # versions: until when is each one the newest that has been published?
    v = d.drop_duplicates(["a", "idc", "ver"])[["a", "idc", "ver", "pub", "status"]].sort_values(["a", "idc", "ver"]).reset_index(drop=True)
    assert v.pub.notna().all()
    rev = v.iloc[::-1]
    pub_i = rev.pub.astype("int64")
    later = pub_i.groupby([rev.a, rev.idc], sort=False).cummin().groupby([rev.a, rev.idc], sort=False).shift(1)       # earliest publication of a later version
    v["nxt"] = pd.to_datetime(later.reindex(v.index), utc=True)
    v["last"] = v.ver == v.groupby(["a", "idc"]).ver.transform("max")
    v["lo_t"] = brussels_midnight_utc(first_day_knowing(v.pub))
    v["hi_t"] = brussels_midnight_utc(first_day_knowing(v.nxt))
    d = d.merge(v[["a", "idc", "ver", "last", "lo_t", "hi_t"]], on=["a", "idc", "ver"], how="left")
    active = (d.status == "Active").to_numpy()
    s, e = hour_index(d.s, H), hour_index(d.e, H)
    lo, hi = hour_index(d.lo_t, H), hour_index(d.hi_t, H)             # no later version: counts to the end of the grid
    d["k0"], d["k1"] = np.maximum(s, lo), np.where(active, np.minimum(e, hi), 0)
    d["f0"], d["f1"] = s, np.where(active & d["last"].to_numpy(dtype=bool), e, 0)
    d["forced"] = (d.type == "Forced").to_numpy()
    d["first_pub"] = d.groupby("a").pub.transform("min")
    return d.drop(columns=["lo_t", "hi_t", "s", "e", "avail"])


def area_series(g: pd.DataFrame) -> dict[str, np.ndarray]:
    """Hourly sums for one area from its prepared rows."""
    out = {k: np.zeros(H, "float32") for k in ["known", "planned", "forced", "final", *[f"known_{x}" for x in GROUPS]]}
    out["units"] = np.zeros(H, "int16")
    cap_total = 0.0
    for plant, gp in g.groupby("plant", sort=False, observed=True):
        pc = gp.plant_cap.iloc[0]
        cap_total += float(pc) if np.isfinite(pc) else float(gp.drop_duplicates("asset").cap.sum())
        acc = {k: np.zeros(H, "float32") for k in ("u_known", "u_planned", "u_forced", "u_final", "p_known", "p_planned", "p_forced", "p_final")}
        for (atype, _), ga in gp.groupby(["atype", "asset"], sort=False, observed=True):
            a = {k: np.zeros(H, "float32") for k in ("planned", "forced", "final")}
            for k0, k1, f0, f1, lost, forced in zip(ga.k0.to_numpy(), ga.k1.to_numpy(), ga.f0.to_numpy(), ga.f1.to_numpy(), ga.lost.to_numpy("float32"), ga.forced.to_numpy()):
                if k1 > k0:
                    x = a["forced" if forced else "planned"]
                    np.maximum(x[k0:k1], lost, out=x[k0:k1])
                if f1 > f0:
                    np.maximum(a["final"][f0:f1], lost, out=a["final"][f0:f1])
            known = np.maximum(a["planned"], a["forced"])
            if atype == "GENERATION":                                   # units of the plant add up
                acc["u_known"] += known; acc["u_planned"] += a["planned"]; acc["u_forced"] += a["forced"]; acc["u_final"] += a["final"]
            else:                                                       # the plant's own records
                for k, x in (("p_known", known), ("p_planned", a["planned"]), ("p_forced", a["forced"]), ("p_final", a["final"])):
                    np.maximum(acc[k], x, out=acc[k])
        top = float(pc) if np.isfinite(pc) and pc > 0 else np.inf
        tot = {k: np.minimum(np.maximum(acc["u_" + k], acc["p_" + k]), top) for k in ("known", "planned", "forced", "final")}
        for k in ("known", "planned", "forced", "final"):
            out[k] += tot[k]
        out["known_" + group_of(gp.fuel.astype(object).mode().iloc[0] if gp.fuel.notna().any() else "")] += tot["known"]
        out["units"] += (tot["known"] > 0)
    out["capacity"] = cap_total
    return out


def build() -> None:
    d, m = load()
    d = prepare(d, m)
    tables, summ = [], []
    for area in sorted(AREAS, key=lambda a: AREAS[a][0]):
        code, name, atype = AREAS[area]
        g = d[d.area == code]
        t = pd.DataFrame({"AreaCode": code, "AreaName": name, "AreaTypeCode": atype, "DeliveryHourUTC": HOURS})
        if g.empty:
            for c in COLUMNS:
                t[c] = np.nan
            t["UnitsOutKnown"] = pd.array([pd.NA] * H, dtype="Int16")
            t["ReportingCapacityMW"], t["IsValidValue"] = np.nan, False
            summ.append({"AreaName": name, "zone": area, "records": 0})
        else:
            s = area_series(g)
            # the area "exists" in this item from the first delivery day whose cutoff saw its first record
            start = hour_index(brussels_midnight_utc(first_day_knowing(g.first_pub.iloc[:1])), H)[0]
            seen = np.arange(H) >= start
            vals = {"UnavailableKnownMW": s["known"], "UnavailablePlannedKnownMW": s["planned"], "UnavailableForcedKnownMW": s["forced"],
                    **{f"UnavailableKnown{x}MW": s[f"known_{x}"] for x in GROUPS}, "UnavailableFinalMW": s["final"]}
            for c, x in vals.items():
                t[c] = np.where(seen, x, np.nan).astype("float32")
            t["UnitsOutKnown"] = pd.array(np.where(seen, s["units"], 0), dtype="Int16").astype("Int16")
            t.loc[~seen, "UnitsOutKnown"] = pd.NA
            t["ReportingCapacityMW"], t["IsValidValue"] = np.float32(s["capacity"]), seen
            k, f = s["known"][seen], s["final"][seen]
            summ.append({"AreaName": name, "zone": area, "records": int(g.idc.nunique()), "versions": int(len(g.drop_duplicates(["idc", "ver"]))),
                         "plants": int(g.plant.nunique()), "first_hour": HOURS[min(start, H - 1)], "capacity_mw": round(s["capacity"]),
                         "known_mean": float(k.mean()) if len(k) else np.nan, "final_mean": float(f.mean()) if len(f) else np.nan,
                         "corr": float(np.corrcoef(k, f)[0, 1]) if len(k) > 100 and k.std() > 0 and f.std() > 0 else np.nan,
                         "mae": float(np.abs(k - f).mean()) if len(k) else np.nan, "known_max": float(k.max()) if len(k) else np.nan})
        t["IsAvailabilityVerified"] = t["IsValidValue"]                # every version's publication time is in the source
        tables.append(t)
        print(f"{name}: {summ[-1].get('records', 0)} outage records", flush=True)
    out = pd.concat(tables, ignore_index=True)
    assert len(out) == len(AREAS) * H and not out.duplicated(["AreaCode", "DeliveryHourUTC"]).any()
    v = out[out.IsValidValue]
    assert (v[[c for c in COLUMNS]] >= 0).all().all()
    dest = ROOT / "staging" / NAME
    dest.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dest / f"{NAME}.parquet", index=False)
    s = pd.DataFrame(summ)
    side = ROOT / "tmp" / "entsoe_generation_outages_build"
    side.mkdir(parents=True, exist_ok=True)
    s.to_csv(side / f"area_summary_{VERSION}.csv", index=False)
    (dest / f"{NAME}.md").write_text(doc(out, s, d, (dest / f"{NAME}.parquet").stat().st_size))
    print(f"-> staging/{NAME}/{NAME}.parquet and .md: {len(out):,} rows, {len(AREAS)} areas x {H:,} hours, {int(out.IsValidValue.sum()):,} with a value")


COLUMNS = ["UnavailableKnownMW", "UnavailablePlannedKnownMW", "UnavailableForcedKnownMW", *[f"UnavailableKnown{x}MW" for x in GROUPS], "UnavailableFinalMW"]


def doc(out: pd.DataFrame, s: pd.DataFrame, d: pd.DataFrame, size: int) -> str:
    have = s[s.records > 0].copy()
    order = have.sort_values("known_mean", ascending=False)
    rows = "\n".join(f"| {r.AreaName} | {r.first_hour:%Y-%m-%d} | {r.records:,} | {r.versions:,} | {r.plants} | {r.capacity_mw:,.0f} | {r.known_mean:,.0f} | {r.final_mean:,.0f} | "
                     f"{'' if not np.isfinite(r['corr']) else format(r['corr'], '.2f')} | {r.mae:,.0f} |" for _, r in order.iterrows())
    none = sorted(s[s.records == 0].AreaName)
    nver = d.drop_duplicates(["a", "idc", "ver"]).groupby(["a", "idc"]).size()
    tot_k, tot_f = (have.known_mean.sum(), have.final_mean.sum())
    return f"""# ENTSO-E generation outages: capacity out per bidding zone and hour, as announced by the cutoff

| | |
|---|---|
| Dataset id | `{NAME}` |
| Version | **{VERSION}** |
| Bucket | `gs://cs224w-epgnn-datasets/{NAME}/{VERSION}/` |
| Local file(s) | `datasets/{NAME}_{VERSION}.md`, `datasets/{NAME}_{VERSION}.parquet` |
| Source | ENTSO-E Transparency Platform, "Unavailability of Production and Generation Units" [15.1.A-D], bulk files of the File Library; Jan 2016 – Oct 2026 |

Not pinned in `configs/datasets.json` on `main`, like the other raw ENTSO-E tables; a branch whose code reads it pins it:

```bash
scripts/datasets/datasets.py pull {NAME}@{VERSION}     # -> datasets/{NAME}_{VERSION}.parquet and .md (add --pin on a branch that reads it)
```

Version history:

| Version | What |
|---|---|
| v1.0 | first build: capacity out as announced by the project's cutoff, from every version of every outage record |

**Read this first.** The `...Known...` columns are safe model inputs: each value uses only record versions that were
published by 10:00 UTC on the day before delivery. `UnavailableFinalMW` is what turned out. It is an outcome, kept for
checking, and must never be an input.

---

Built by `scripts/datasets/build_entsoe_generation_outages.py` from files downloaded with
`scripts/datasets/pull_entsoe_files.py` on 6 Dec 2026.

## What the source is

Operators must publish planned and forced outages of generation units of 100 MW and more, and of production units
(plants) of 200 MW and more. One outage is one record: the unit, the interval, the capacity that stays available,
planned or forced. A record is revised whenever the plan changes, and the bulk files keep **every version with the
time it was published**. In the areas used here there are {len(nver):,} records with {int(nver.sum()):,} versions;
{(nver > 1).mean():.0%} of the records were revised at least once and the most revised one has {int(nver.max())} versions.

The last version of a record holds what actually happened (for example the real return time of a reactor). A
price forecast cannot know that. This is why the table is built from versions, not from final records.

## The rule

The forecast for delivery day D (a Brussels calendar day) is made at **10:00 UTC on D-1**. For every outage record
the build takes the newest version published by that moment, wherever it is filed, and counts it for an hour of day D
only if that version is active and its interval covers the hour.

- A record shortened or withdrawn before the cutoff stops counting.
- A record prolonged after the cutoff counts only up to the end it had announced.
- A record first published after the cutoff is not seen at all (a forced outage during the afternoon of D-1 or on D).

## How megawatts are added up

- **Lost MW of a record** = installed capacity of the unit (ENTSO-E's master list of units) minus the available capacity the record states. Several hundred Italian units are listed there in kW and a few in W; a value above 2,500 MW for a unit or 7,000 MW for a plant is scaled down by thousands. A unit's capacity is never taken below the largest available capacity its own records state.
- **Several records of one unit in one hour:** the largest counts once.
- **Units and plants.** Records exist per generation unit and per plant, and two thirds of the plants with plant-level
  records also have records for their own units. For a plant the loss is the larger of its plant-level record and the
  sum over its units, cut at the plant's capacity.
- **Hours.** An interval counts for an hour when it covers at least half of it.
- **Areas.** Only bidding-zone rows are used (the files repeat records under control areas and countries). Area codes,
  names and types are those of the other raw ENTSO-E tables. DE-AT-LU and DE-LU are separate areas, as there.

## Schema

One row per area and UTC hour: {len(AREAS)} areas × {H:,} hours = {len(out):,} rows, 2016-01-01 00:00 to 2026-10-31 22:00 UTC.

| # | Column | Meaning |
|---|---|---|
| 1 | `AreaCode` | ENTSO-E area identifier (EIC). |
| 2 | `AreaName` | Area name, as in the other raw tables. |
| 3 | `AreaTypeCode` | Bidding zone, control area, country, or combination. |
| 4 | `DeliveryHourUTC` | Start of the delivery hour in UTC. |
| 5 | `UnavailableKnownMW` | Capacity out in that hour, as announced by the cutoff. **The input.** |
| 6 | `UnavailablePlannedKnownMW` | The part from planned outages. |
| 7 | `UnavailableForcedKnownMW` | The part from forced outages already published by the cutoff. Planned plus forced can slightly exceed column 5 where both kinds overlap on one unit. |
| 8–12 | `UnavailableKnownNuclearMW`, `...FossilMW`, `...HydroMW`, `...WindSolarMW`, `...OtherMW` | Column 5 by technology of the plant. Fossil is gas, hard coal, lignite, oil, peat and oil shale; Hydro is reservoir, pumped storage and run-of-river. |
| 13 | `UnavailableFinalMW` | The same sum from the last version of every record: what turned out. **An outcome, never an input.** |
| 14 | `UnitsOutKnown` | Number of plants with any capacity out, as announced by the cutoff. |
| 15 | `ReportingCapacityMW` | Installed capacity of all plants of the area that ever appear in the outage records: the denominator for a share. One number per area. |
| 16 | `IsValidValue` | False before the area's first outage record had been published: blank there means "no information", not "nothing out". |
| 17 | `IsAvailabilityVerified` | True wherever there is a value: every version's publication time is in the source. |

Not carried over from the other raw tables: the update-time, issue and note columns. This is a derived hourly table;
the versions themselves stay in the bulk files.

## What was announced against what turned out

Mean MW over the hours an area has values. "Correlation" and "mean gap" compare the announced series with the final one, hour by hour.

| Area | First hour with a value | Records | Versions | Plants | Reporting capacity MW | Announced, mean MW | Final, mean MW | Correlation | Mean gap MW |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

Over all areas the announced capacity out is {tot_k / tot_f:.0%} of the final one on average. The gap is mostly outages that ran
longer than announced and forced outages published after the cutoff.

Areas with no outage record at all in the source: {', '.join(none) if none else 'none'}.

## Limits

| # | Limit | What it means |
|---|---|---|
| 1 | **The cutoff is built in.** | The table answers "what was announced by 10:00 UTC on D-1". Another cutoff needs a rebuild (`CUTOFF_HOUR` in the script). |
| 2 | **Reporting differs by country.** | Some operators file many short records, some label nearly everything as forced, and a few small areas report almost nothing. Compare an area with itself over time, not areas with each other. |
| 3 | **Only large units.** | Units below 100 MW and plants below 200 MW are not in the item. |
| 4 | **Capacities are today's.** | A unit's installed capacity is the largest value in the master list, not the value at the time. |
| 5 | **DE-AT-LU holds Austrian units before October 2018.** | As in the price and load tables. |
| 6 | **A zero can be real or missing.** | After an area's first record, "no record" is read as "nothing out". Where an operator did not report for a period, that is wrong, and it cannot be told from the files. |

File size: {size / 1e6:.0f} MB.
"""


if __name__ == "__main__":
    build()

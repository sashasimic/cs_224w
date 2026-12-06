# ENTSO-E day-ahead wind and solar generation forecast

| | |
|---|---|
| Dataset id | `entsoe_wind_solar_forecast` |
| Version | **v1.0** |
| Bucket | `gs://cs224w-epgnn-datasets/entsoe_wind_solar_forecast/v1.0/` |
| Local file(s) | `datasets/entsoe_wind_solar_forecast_v1.0.md`, `datasets/entsoe_wind_solar_forecast_v1.0.parquet` |
| Source | ENTSO-E Transparency Platform, "Generation Forecasts for Wind and Solar" [14.1.D], day-ahead, through the RESTful API; Jan 2016 – Oct 2026 |

Not pinned in `configs/datasets.json`, like the other raw ENTSO-E tables, so a plain `pull` does not download it:

```bash
scripts/datasets/datasets.py pull entsoe_wind_solar_forecast@v1.0     # -> datasets/entsoe_wind_solar_forecast_v1.0.parquet and .md
```

```python
df = pd.read_parquet("datasets/entsoe_wind_solar_forecast_v1.0.parquet")
```

Version history:

| Version | What |
|---|---|
| v1.0 | first clean build: hourly averaging, negative/extreme screening, availability unverified |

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
| Areas | every area ENTSO-E publishes (bidding zones, control areas, countries) | only the 46 areas the project uses: its 45 zones, plus DE-AT-LU before the German split |
| Update time | one per record | none: the API returns the latest revision without a time |
| Interval length | a column of the file | not in the answer as delivered; derived from the spacing of the interval starts |
| Raw unit of download | one file per month | one request per area and calendar year: 496 requests, of which 25 answered "no data" |

DE-AT-LU was requested up to 2018-09-30 22:00 UTC and DE-LU from that hour, the splice `epgnn/zones.py` applies.
Outside those spans the two areas were not downloaded (issue category `NotRequested`), which is different from
"missing at the source".

## Findings

### A. Basic data quality and duplicates

Every interval starts on a quarter hour. No area has two values for the same interval and type. There are
**0 negative hourly values**.

**Transformation used:** area codes, names and area types are written exactly as in `entsoe_load_forecast` and
`entsoe_prices`, so the same joins and `epgnn.zones.zone_of` work unchanged.

### B. Mixed time resolutions

| Source resolution | Hourly values built from it (all three types together) |
|---|---|
| 15 minutes | 1,923,934 |
| 30 minutes | 143,280 |
| One hour | 5,943,633 |

Values are in MW, so sub-hourly values are **averaged**, not summed. An hourly value needs all 60 minutes of that
production type; otherwise it is blank.

**Transformation used:** duration-weighted hourly averages, noted in `TransformationNote`. Hourly source values are
copied unchanged. 4 type-hours had some but not all 60
minutes and are blank (issue category `PartialHour`).

### C. Missing history and gaps

The grid has **4,368,482 rows**: 46 areas × 94,967 hours (2016-01-01 00:00 to 2026-10-31 22:00 UTC, the grid of the
other raw tables).

| | Rows |
|---|---|
| At least one production type has a value | 3,982,697 |
| No value | 385,785 |
| ...of which not requested (the German split) | 94,967 |

Coverage differs a lot by area and year: see the tables at the end. Gaps are logged per area and production type as
`MissingBeforeFirst` (25 ranges), `MissingInternal` (1,666 ranges) and
`MissingAfterLast` (7 ranges).

**Transformation used:** one row per area and UTC hour. Missing values stay blank. No interpolation, forward filling
or backcasting.

### D. Production types an area does not report

- **Solar** is never reported by 2 areas: IE(SEM), Serbia (RS).
- **Wind Offshore** is never reported by 30 areas: Estonia (EE), SE1, SE2, SE3, SE4, IE(SEM), IT-Centre-North, IT-Centre-South, IT-North, IT-Sardinia, IT-Sicily, IT-South, IT-Calabria, Austria (AT), Bosnia and Herz. (BA), Bulgaria (BG), Switzerland (CH), Montenegro (ME), Serbia (RS), Czech Republic (CZ), Spain (ES), Finland (FI), Greece (GR), Croatia (HR), Hungary (HU), Lithuania (LT), Latvia (LV), Romania (RO), Slovenia (SI), Slovakia (SK).
- **Wind Onshore** is never reported by 2 areas: Czech Republic (CZ), Slovenia (SI).

A blank column for such an area means "not reported", which is not the same as zero output. Whether the area has
none of that technology or simply does not publish a forecast for it cannot be told from this item alone.

Reported, but zero in every hour: NO5 (Solar), NO5 (Wind Offshore), North Macedonia (MK) (Wind Offshore), NO1 (Solar), NO1 (Wind Offshore), NO2 (Solar), NO3 (Solar), NO3 (Wind Offshore), NO4 (Solar), NO4 (Wind Offshore). These carry no information either.

### E. Negative and extreme values

Zero is a normal value here (solar at night, calm wind), so it is **not** screened, unlike in the load table.
Flagged: values below zero (0 hours) and values above 5 × the 99th percentile of that
area's positive values for that type (1 hours). The screen is meant to catch unit errors; it does
not prove a flagged value wrong. Installed capacity was not available to check against.

**Transformation used:** values are kept, and the row gets `IsValidValue = false`. The flagged values are listed in
`flagged_values_v1.0.csv`. The percentile uses the full history, for auditing; thresholds for model
preprocessing must be fitted on training data only.

### F. Flat and zero runs

Logged as warnings and **not** marked invalid: 620 runs of one positive value for 24+
consecutive hours, and 176 runs of zero for 72+ hours. A long zero run can be real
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

- 4,368,482 unique area-hour rows, no gaps in the hour grid, 15 columns.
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
| 14 | `IssueIDs` | References to the issue log (`WSF-nnnnn`, separated by `;`). |
| 15 | `TransformationNote` | Set where sub-hourly values were averaged. |

Not built in this version: the `MarketDayCET`, `*_input`, `row_status` and `fix_*` columns that v1.1 added to the
load and price tables (masking and short-gap filling for model inputs).

## Files

| File | Purpose |
|---|---|
| `entsoe_wind_solar_forecast.parquet` (36 MB) | The table. |
| `entsoe_wind_solar_forecast.md` | This doc. |

Companion files, not in the bucket (`tmp/entsoe_wind_solar_forecast_build/`): `issue_log_v1.0.csv` (2,581 issues),
`area_summary_v1.0.csv` (coverage, first and last hour, resolution and the screening percentile per area and
type), `flagged_values_v1.0.csv` (1 values).

## What is ready to use

By project zone (DE-AT-LU before 2018-09-30 22:00 UTC, DE-LU from then), judged on the validation and test periods:

- **Covered (at least 98% of hours have solar or wind in both periods), 42 zones:** AT, BA, BE, BG, CH, CZ, DE_LU, DK_1, DK_2, EE, ES, FI, FR, GR, HR, HU, IT_CALA, IT_CNOR, IT_CSUD, IT_NORD, IT_SARD, IT_SICI, IT_SUD, LT, LV, ME, MK, NL, NO_1, NO_2, NO_3, NO_4, NO_5, PL, PT, RO, RS, SE_1, SE_2, SE_3, SE_4, SK
- **Partly covered, 2 zones:** IE_SEM, SI
- **No data in the test period, 1 zones:** GB

Share of hours with a value, in %:

| Zone | fit 2016-01 to 2024-03: solar | wind | validation 2024-04 to 2025-03: solar | wind | test 2025-04 to 2026-09: solar | wind |
|---|---:|---:|---:|---:|---:|---:|
| AT | 100 | 100 | 100 | 100 | 100 | 100 |
| BA | 16 | 32 | 99 | 99 | 99 | 99 |
| BE | 100 | 100 | 100 | 100 | 100 | 100 |
| BG | 98 | 99 | 99.8 | 100 | 98 | 99 |
| CH | 99.9 | 100 | 100 | 100 | 99.9 | 99.9 |
| CZ | 100 | 0 | 100 | 0 | 100 | 0 |
| DE_LU | 99.9 | 100 | 99.9 | 100 | 99.9 | 100 |
| DK_1 | 99.5 | 99.8 | 100 | 100 | 99 | 99 |
| DK_2 | 99.6 | 99.8 | 100 | 100 | 99 | 99 |
| EE | 43 | 99.6 | 100 | 100 | 99.6 | 99.6 |
| ES | 99.9 | 99.9 | 99 | 99 | 99.6 | 98 |
| FI | 56 | 99.7 | 100 | 100 | 99.8 | 100 |
| FR | 99 | 99 | 99.9 | 100 | 99.8 | 100 |
| GB | 66 | 66 | 0 | 0 | 0 | 0 |
| GR | 98 | 98 | 99.7 | 99.7 | 100 | 100 |
| HR | 46 | 46 | 100 | 100 | 100 | 100 |
| HU | 64 | 99.8 | 100 | 100 | 100 | 99.9 |
| IE_SEM | 0 | 91 | 0 | 99 | 0 | 95 |
| IT_CALA | 39 | 39 | 99 | 99 | 99.8 | 99.8 |
| IT_CNOR | 97 | 99.7 | 99 | 99 | 99.8 | 99.8 |
| IT_CSUD | 97 | 99.7 | 99 | 99 | 99.8 | 99.8 |
| IT_NORD | 97 | 99.7 | 99 | 99 | 99.8 | 99.8 |
| IT_SARD | 97 | 99.7 | 99 | 99 | 99.8 | 99.8 |
| IT_SICI | 97 | 99.7 | 99 | 99 | 99.8 | 99.8 |
| IT_SUD | 97 | 99.7 | 99 | 99 | 99.8 | 99.8 |
| LT | 99 | 99 | 99.9 | 99.9 | 99.9 | 99.9 |
| LV | 0 | 99.9 | 98 | 100 | 100 | 100 |
| ME | 46 | 60 | 100 | 100 | 100 | 100 |
| MK | 11 | 92 | 99.7 | 99.7 | 100 | 100 |
| NL | 99.9 | 99.9 | 100 | 100 | 100 | 100 |
| NO_1 | 99.9 | 99.9 | 100 | 100 | 100 | 100 |
| NO_2 | 99.9 | 99.9 | 100 | 100 | 100 | 100 |
| NO_3 | 99.9 | 99.9 | 100 | 100 | 100 | 100 |
| NO_4 | 99.9 | 99.9 | 100 | 100 | 100 | 100 |
| NO_5 | 99.9 | 99.9 | 100 | 100 | 100 | 100 |
| PL | 48 | 99.9 | 100 | 100 | 100 | 100 |
| PT | 95 | 95 | 99.7 | 99.7 | 99 | 99 |
| RO | 99.8 | 99.8 | 100 | 100 | 100 | 100 |
| RS | 0 | 24 | 0 | 99.7 | 0 | 99.6 |
| SE_1 | 28 | 99.7 | 100 | 100 | 99 | 99 |
| SE_2 | 28 | 99.7 | 100 | 100 | 99 | 99 |
| SE_3 | 28 | 99.7 | 100 | 100 | 99 | 99 |
| SE_4 | 28 | 99.7 | 100 | 100 | 99 | 99 |
| SI | 99 | 0 | 88 | 0 | 94 | 0 |
| SK | 99.7 | 99.7 | 100 | 100 | 99.8 | 99.8 |

"wind" means onshore or offshore. "–" would mean the zone has no rows in the period.

## Coverage by area and year

Share of hours in which at least one production type has a value, in %:

| Area | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Estonia (EE) | 100 | 99.7 | 99.9 | 100 | 100 | 99.7 | 98 | 99.7 | 100 | 99.7 | 99.6 |
| SE1 | 99.7 | 100 | 99 | 99.7 | 100 | 100 | 99 | 100 | 100 | 99 | 99 |
| SE2 | 99.7 | 100 | 99 | 99.7 | 100 | 100 | 99 | 100 | 100 | 99 | 99 |
| SE3 | 99.7 | 100 | 99 | 99.7 | 100 | 100 | 99 | 100 | 100 | 99 | 99 |
| SE4 | 99.7 | 100 | 99 | 99.7 | 100 | 100 | 99 | 100 | 100 | 99 | 99 |
| NO5 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 100 | 99 | 100 | 100 | 100 | 100 |
| IE(SEM) | 90 | 97 | 99 | 100 | 99.7 | 97 | 56 | 84 | 99 | 95 | 96 |
| DE-AT-LU | 100 | 100 | 75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| IT-Centre-North | 100 | 100 | 100 | 100 | 100 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| IT-Centre-South | 100 | 100 | 100 | 100 | 100 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| IT-North | 100 | 100 | 100 | 100 | 100 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| IT-Sardinia | 100 | 100 | 100 | 100 | 100 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| IT-Sicily | 100 | 100 | 100 | 100 | 100 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| IT-South | 100 | 100 | 100 | 100 | 100 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| DE-LU | 0 | 0 | 25 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| IT-Calabria | 0 | 0 | 0 | 0 | 0.1 | 100 | 99.7 | 99 | 99 | 99.7 | 100 |
| Austria (AT) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Bosnia and Herz. (BA) | 0 | 0 | 0 | 0 | 0 | 41 | 99 | 99 | 99 | 98 | 100 |
| Belgium (BE) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Bulgaria (BG) | 99 | 99.7 | 99.9 | 99 | 99 | 99 | 98 | 99 | 100 | 99.6 | 100 |
| Switzerland (CH) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 99.9 | 100 |
| Montenegro (ME) | 0 | 27 | 50 | 41 | 54 | 100 | 100 | 99 | 100 | 100 | 100 |
| Serbia (RS) | 0 | 0 | 0 | 0 | 0 | 0 | 77 | 98 | 99 | 99 | 100 |
| Czech Republic (CZ) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| DK1 | 100 | 100 | 100 | 100 | 99 | 99 | 100 | 100 | 100 | 99.5 | 99.6 |
| DK2 | 100 | 100 | 100 | 100 | 99 | 99 | 100 | 100 | 100 | 99 | 99.6 |
| Spain (ES) | 100 | 100 | 100 | 100 | 100 | 100 | 99.9 | 100 | 100 | 100 | 99 |
| Finland (FI) | 99.7 | 99 | 99.7 | 99 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| France (FR) | 99 | 99.9 | 99.7 | 99.7 | 99 | 99 | 99.8 | 99.7 | 100 | 100 | 99.9 |
| GB | 100 | 100 | 100 | 99.7 | 100 | 45 | 0 | 0 | 0 | 0 | 0 |
| Greece (GR) | 100 | 100 | 100 | 90 | 92 | 100 | 100 | 100 | 99.7 | 100 | 99.6 |
| Croatia (HR) | 0 | 0 | 0 | 0 | 57 | 100 | 100 | 100 | 100 | 100 | 100 |
| Hungary (HU) | 99 | 99.7 | 99 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Lithuania (LT) | 94 | 98 | 99 | 99.7 | 100 | 100 | 100 | 100 | 99.9 | 100 | 99.9 |
| Latvia (LV) | 100 | 100 | 99.7 | 99.7 | 99.7 | 100 | 100 | 100 | 100 | 100 | 100 |
| North Macedonia (MK) | 58 | 87 | 96 | 95 | 98 | 98 | 100 | 100 | 99 | 100 | 100 |
| Netherlands (NL) | 100 | 100 | 99.7 | 100 | 100 | 100 | 100 | 99.7 | 100 | 100 | 100 |
| NO1 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 100 | 99 | 100 | 100 | 100 | 100 |
| NO2 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 100 | 99 | 100 | 100 | 100 | 100 |
| NO3 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 100 | 99 | 100 | 100 | 100 | 100 |
| NO4 | 99.9 | 99.9 | 99.9 | 99.9 | 99.9 | 100 | 99 | 100 | 100 | 100 | 100 |
| Poland (PL) | 99.7 | 100 | 100 | 99.7 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Portugal (PT) | 97 | 99 | 80 | 92 | 99 | 98 | 99.7 | 98 | 99 | 99 | 100 |
| Romania (RO) | 100 | 100 | 99.7 | 100 | 100 | 99 | 100 | 100 | 100 | 100 | 100 |
| Slovenia (SI) | 100 | 97 | 99.7 | 99.9 | 99 | 100 | 100 | 98 | 90 | 88 | 99 |
| Slovakia (SK) | 99 | 100 | 100 | 99 | 99.7 | 100 | 100 | 99 | 100 | 100 | 99.6 |

## Production types by area

First day with a value and number of complete hours per type; last column: source resolutions seen (minutes).

| Area | AreaCode | Solar from | Solar hours | Wind onshore from | Wind onshore hours | Wind offshore from | Wind offshore hours | Resolution |
|---|---|---|---:|---|---:|---|---:|---|
| Estonia (EE) | 10Y1001A1001A39I | 2020-09-01 | 53,713 | 2016-01-01 | 94,629 | – | 0 | 60 |
| SE1 | 10Y1001A1001A44P | 2021-12-01 | 42,888 | 2016-01-01 | 94,654 | – | 0 | 15/60 |
| SE2 | 10Y1001A1001A45N | 2021-12-01 | 42,888 | 2016-01-01 | 94,654 | – | 0 | 15/60 |
| SE3 | 10Y1001A1001A46L | 2021-12-01 | 42,888 | 2016-01-01 | 94,654 | – | 0 | 15/60 |
| SE4 | 10Y1001A1001A47J | 2021-12-01 | 42,888 | 2016-01-01 | 94,654 | – | 0 | 15/60 |
| NO5 | 10Y1001A1001A48H | 2016-01-01 | 94,914 | 2016-01-01 | 94,914 | 2016-01-01 | 44,106 | 15/60 |
| IE(SEM) | 10Y1001A1001A59C | – | 0 | 2016-01-01 | 87,485 | – | 0 | 60 |
| DE-AT-LU | 10Y1001A1001A63L | 2016-01-01 | 24,094 | 2016-01-01 | 24,094 | 2016-01-01 | 24,094 | 15 |
| IT-Centre-North | 10Y1001A1001A70O | 2016-01-01 | 93,020 | 2016-01-01 | 94,701 | – | 0 | 15/60 |
| IT-Centre-South | 10Y1001A1001A71M | 2016-01-01 | 93,020 | 2016-01-01 | 94,701 | – | 0 | 15/60 |
| IT-North | 10Y1001A1001A73I | 2016-01-01 | 93,020 | 2016-01-01 | 94,701 | – | 0 | 15/60 |
| IT-Sardinia | 10Y1001A1001A74G | 2016-01-01 | 93,020 | 2016-01-01 | 94,701 | – | 0 | 15/60 |
| IT-Sicily | 10Y1001A1001A75E | 2016-01-01 | 93,020 | 2016-01-01 | 94,701 | – | 0 | 15/60 |
| IT-South | 10Y1001A1001A788 | 2016-01-01 | 93,020 | 2016-01-01 | 94,701 | – | 0 | 15/60 |
| DE-LU | 10Y1001A1001A82H | 2018-09-30 | 70,870 | 2018-09-30 | 70,870 | 2018-09-30 | 70,873 | 15 |
| IT-Calabria | 10Y1001C--00096J | 2020-12-31 | 50,878 | 2020-12-31 | 50,854 | – | 0 | 15/60 |
| Austria (AT) | 10YAT-APG------L | 2016-01-01 | 94,967 | 2016-01-01 | 94,967 | – | 0 | 15 |
| Bosnia and Herz. (BA) | 10YBA-JPCC-----D | 2022-06-20 | 33,770 | 2021-08-02 | 45,577 | – | 0 | 60 |
| Belgium (BE) | 10YBE----------2 | 2016-01-01 | 94,967 | 2016-01-01 | 94,967 | 2016-01-01 | 94,967 | 15/60 |
| Bulgaria (BG) | 10YCA-BULGARIA-R | 2016-01-01 | 93,220 | 2016-01-01 | 94,196 | – | 0 | 60 |
| Switzerland (CH) | 10YCH-SWISSGRIDZ | 2016-01-01 | 94,940 | 2016-01-01 | 94,964 | – | 0 | 60 |
| Montenegro (ME) | 10YCS-CG-TSO---S | 2020-06-21 | 55,633 | 2017-06-22 | 66,097 | – | 0 | 60 |
| Serbia (RS) | 10YCS-SERBIATSOV | – | 0 | 2022-03-22 | 40,029 | – | 0 | 60 |
| Czech Republic (CZ) | 10YCZ-CEPS-----N | 2016-01-01 | 94,967 | – | 0 | – | 0 | 15/60 |
| DK1 | 10YDK-1--------W | 2016-01-01 | 94,559 | 2016-01-01 | 94,588 | 2016-01-01 | 94,655 | 15/60 |
| DK2 | 10YDK-2--------M | 2016-01-01 | 94,509 | 2016-01-01 | 94,607 | 2016-01-01 | 94,679 | 15/60 |
| Spain (ES) | 10YES-REE------0 | 2016-01-01 | 94,798 | 2016-01-01 | 94,582 | – | 0 | 15/60 |
| Finland (FI) | 10YFI-1--------U | 2019-07-05 | 63,266 | 2016-01-01 | 94,781 | – | 0 | 15/60 |
| France (FR) | 10YFR-RTE------C | 2016-01-01 | 94,393 | 2016-01-01 | 94,426 | 2023-08-06 | 28,368 | 15/60 |
| GB | 10YGB----------A | 2016-01-01 | 47,760 | 2016-01-01 | 47,760 | 2016-01-01 | 47,760 | 30 |
| Greece (GR) | 10YGR-HTSO-----Y | 2016-01-01 | 93,261 | 2016-01-01 | 93,237 | – | 0 | 15/60 |
| Croatia (HR) | 10YHR-HEP------M | 2020-06-05 | 56,089 | 2020-06-05 | 56,089 | – | 0 | 15/60 |
| Hungary (HU) | 10YHU-MAVIR----U | 2018-12-31 | 68,664 | 2016-01-01 | 94,814 | – | 0 | 15 |
| Lithuania (LT) | 10YLT-1001A0008Q | 2016-01-01 | 94,125 | 2016-01-01 | 94,077 | – | 0 | 15/60 |
| Latvia (LV) | 10YLV-1001A00074 | 2024-04-06 | 22,514 | 2016-01-01 | 94,895 | – | 0 | 15/60 |
| North Macedonia (MK) | 10YMK-MEPSO----8 | 2023-05-09 | 30,457 | 2016-01-01 | 88,895 | 2016-05-14 | 30,505 | 60 |
| Netherlands (NL) | 10YNL----------L | 2016-01-01 | 94,919 | 2016-01-01 | 94,919 | 2016-01-01 | 94,919 | 15 |
| NO1 | 10YNO-1--------2 | 2016-01-01 | 94,914 | 2016-01-01 | 94,914 | 2016-01-01 | 44,106 | 15/60 |
| NO2 | 10YNO-2--------T | 2016-01-01 | 94,914 | 2016-01-01 | 94,914 | 2016-01-01 | 54,115 | 15/60 |
| NO3 | 10YNO-3--------J | 2016-01-01 | 94,914 | 2016-01-01 | 94,914 | 2016-01-01 | 44,106 | 15/60 |
| NO4 | 10YNO-4--------9 | 2016-01-01 | 94,914 | 2016-01-01 | 94,914 | 2016-01-01 | 44,106 | 15/60 |
| Poland (PL) | 10YPL-AREA-----S | 2020-04-09 | 57,505 | 2016-01-01 | 94,919 | 2026-06-17 | 3,265 | 15/60 |
| Portugal (PT) | 10YPT-REN------W | 2016-01-01 | 91,534 | 2016-01-01 | 91,557 | 2020-05-31 | 55,702 | 60 |
| Romania (RO) | 10YRO-TEL------P | 2016-01-01 | 94,871 | 2016-01-01 | 94,871 | – | 0 | 15/60 |
| Slovenia (SI) | 10YSI-ELES-----O | 2016-01-01 | 92,444 | – | 0 | – | 0 | 15/60 |
| Slovakia (SK) | 10YSK-SEPS-----K | 2016-01-01 | 94,727 | 2016-01-01 | 94,727 | – | 0 | 15/60 |

## Open items

| # | Issue | What can be done |
|---|---|---|
| 1 | **Availability at the cutoff is unverified for every area.** | Find publication times (an archive with timestamps, or the operators' own sites), or describe any experiment as using forecasts that may not have existed at the cutoff. |
| 2 | **Coverage is uneven:** some zones have no forecast in the test period, others start late. | Use a has-value flag per zone and type, or restrict experiments to the covered zones. Do not fill from neighbours. |
| 3 | **A blank type column is "not reported", not zero.** | Decide per zone whether a missing type means no fleet (zero) or no publication (unknown) before building features. |
| 4 | **No capacity check.** | Download installed capacity [14.1.A] to turn MW into capacity factors and to tighten the extreme-value screen. |
| 5 | **Flat and zero runs are only warnings.** | Review `issue_log_v1.0.csv` before relying on a zone with many of them. |

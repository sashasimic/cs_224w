# ENTSO-E generation outages: capacity out per bidding zone and hour, as announced by the cutoff

| | |
|---|---|
| Dataset id | `entsoe_generation_outages` |
| Version | **v1.0** |
| Bucket | `gs://cs224w-epgnn-datasets/entsoe_generation_outages/v1.0/` |
| Local file(s) | `datasets/entsoe_generation_outages_v1.0.md`, `datasets/entsoe_generation_outages_v1.0.parquet` |
| Source | ENTSO-E Transparency Platform, "Unavailability of Production and Generation Units" [15.1.A-D], bulk files of the File Library; Jan 2016 – Oct 2026 |

Not pinned in `configs/datasets.json` on `main`, like the other raw ENTSO-E tables; a branch whose code reads it pins it:

```bash
scripts/datasets/datasets.py pull entsoe_generation_outages@v1.0     # -> datasets/entsoe_generation_outages_v1.0.parquet and .md (add --pin on a branch that reads it)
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
time it was published**. In the areas used here there are 1,430,983 records with 8,201,126 versions;
71% of the records were revised at least once and the most revised one has 1109 versions.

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

One row per area and UTC hour: 46 areas × 94,967 hours = 4,368,482 rows, 2016-01-01 00:00 to 2026-10-31 22:00 UTC.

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
| France (FR) | 2016-01-01 | 74,386 | 211,489.0 | 184.0 | 101,884 | 25,474 | 25,457 | 0.98 | 1,478 |
| GB | 2016-01-01 | 191,540 | 1,358,813.0 | 113.0 | 86,269 | 19,416 | 18,885 | 0.89 | 1,416 |
| DE-LU | 2016-01-01 | 322,247 | 682,873.0 | 144.0 | 97,007 | 11,767 | 12,814 | 0.99 | 1,173 |
| Spain (ES) | 2016-01-01 | 64,008 | 3,329,591.0 | 182.0 | 98,005 | 10,300 | 10,886 | 0.98 | 707 |
| Poland (PL) | 2016-01-01 | 79,304 | 144,154.0 | 71.0 | 42,429 | 6,107 | 5,435 | 0.68 | 1,248 |
| IT-North | 2016-01-01 | 37,701 | 93,805.0 | 125.0 | 46,749 | 5,391 | 5,444 | 0.98 | 355 |
| Netherlands (NL) | 2016-01-01 | 27,070 | 117,679.0 | 48.0 | 27,076 | 4,451 | 4,704 | 0.93 | 485 |
| DE-AT-LU | 2016-01-01 | 192,249 | 517,999.0 | 161.0 | 104,573 | 4,080 | 4,248 | 1.00 | 282 |
| Czech Republic (CZ) | 2016-01-01 | 119,356 | 208,424.0 | 24.0 | 15,485 | 3,797 | 3,894 | 0.91 | 431 |
| Switzerland (CH) | 2016-01-01 | 31,114 | 106,804.0 | 31.0 | 15,690 | 2,896 | 2,958 | 0.96 | 154 |
| Belgium (BE) | 2016-01-01 | 10,635 | 23,681.0 | 43.0 | 17,560 | 2,572 | 2,764 | 0.93 | 349 |
| Romania (RO) | 2016-01-01 | 8,008 | 12,889.0 | 31.0 | 14,113 | 2,001 | 2,102 | 0.96 | 237 |
| SE3 | 2016-01-01 | 1,742 | 5,877.0 | 19.0 | 11,265 | 1,807 | 1,880 | 0.98 | 98 |
| IT-Centre-South | 2016-02-18 | 22,939 | 54,463.0 | 36.0 | 16,715 | 1,781 | 1,824 | 0.97 | 205 |
| Austria (AT) | 2016-01-01 | 11,626 | 29,866.0 | 37.0 | 12,557 | 1,587 | 1,434 | 0.86 | 291 |
| Hungary (HU) | 2016-01-01 | 69,717 | 928,281.0 | 77.0 | 17,231 | 1,581 | 1,798 | 0.59 | 545 |
| Bulgaria (BG) | 2016-05-28 | 1,417 | 3,039.0 | 17.0 | 8,721 | 1,409 | 1,348 | 0.97 | 144 |
| Greece (GR) | 2016-01-01 | 86,159 | 95,034.0 | 45.0 | 14,392 | 1,242 | 1,572 | 0.90 | 399 |
| Serbia (RS) | 2016-01-01 | 4,186 | 25,312.0 | 12.0 | 7,606 | 1,191 | 1,225 | 0.81 | 275 |
| NO2 | 2016-01-01 | 5,238 | 12,393.0 | 21.0 | 8,095 | 1,170 | 1,181 | 0.98 | 63 |
| Portugal (PT) | 2016-01-01 | 24,363 | 39,079.0 | 33.0 | 11,995 | 975 | 1,033 | 0.93 | 135 |
| IT-Sicily | 2016-01-01 | 6,643 | 16,763.0 | 24.0 | 7,625 | 971 | 991 | 0.96 | 116 |
| IT-South | 2016-10-12 | 2,934 | 5,912.0 | 14.0 | 7,804 | 897 | 920 | 0.98 | 66 |
| IE(SEM) | 2016-01-01 | 8,229 | 10,732.0 | 29.0 | 8,614 | 817 | 904 | 0.93 | 110 |
| Finland (FI) | 2016-01-01 | 1,987 | 7,651.0 | 34.0 | 11,044 | 811 | 849 | 0.97 | 70 |
| NO5 | 2016-01-01 | 3,561 | 7,819.0 | 22.0 | 8,086 | 673 | 648 | 0.97 | 70 |
| DK1 | 2016-01-01 | 1,836 | 4,889.0 | 24.0 | 8,376 | 650 | 596 | 0.92 | 114 |
| IT-Calabria | 2020-12-29 | 4,414 | 8,576.0 | 10.0 | 4,167 | 641 | 653 | 0.97 | 40 |
| DK2 | 2016-01-01 | 1,261 | 4,168.0 | 13.0 | 6,052 | 588 | 631 | 0.82 | 151 |
| Estonia (EE) | 2016-01-01 | 1,720 | 6,487.0 | 3.0 | 2,111 | 508 | 523 | 0.97 | 37 |
| IT-Centre-North | 2016-01-01 | 974 | 1,828.0 | 14.0 | 3,456 | 502 | 508 | 0.98 | 16 |
| NO4 | 2016-01-01 | 1,569 | 3,720.0 | 10.0 | 3,849 | 456 | 458 | 0.89 | 71 |
| SE1 | 2016-01-01 | 4,055 | 12,145.0 | 19.0 | 6,454 | 453 | 478 | 0.94 | 59 |
| SE4 | 2016-01-01 | 265 | 642.0 | 4.0 | 1,600 | 441 | 401 | 0.82 | 53 |
| Slovenia (SI) | 2016-01-01 | 1,154 | 2,320.0 | 6.0 | 2,811 | 272 | 455 | 0.70 | 199 |
| Slovakia (SK) | 2018-03-20 | 906 | 96,303.0 | 7.0 | 4,963 | 265 | 312 | 0.76 | 125 |
| IT-Sardinia | 2016-01-01 | 2,101 | 4,318.0 | 14.0 | 3,546 | 263 | 286 | 0.92 | 38 |
| Lithuania (LT) | 2016-01-01 | 335 | 924.0 | 6.0 | 2,860 | 261 | 255 | 0.97 | 12 |
| Latvia (LV) | 2016-01-01 | 322 | 732.0 | 5.0 | 2,417 | 245 | 245 | 0.94 | 20 |
| SE2 | 2016-01-01 | 919 | 2,257.0 | 18.0 | 4,745 | 115 | 111 | 0.86 | 23 |
| North Macedonia (MK) | 2016-05-14 | 165 | 166.0 | 4.0 | 1,088 | 105 | 127 | 0.88 | 22 |
| NO1 | 2016-01-01 | 204 | 487.0 | 3.0 | 800 | 62 | 64 | 0.96 | 6 |
| Montenegro (ME) | 2016-07-26 | 88 | 134.0 | 3.0 | 859 | 51 | 63 | 0.88 | 14 |
| NO3 | 2016-01-01 | 168 | 436.0 | 6.0 | 1,339 | 20 | 21 | 0.96 | 2 |
| Bosnia and Herz. (BA) | 2021-12-01 | 168 | 172.0 | 5.0 | 1,984 | 5 | 186 | 0.09 | 181 |

Over all areas the announced capacity out is 98% of the final one on average. The gap is mostly outages that ran
longer than announced and forced outages published after the cutoff.

Areas with no outage record at all in the source: Croatia (HR).

## Limits

| # | Limit | What it means |
|---|---|---|
| 1 | **The cutoff is built in.** | The table answers "what was announced by 10:00 UTC on D-1". Another cutoff needs a rebuild (`CUTOFF_HOUR` in the script). |
| 2 | **Reporting differs by country.** | Some operators file many short records, some label nearly everything as forced, and a few small areas report almost nothing. Compare an area with itself over time, not areas with each other. |
| 3 | **Only large units.** | Units below 100 MW and plants below 200 MW are not in the item. |
| 4 | **Capacities are today's.** | A unit's installed capacity is the largest value in the master list, not the value at the time. |
| 5 | **DE-AT-LU holds Austrian units before October 2018.** | As in the price and load tables. |
| 6 | **A zero can be real or missing.** | After an area's first record, "no record" is read as "nothing out". Where an operator did not report for a period, that is wrong, and it cannot be told from the files. |

File size: 22 MB.

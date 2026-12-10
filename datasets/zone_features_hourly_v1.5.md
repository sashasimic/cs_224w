# Zone features: the hourly target and inputs per bidding zone

| | |
|---|---|
| Dataset id | `zone_features_hourly` |
| Version | **v1.4** |
| Bucket | `gs://cs224w-epgnn-datasets/zone_features_hourly/v1.4/` |
| Local file(s) | `datasets/zone_features_hourly_v1.4.md`, `datasets/zone_features_hourly_v1.4.parquet` |
| Source | v1.0: Sophie-An's pipeline (`python -m epgnn.pipeline.build`, branch `skl`) on her base table `zone_nodes_hourly` v1.0, `zone_edges_hourly` v1.0 and the Core JAO views (`jao_core_hourly_views`); v1.1 to v1.4: columns added by Sasha's scripts (see the sections on each version) |

Version history:

| Version | What |
|---|---|
| v1.0 | first build (27 Nov 2026): 4,240,035 rows, key `ts_utc, zone`, 45 zones, 67 columns |
| v1.1 | v1.0 unchanged plus twelve wind and solar forecast columns (`ws_*`), 79 columns; added outside the pipeline, see *What changed in v1.1* |
| v1.2 | v1.1 unchanged plus nine generation-outage columns (`outage_*`), 88 columns; added outside the pipeline, see *What changed in v1.2* |
| v1.3 | v1.2 unchanged plus nine morning-weather columns (`gfs_*`), 97 columns; added outside the pipeline, see *What changed in v1.3* |
| v1.4 | v1.3 with the nine morning-weather columns (`gfs_*`) rebuilt for all 45 zones (ten in v1.3), the other 88 columns unchanged, 97 columns; see *What changed in v1.4* |

This description was revised on 7 Dec 2026 (the data file is unchanged): the column list now names all 97 columns,
with their meaning, timing and coverage, and the description of the base columns, which was the doc of
`zone_nodes_hourly` v1.0, is merged in.

**Reading it.** On branch `main` the model code reads it through `epgnn/data/tables.py`: `nodes()` returns the 27
base columns, `engineered(cols)` any of the others, in the same row order. On branch `skl` it is read by
`epgnn/pipeline/tensors.py` (all `gat_scope` runs), `epgnn/models/asof.py` (the `*_asof` baselines) and the figure
scripts, as `features/v1/zone_features_hourly.parquet`; link it there after `scripts/datasets/datasets.py pull`:

```bash
mkdir -p features/v1 && ln -sf ../../datasets/zone_features_hourly_v1.4.parquet features/v1/zone_features_hourly.parquet
for f in constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done
```

Rebuild v1.0 with `PYTHONPATH=. python -m epgnn.pipeline.build` on branch `skl` (needs the Core JAO views for the
`jao_*` columns and the constraint tables; `--skip-jao` leaves them empty).

## The table

One row per bidding zone and hour: 4,240,035 rows, 45 zones x 94,223 hours, a complete grid (every zone has every
hour), sorted by `zone` then `ts_utc`. Key `ts_utc, zone`. The hours run from 31 Dec 2015 23:00 UTC, the first hour of
delivery day 1 Jan 2016 in Brussels, to 30 Sep 2026 21:00 UTC. 97 columns.

**Timing.** The forecast for delivery day D is made at the cutoff, 10:00 UTC on D-1. The last column of each table
below says whether a column is known then for every hour of D:
- **known**: may be a day-D input;
- **outcome**: observed on day D itself; never a day-D input, but fine in a history window that ends at the cutoff;
- **after the cutoff**: published or observed after the cutoff for some or all hours of D;
- **conditional**: published before the cutoff by the source's schedule, but the table has no publication time.

**Coverage** is the share of the 4,240,035 rows that have a value, where it is below 100%.

## Columns

### Keys and calendar (14)

| Column | Meaning | Timing |
|---|---|---|
| `ts_utc` | start of the hour, UTC | known |
| `zone` | bidding-zone code, e.g. `DE_LU`, `NO_2`, `IT_NORD` | known |
| `delivery_date` | the Brussels calendar day the hour belongs to (YYYY-MM-DD): the day the auction prices | known |
| `hour_local` | hour of the day in Brussels time, 0 to 23; a day has 23 or 25 hours at the clock changes | known |
| `dow` | day of the week, 0 = Monday to 6 = Sunday | known |
| `month` | month, 1 to 12 | known |
| `hour_sin`, `hour_cos` | sin and cos of 2π · `hour_local` / 24 | known |
| `dow_sin`, `dow_cos` | sin and cos of 2π · `dow` / 7 | known |
| `month_sin`, `month_cos` | sin and cos of 2π · (`month` - 1) / 12 | known |
| `is_weekend` | 1 on Saturday and Sunday (`dow` >= 5), else 0 | known |
| `split` | `pretrain`, `train`, `val` or `test` by delivery day, written at build time; a label only: `configs/splits.json` defines the split | - |

### Target (3)

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `price` | day-ahead price, EUR/MWh: **the target**. Null where invalid or where the zone has no price | outcome | 91% |
| `has_price` | `price` is not null: the mask of every loss and score | outcome | |
| `price_filled` | the price-lag inputs of this hour came from a gap fill | known | |

### Prices of earlier days (10)

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `price_lag24` | price of 24 hours earlier (short gaps filled) | known: the D-1 auction was published on D-2 | 91% |
| `price_lag168` | price of 168 hours (one week) earlier | known | 91% |
| `price_wk_change` | `price_lag24` - `price_lag168` | known | 91% |
| `price_d1_mean`, `price_d1_min`, `price_d1_max`, `price_d1_std` | mean, minimum, maximum and standard deviation of the day's `price_lag24` values: yesterday's prices. On the 25-hour day they include one price of day D itself; `epgnn/data/samples.py` rebuilds them from the 24 slots that read D-1 | known | 91% |
| `europe_price_lag24` | mean of `price_lag24` over all zones at that hour | known | |
| `price_lag24_vs_europe` | `price_lag24` - `europe_price_lag24` | known | 91% |
| `nb_price_lag24` | mean of `price_lag24` over the zone's interconnected neighbours that have one | known | 98% |

### Load forecast (5)

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `load_fc` | ENTSO-E's day-ahead load forecast, MW | known (published two hours before gate closure; ENTSO-E's update times are later than the delivery hours, so later revisions cannot be ruled out) | 97% |
| `load_fc_lag168` | `load_fc` of 168 hours earlier | known | 97% |
| `load_fc_wk_change` | `load_fc` / `load_fc_lag168` - 1 | known | 96% |
| `load_fc_ramp` | `load_fc` - `load_fc` of one hour earlier | known | 97% |
| `load_fc_day_rel` | `load_fc` / its mean over the delivery day | known | 97% |

### Flows (2)

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `net_import` | physical imports minus exports with the other zones of the table, MW | outcome | 96% |
| `net_import_lag48` | `net_import` of 48 hours earlier | known | 96% |

### Observed weather (18)

From PECD / ERA5 (`weather_hourly` v1.1), per zone and hour.

| Column | Meaning | Timing |
|---|---|---|
| `temp_pw` | temperature, population-weighted, degrees Celsius | outcome (a day-D input only as a perfect-forecast ablation) |
| `temp_anom` | temperature anomaly against the zone's normal | outcome |
| `wind_cf`, `solar_cf` | wind and solar capacity factors | outcome |
| `low_wind` | 0/1 low-wind flag | outcome |
| `temp_pw_lag24`, `temp_anom_lag24`, `wind_cf_lag24`, `solar_cf_lag24` | the same of 24 hours earlier | after the cutoff for the hours of D after 10:00 UTC, whose value 24 hours earlier was observed after the cutoff |
| `temp_pw_lag48`, `temp_anom_lag48`, `wind_cf_lag48`, `solar_cf_lag48` | the same of 48 hours earlier | known |
| `temp_pw_asof`, `temp_anom_asof`, `wind_cf_asof`, `solar_cf_asof` | the 24-hour value where it was observed by the cutoff, else the 48-hour value: the last observation of that clock hour known at the cutoff | known |
| `heat_stress` | max(`temp_anom_asof`, 0) | known |

### Flow-based constraints of the Core region, from JAO (15)

The 12 Core zones are AT, BE, CZ, DE_LU, FR, HR, HU, NL, PL, RO, SI and SK; the domain exists from 8 Jun 2022 22:00 UTC
(the first hour of delivery day 9 Jun 2022). Every column but `in_core` is empty for the other 33 zones and before
that date (about 11% of rows have a value). Five domain days of 2026 are missing.

| Column | Meaning | Timing |
|---|---|---|
| `in_core` | the zone is one of the 12 Core zones | known |
| `n_presolved`, `min_ram_ratio` | from the base table: the number of presolved constraints of the hour and their smallest RAM/Fmax. **Not zone-specific**: the relevance test is PTDF != 0, which nearly every constraint passes for every zone, so all Core zones get the same value in an hour; the count includes synthetic constraints | conditional (the domain of day D) |
| `jao_n_exposed`, `jao_min_ram_exposed`, `jao_tightness`, `jao_amr_share_exposed`, `jao_min_ram_grid_exposed`, `jao_tightness_grid` | for each Core zone, over the constraints it loads (zone-to-rest PTDF of 0.05 or more in absolute value): how many; their smallest RAM/Fmax; their scarcity 1 - min(RAM/Fmax, 1), averaged with the PTDF as weight; the share whose margin was lifted by the minimum-RAM rule (AMR > 0); the smallest (RAM - AMR)/Fmax; the scarcity without the AMR | conditional: the domain of day D, published by JAO at 10:30 Brussels time on D-1 |
| `jao_n_exposed_lag24`, `jao_min_ram_exposed_lag24`, `jao_tightness_lag24`, `jao_amr_share_exposed_lag24`, `jao_min_ram_grid_exposed_lag24`, `jao_tightness_grid_lag24` | the same six of 24 hours earlier: the domain of D-1 | known |

### Wind and solar forecasts of ENTSO-E (12, from v1.1)

Definitions and coverage are in *What changed in v1.1*.

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `ws_solar_share`, `ws_wind_share` | ENTSO-E's day-ahead solar and wind forecast, each over `load_fc` | after the cutoff (due by 18:00 Brussels time on D-1) | 78%, 88% |
| `ws_residual_rel` | (`load_fc` - solar - wind) / the zone's mean `load_fc` over the previous 365 days | after the cutoff | 92% |
| `ws_res_share_wk_change` | (solar + wind) / `load_fc` minus the same 168 hours earlier | after the cutoff | 92% |
| `ws_nb_res_share` | (solar + wind) / `load_fc` averaged over the interconnected neighbours | after the cutoff | 97% |
| `ws_europe_res_share` | sum of solar + wind over the sum of `load_fc` across all zones | after the cutoff | |
| `ws_solar_share_lag24`, `ws_wind_share_lag24`, `ws_residual_rel_lag24`, `ws_res_share_wk_change_lag24`, `ws_nb_res_share_lag24`, `ws_europe_res_share_lag24` | the same six of 24 hours earlier: the forecast for D-1, due on the evening of D-2 | known | 78%, 88%, 91%, 92%, 97%, 100% |

### Generation outages (9, from v1.2)

Capacity out as announced by the cutoff, from every version of every ENTSO-E outage record published by 10:00 UTC on
D-1. Definitions and coverage are in *What changed in v1.2*.

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `outage_share` | capacity out / installed capacity of the plants that report outages | known | 95% |
| `outage_load_rel` | capacity out / the zone's mean `load_fc` over the previous 365 days | known | 92% |
| `outage_wk_change` | `outage_load_rel` minus its value 168 hours earlier | known | 92% |
| `outage_forced_rel`, `outage_nuclear_rel`, `outage_fossil_rel`, `outage_hydro_rel` | the forced part, and the part in nuclear, fossil and hydro plants, over the same normal load | known | 92% |
| `outage_nb_rel` | `outage_load_rel` averaged over the interconnected neighbours | known | 97% |
| `outage_europe_rel` | capacity out over normal load across all zones | known | 99% |

### Morning weather forecast, NOAA GFS (9, from v1.3; all 45 zones from v1.4)

The GFS run of 00:00 UTC on D-1, for the delivery hour, from May 2021. Definitions are in *What changed in v1.3*,
coverage and the timing check in *What changed in v1.4*.

| Column | Meaning | Timing | Coverage |
|---|---|---|---|
| `gfs_temp` | forecast temperature, degrees Celsius | known (1,976 of 1,978 runs were published before the cutoff) | 50% (all zones from May 2021) |
| `gfs_wind_cf`, `gfs_solar_cf` | wind and solar estimate as a fraction of capacity | known | 50% |
| `gfs_solar_share`, `gfs_wind_share` | solar and wind estimate in MW over `load_fc` | known | 45% |
| `gfs_residual_rel` | (`load_fc` - solar - wind) / the zone's mean `load_fc` over the previous 365 days | known | 47% |
| `gfs_res_share_wk_change` | (solar + wind) / `load_fc` minus the same 168 hours earlier | known | 47% |
| `gfs_nb_res_share` | (solar + wind) / `load_fc` averaged over the neighbours that have a value | known | 48% |
| `gfs_europe_res_share` | sum of solar + wind over the sum of `load_fc` across the zones that have a value | known | 50% |

## How the base columns were built

The 27 columns of `zone_nodes_hourly` v1.0 (`ts_utc` to `split` in the file's column order) are that table, copied
unchanged into every version of this one. Sophie-An built it with `build_model_dataset.py` from ENTSO-E v1.2 (prices,
load forecast, physical flows), `weather_hourly` v1.1 (PECD / ERA5, 45 zones) and the Core JAO views. ENTSO-E v1.2
runs to 31 Oct 2026 and JAO to 29 Oct 2026, but the weather ends on 30 Sep 2026, and so does the table.

**How the zones were mapped.**
- `DE_LU` carries the DE-AT-LU price and flows before 1 Oct 2018; `AT` has no price before that date.
- `DE_LU` load before the split is Germany + Luxembourg (the country series for the whole period).
- `IE_SEM` load falls back to Ireland + Northern Ireland where the bidding-zone series is missing.
- The JAO hub `DE` is `DE_LU`; the ALEGrO virtual hubs (ALBE, ALDE) are dropped.
- Italian virtual and pre-2021 zones (Rossano, Brindisi, Foggia, Priolo, the North-XX zones, SACOAC, SACODC) are
  dropped. `IT_CALA` became a bidding zone only in 2021: it has weather before then but no prices.
- `BA` has inputs and links but no price series at all.

**Known gaps.**
- Prices exist for part of the period only: GB until Dec 2020, AT from Oct 2018, HR from Oct 2017, BG from Nov 2016,
  RS from Dec 2016, IT_CALA from 2021, ME and MK from 2023.
- Load is missing for GB after mid-2021, and for IE_SEM mostly after mid-2021 and entirely from Oct 2025 (a gap in
  the ENTSO-E source).
- JAO: Core only, from 9 Jun 2022; five domain days of 2026 are missing (about 98.6% of Core zone-hours from Oct 2025
  have a domain); published net-position bounds were not acquired.
- Southern Norway: NO_1, NO_2 and NO_5 have identical weather; the source has one zone covering all three.
- 15-minute prices: from 1 Oct 2025 each hourly price is the mean of four 15-minute prices (done in ENTSO-E v1.2);
  Italy and IE_SEM have 1 to 2 masked days. The price distribution may shift at that date, so report test errors
  before and after it.
- ENTSO-E v1.2 against v1.1: prices are identical; RS load changed on two days in July 2022, and a few hundred hours of
  Balkan physical flows changed, which moves `net_import` for 8 zones in 863 hours.

**Lags and the split.** Lag columns at the start of a split read the end of the one before: that is past data, not
leakage, and each split can be used on its own. Normalisation statistics are fitted on the training rows only.

**Checked against the `agg_*` datasets (6 Nov 2026).** Compared row by row with `agg_zones_hourly` v1.0 and
`agg_zone_edges_hourly` v1.0, built independently from the same sources: `price`, `has_price`, `price_lag24`,
`price_lag168` and all weather columns are identical (largest difference 1e-4, float32 rounding). `load_fc` equals
the agg table for every zone except `DE_LU`, where this table uses Germany + Luxembourg for the whole period (the agg
table uses the DE-AT-LU bidding-zone series before Oct 2018). `net_import` equals the flows recomputed from the agg
edge table, except for HR, ME and RS, where this table also counts the borders with BA, which is a node here. The
grid starts at 31 Dec 2015 23:00 UTC and ends at 30 Sep 2026 21:00 UTC, on Brussels delivery days.

## What changed in v1.1

Every row and every one of the 67 columns of v1.0 is unchanged (checked column by column after writing). v1.1
adds twelve columns: the day-ahead wind and solar forecasts of ENTSO-E (item 14.1.D) as zone features. They are
not produced by `epgnn.pipeline` on branch `skl`. They are computed by `epgnn/data/windsolar.py` and appended by
`scripts/datasets/add_windsolar_to_zone_features.py` on Sasha's branch `c3_gat_constraints_solarwind`, from the
raw table `entsoe_wind_solar_forecast` v1.0 and `load_fc`. A later rebuild by the pipeline should either add
these columns or take a version number above v1.1.

With S the solar forecast, W the wind forecast (onshore plus offshore), L = `load_fc` and R = S + W:

| Column | Meaning |
|---|---|
| `ws_solar_share` | S / L |
| `ws_wind_share` | W / L |
| `ws_residual_rel` | (L - R) / the zone's mean `load_fc` over the previous 365 days: the load left for other generation, relative to the zone's normal load |
| `ws_res_share_wk_change` | R / L minus the same ratio 168 hours earlier |
| `ws_nb_res_share` | mean of R / L over the zones linked to this one by an interconnector |
| `ws_europe_res_share` | sum of R over sum of L across all zones that have both at that hour |
| the same six with `_lag24` | the value of 24 hours earlier |

- **Missing values.** A type with no value at an hour counts as 0 in R as long as the other type has one;
  `ws_solar_share` and `ws_wind_share` are then NaN for the missing type, which is how a model can tell (the
  `has:` inputs of `epgnn/data/features.py`). With neither type, the zone's columns are NaN for that hour. Raw
  values flagged invalid are treated as missing. Nothing is filled. Ratios are cut at +-5.
- **No look-ahead in the calculation.** Each value uses that hour and earlier hours only
  (`tests/test_windsolar_inputs.py`).
- **Timing: unverified for the plain columns.** ENTSO-E must publish the forecast of delivery day D "no later
  than 18.00 Brussels time" on D-1, which is after the project's cutoff of 10:00 UTC on D-1, and the raw table
  has no publication time (the API returns the latest revision). The six plain columns are therefore in the
  same class as the same-day `jao_*` columns: usable only in runs that say they depend on on-time publication.
  The `_lag24` columns describe D-1, whose forecast was due on the evening of D-2.
- **Coverage.** 92% of rows have at least one of the two shares; in the test period
  (Apr 2025 to Sep 2026) 95%. GB has nothing after 2021, IE_SEM and RS report wind only, CZ and SI
  solar only. Several zones start late; see the doc of `entsoe_wind_solar_forecast`.

## What changed in v1.2

Every row and every one of the 79 columns of v1.1 is unchanged (checked column by column after writing). v1.2
adds nine columns: generation capacity that is out, as zone features. Like the wind and solar columns of v1.1 they
are not produced by `epgnn.pipeline` on branch `skl`. They are computed by `epgnn/data/outages.py` and appended by
`scripts/datasets/add_outages_to_zone_features.py` on Sasha's branch `c3_gat_constraints_solarwind`, from the raw
table `entsoe_generation_outages` v1.0 and `load_fc`. A later rebuild by the pipeline should either add these
columns or take a version number above v1.2.

With K the capacity out as announced by the cutoff, C the installed capacity of the plants that report outages in
the zone, and N the zone's mean `load_fc` over the previous 365 days:

| Column | Meaning |
|---|---|
| `outage_share` | K / C: the share of the reporting fleet that is out |
| `outage_load_rel` | K / N: the capacity out against the zone's normal demand |
| `outage_wk_change` | K / N minus the same ratio 168 hours earlier |
| `outage_forced_rel` | the forced part of K, over N |
| `outage_nuclear_rel` | the part of K in nuclear plants, over N |
| `outage_fossil_rel` | the part in gas, coal, lignite, oil, peat and oil-shale plants, over N |
| `outage_hydro_rel` | the part in hydro plants, over N |
| `outage_nb_rel` | mean of K / N over the zones linked to this one by an interconnector |
| `outage_europe_rel` | sum of K over sum of N across all zones that have both at that hour |

- **Timing: known at the cutoff, verified.** For an hour of delivery day D the raw table uses only versions of outage
  records published by 10:00 UTC on D-1, and the source gives the publication time of every version. An outage
  prolonged or announced after the cutoff is not in the value. These columns are in the same class as the price lags.
- **Missing values.** A zone has no value before its first outage record was published, and Croatia has none at all;
  the columns are then NaN (the Europe ratio excepted). After that, "no record" is read as "nothing out". Ratios are
  cut at +-5.
- **Coverage.** 92% of rows have `outage_load_rel`; in the test period (Apr 2025 to Sep 2026) 93%.
- **Read with care.** Reporting differs by country (see the doc of `entsoe_generation_outages`): compare a zone with
  itself over time. On its own the level of capacity out hardly correlates with the hourly price, since maintenance
  is planned for periods of low demand.

## What changed in v1.3

Every row and every one of the 88 columns of v1.2 is unchanged (checked column by column after writing). v1.3
adds nine columns: the morning weather forecast as zone features. They are computed by `epgnn/data/gfs.py` and
appended by `scripts/datasets/add_gfs_to_zone_features.py` on Sasha's branch
`c3_gat_constraints_solarwind_outages_gfs`, from Arsen's raw table `morning_weather_gfs` v1.0, the raw table
`entsoe_wind_solar_forecast` v1.0 and `load_fc`. They are not produced by `epgnn.pipeline` on branch `skl`.

The raw table holds, for ten zones (DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM) from May 2021, the forecast of
the NOAA GFS run that starts at 00:00 UTC on D-1: temperature, and a wind and a solar estimate as fractions of
capacity. To turn a fraction into MW, the zone's fleet size is the ratio of ENTSO-E's published forecast (MW) to the
GFS fraction over the previous 365 days, ending 48 hours before the hour. With S and W the solar and wind estimates
in MW, L = `load_fc` and R = S + W:

| Column | Meaning |
|---|---|
| `gfs_temp` | forecast temperature, degrees Celsius |
| `gfs_wind_cf`, `gfs_solar_cf` | wind and solar estimate as a fraction of capacity (the raw table's proxies) |
| `gfs_solar_share`, `gfs_wind_share` | S / L and W / L |
| `gfs_residual_rel` | (L - R) / the zone's mean `load_fc` over the previous 365 days |
| `gfs_res_share_wk_change` | R / L minus the same ratio 168 hours earlier |
| `gfs_nb_res_share` | mean of R / L over the linked zones that have a value |
| `gfs_europe_res_share` | sum of R over sum of L across the zones that have a value at that hour |

- **Timing: a forecast of the delivery hour that exists at the cutoff, by the model's schedule.** The run starts ten
  hours before the cutoff of 10:00 UTC on D-1 and is normally complete about five hours after it starts. The
  archive's own publication times were not available (see the raw table's README), so this rests on the schedule,
  not on a recorded time per value. The ENTSO-E forecasts enter only through the fleet size and are at least 48 hours
  old when used.
- **Coverage.** The first seven columns exist for the ten zones from June 2021: 11% of all rows, 22% of the
  test period (Apr 2025 to Sep 2026). `gfs_nb_res_share` exists for the 24 zones with a covered neighbour and
  `gfs_europe_res_share` for every zone, so the other zones get a forward-looking number too. Nothing is filled.
- **The estimates are generic.** They come from weather at six points per zone and standard power curves, scaled to
  each zone's past published forecasts. On the test period the residual-load column agrees with the one built from
  ENTSO-E's own forecast of the delivery hour (`ws_residual_rel`) with a correlation of 0.81 to 0.97 by zone.

## What changed in v1.4

Every row and each of the 88 columns that are not morning weather is unchanged from v1.3 (checked column by column
after writing). The nine morning-weather columns (`gfs_*`) are rebuilt from the raw table `morning_weather_gfs` v1.1,
which holds all 45 zones; v1.0, behind v1.3, held ten (DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM). v1.1 is
Arsen's build (his script `scripts/operations/fetch_gfs_morning_weather.py` at commit fe763dc, the same archive
snapshot, his 45-zone geography file) run by Sasha for all zones; for the ten zones its values are those of v1.0.
The columns and their definitions are those of *What changed in v1.3*.

- **What differs from v1.3.** `gfs_temp`, `gfs_wind_cf` and `gfs_solar_cf` now exist for every zone from May 2021
  (50% of all rows, 100% of the test period, Apr 2025 to Sep 2026); for the ten zones they are unchanged. The
  MW columns (`gfs_solar_share`, `gfs_wind_share`, `gfs_residual_rel`, `gfs_res_share_wk_change`) need a load
  forecast and a fleet size, and a fleet size needs 30 days of ENTSO-E's published forecast of that type. In the
  test period 43 of the 45 zones have them. GB has no ENTSO-E forecasts and IE_SEM no load forecast in the project
  data, so both have only the first three columns. CZ and SI have no wind forecast and RS no solar forecast, so
  that type counts as 0 there. `gfs_nb_res_share` and `gfs_europe_res_share` now average over
  every zone with a value, so they changed for all zones, the ten included.
- **Timing, checked.** For the run of 00:00 UTC of every day from May 2021 to September 2026, the upload time of the
  file for forecast hour 46 in NOAA's public archive (bucket `noaa-gfs-bdp-pds`) was read
  (`scripts/datasets/check_gfs_publication.py`): 1,976 of 1,978 runs were there within 6.8 hours of their start
  (median 3.8), before the cutoff of 10:00 UTC. Two were later than the cutoff, 14 June 2021 (11:34 UTC) and
  30 November 2022 (15:32 UTC), both in the training period; their delivery days are kept. The values themselves come
  from dynamical.org's copy of the same runs, which records no upload time.
- **Agreement with ENTSO-E's forecast.** On the test period `gfs_residual_rel` correlates with `ws_residual_rel`
  (built from ENTSO-E's own forecast of the delivery hour) at 0.62 to 1.00 by zone, median 0.92, over 43 zones. It is near 1 in zones with little wind and solar, where both columns are mostly the load forecast.

## What changed in v1.5 (branch experiments_bestmodel_tschora, not on main)

The nine morning-weather columns (`gfs_*`) are filled for the delivery days 2016-01-01 to 2021-12-31; in v1.4
they start in May 2021. The values come from the same NOAA GFS forecast (the run that starts at 00:00 UTC on D-1),
downloaded from NCAR's archive (dataset d084001), which keeps every third forecast hour; the hours in between are
filled in (`scripts/fetch_gfs_ncar.py`, `scripts/build_gfs_ncar.py`). On the days both archives hold, the zone values
agree with morning_weather_gfs to a correlation of 0.995 or more. From 2022-01-01 every value is v1.4's, and every
other column is v1.4's everywhere (checked after writing). Built by `scripts/add_gfs_ncar_to_zone_features.py`.
Zone-hours with morning weather by year (%): {'2016': 100.0, '2017': 100.0, '2018': 100.0, '2019': 100.0, '2020': 100.0, '2021': 100.0, '2022': 99.8}.

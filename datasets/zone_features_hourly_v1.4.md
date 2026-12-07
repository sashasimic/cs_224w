# Zone features: engineered hourly inputs per bidding zone

| | |
|---|---|
| Dataset id | `zone_features_hourly` |
| Version | **v1.4** |
| Bucket | `gs://cs224w-epgnn-datasets/zone_features_hourly/v1.4/` |
| Local file(s) | `datasets/zone_features_hourly_v1.4.md`, `datasets/zone_features_hourly_v1.4.parquet` |
| Source | `python -m epgnn.pipeline.build` (branch `skl`) from zone_nodes_hourly v1.0, zone_edges_hourly v1.0 and the Core JAO views (`jao_core_hourly_views`) |

Version history:

| Version | What |
|---|---|
| v1.0 | first build (27 Nov 2026): 4,240,035 rows, key `ts_utc, zone`, 45 zones, 67 columns |
| v1.1 | v1.0 unchanged plus twelve wind and solar forecast columns (`ws_*`), 79 columns; added outside the pipeline, see *What changed in v1.1* |
| v1.2 | v1.1 unchanged plus nine generation-outage columns (`outage_*`), 88 columns; added outside the pipeline, see *What changed in v1.2* |
| v1.3 | v1.2 unchanged plus nine morning-weather columns (`gfs_*`), 97 columns; added outside the pipeline, see *What changed in v1.3* |
| v1.4 | v1.3 with the nine morning-weather columns (`gfs_*`) rebuilt for all 45 zones (ten in v1.3), the other 88 columns unchanged, 97 columns; see *What changed in v1.4* |

Read by `epgnn/pipeline/tensors.py` (all `gat_scope` runs), `epgnn/models/asof.py` (the `*_asof` baselines) and the figure scripts, as `features/v1/zone_features_hourly.parquet`.

After `scripts/datasets/datasets.py pull`, link the three feature tables to where the code and figure scripts read them:

```bash
mkdir -p features/v1 && ln -sf ../../datasets/zone_features_hourly_v1.4.parquet features/v1/zone_features_hourly.parquet
for f in constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done
```

Rebuild instead with `PYTHONPATH=. python -m epgnn.pipeline.build` (needs the Core JAO views for the `jao_*` columns and the constraint tables; `--skip-jao` leaves them empty).

## Columns

- **From zone_nodes_hourly:** `ts_utc, zone, price, has_price, load_fc`, same-hour weather, `net_import`, `n_presolved, min_ram_ratio`, lags, `in_core, split`.
- **Calendar:** `delivery_date, hour_local, dow, month`, their sin/cos, `is_weekend`.
- **Price history (known at the D-1 10:00 UTC cutoff):** `price_filled`, `price_wk_change`, `price_d1_{mean,min,max,std}`, `europe_price_lag24`, `price_lag24_vs_europe`, `nb_price_lag24` (interconnected neighbours' mean).
- **Load:** `load_fc_lag168, load_fc_wk_change, load_fc_ramp, load_fc_day_rel`.
- **Weather:** `*_lag48`, and `*_asof` (lag 24 when observed by the cutoff, else lag 48; the cutoff-safe set the models use). `heat_stress, low_wind`.
- **Wind and solar forecasts (new in v1.1):** `ws_solar_share, ws_wind_share, ws_residual_rel, ws_res_share_wk_change, ws_nb_res_share, ws_europe_res_share` (the forecast for the hour itself: publication time unverified) and their `_lag24` versions. See *What changed in v1.1*.
- **Generation outages (new in v1.2):** `outage_share, outage_load_rel, outage_wk_change, outage_forced_rel, outage_nuclear_rel, outage_fossil_rel, outage_hydro_rel, outage_nb_rel, outage_europe_rel`: capacity out as announced by the cutoff. See *What changed in v1.2*.
- **Morning weather forecast (new in v1.3):** `gfs_temp, gfs_wind_cf, gfs_solar_cf, gfs_solar_share, gfs_wind_share, gfs_residual_rel, gfs_res_share_wk_change, gfs_nb_res_share, gfs_europe_res_share`: the NOAA GFS run of 00:00 UTC on D-1, all 45 zones from May 2021 (ten zones in v1.3). See *What changed in v1.3* and *What changed in v1.4*.
- **JAO domain per Core zone (zone-to-rest PTDF >= 0.05):** `jao_n_exposed, jao_min_ram_exposed, jao_tightness, jao_amr_share_exposed, jao_min_ram_grid_exposed, jao_tightness_grid` (same day: outcomes, not inputs) and their `_lag24` versions (D-1 domain, used by the H2 zone-level arm). NaN outside Core and before 9 Jun 2022.

Each column's timing class (gate, past, outcome, unverified, static) is in `features/v1/feature_dictionary.csv` on branch `skl`.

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

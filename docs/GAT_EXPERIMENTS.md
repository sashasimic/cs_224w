# GAT adaptation and augmentation experiments

The clearest improvement in this series came from more training on recent real data. Four update epochs improved on two in all three seeds. Eight epochs had the lowest mean error, with a small, uncertain extra gain over four. Our block-bootstrap recipe gave similar or worse results than extra training on real windows at an equal step budget. Previous-day JAO summaries and constraint nodes showed no price-MAE gain over the full-input GAT.

Start with the [interactive review](https://cs224w-project.ashebzukhov.com/). Its eight pages cover the historical Europe graph, update budgets, simulation, JAO representations, initial-fit early stopping, market scores and methods. The tracked [aggregate snapshot](../results/gat_experiments.json) contains the scores, seed results, block tables, loss history and checksums of the source result files. Large checkpoints and hourly forecasts live under the ignored `runs/` directory.

## Main comparisons

MAE is in EUR/MWh. Seed means describe individual model errors. Each table uses matched observed zone-hours within its own cohort.

### Two-month update budgets

All seeds start from their own 54-epoch initial fit. Only the subsequent updates change. The evaluation starts in June 2025, after the shared April–May forecast block, and ends in September 2026. It contains 502,368 observed zone-hours on a 45-zone graph.

| Update recipe | Seed 0 | Seed 1 | Seed 2 | Mean price MAE | CORE price MAE | CORE spread MAE |
|---|---:|---:|---:|---:|---:|---:|
| Real data, 2 epochs | 17.538 | 17.550 | 17.535 | 17.541 | 18.723 | 11.577 |
| Real data, 4 epochs | 17.443 | 17.464 | 17.477 | 17.461 | 18.587 | 11.542 |
| Real data, 8 epochs | 17.413 | 17.409 | 17.433 | 17.419 | 18.513 | 11.497 |
| 2 epochs plus real replay | 17.508 | 17.544 | 17.493 | 17.515 | 18.678 | 11.568 |
| 2 epochs plus 20% additive bootstrap | 17.530 | 17.534 | 17.497 | 17.520 | 18.687 | 11.571 |

Four versus two epochs reduced MAE by 0.080, with a paired 95% interval for the reduction of 0.019 to 0.152. Eight versus four reduced MAE by 0.043, with an interval of −0.0004 to 0.083. The bootstrap-minus-replay difference was +0.005, with an interval of −0.010 to +0.021.

A typical two-month fit has about 60 real day windows and batches of 16 days. Two, four and eight epochs use 8, 16 and 32 optimizer steps. Replay and bootstrap both use 10 steps over two epochs. A 20% share of the final mixture adds approximately 25 extra windows per 100 real windows.

### Full-input augmentation and JAO representations

This comparison covers April 2025–September 2026, with 565,320 observed zone-hours. All arms share initial-fit epoch counts of 33, 39 and 45 by seed and use two-epoch updates. The augmentation applies to both initial fitting and subsequent updates.

| Recipe | Mean price MAE | CORE price MAE | CORE spread MAE |
|---|---:|---:|---:|
| Real-only baseline | 17.597 | 18.795 | 11.518 |
| Additional real replay | 17.410 | 18.551 | 11.463 |
| 20% additive block bootstrap | 17.487 | 18.700 | 11.508 |
| JAO zone summaries | 17.616 | 18.834 | 11.555 |
| JAO constraint nodes | 17.662 | 18.887 | 11.494 |
| Bootstrap and JAO constraint nodes | 17.651 | 19.103 | 11.526 |

Replay beat bootstrap by 0.078 overall, with a paired 95% interval of 0.020 to 0.142 for the reduction. After removing the first block, that reduction was 0.045 and its interval included zero. The summaries-versus-baseline interval included zero. The small constraint-node spread improvement also had an interval containing zero.

### Earlier studies

- The original full-input walk-forward study scored frozen, expanding-refit and recent-window strategies at 18.116, 17.621 and 17.597. Recent and expanding were close under paired intervals. The ENTSO-E load-based ridge benchmark scored 19.292 on matched observations.
- The early simulation study used price-only inputs and a reduced graph roster of 41 zones, with 539,016 observed zone-hours. Its four-case price MAEs were 18.502 for real fixed, 18.145 for real updated, 18.778 for Monte Carlo fixed and 18.173 for Monte Carlo updated.
- A short validation grid selected 20% additive Monte Carlo from one-seed, three-epoch fits. The subsequent exploratory price-only sweep found block bootstrap at 17.830 and matched replay at 17.956. That finding motivated the full-input controls above.
- An extended validation-loss search for seed 0 stopped at epoch 79 and selected epoch 54. Refitting on all pre-test data for 54 epochs scored 17.443 against 17.665 for the original seed-0 fit and 17.456 for seed-0 replay. Two-month updates still used two epochs. The later update study fixed this 54-epoch budget for all seeds.

## What the model sees

The full-input model uses a 168-hour GRU history with 24- and 168-hour price lags, load forecast, net imports, population-weighted temperature, temperature anomaly, and wind and solar capacity factors. Per-hour day inputs contain price lags, day-ahead load forecast, cutoff-available historical weather, imports from 48 hours earlier and six calendar encodings. Each slot also receives full daily price curves for D−1, D−2 and D−7, plus eight Laplacian position coordinates. Two GATv2 layers exchange messages over physical interconnectors and self-loops.

The price-only simulation study uses hourly prices for its history and price lags plus calendar encodings for its day inputs. It also retains the past price curves and graph positions.

The six JAO zone summaries are exposed-constraint count, minimum RAM/Fmax, weighted tightness, AMR share, grid-only minimum margin and grid-only tightness. The node model instead encodes eight capacity-derived features and sends messages using zone-to-rest PTDF exposure. Both use the same UTC hour 24 hours earlier. The CORE archive begins in June 2022. A missing domain produces no constraint message. Missing standardized summary features become zero.

The full-input bootstrap samples correlated price blocks across 41 well-observed zones. Load, weather, imports and optional constraints come from the same historical donor. Real training retains every zone and every original day. Synthetic targets are masked outside the price roster. Many sampled windows retain their donor prices when the donor and scenario seasonal profiles match. Calendar-adjusted prices can be less consistent with unchanged donor fundamentals.

## Timing and uncertainty

The forecast origin is D−1 10:00 UTC. Initial training ends before the test period. Each recent-window update uses the preceding two calendar months, continues its previous weights and optimizer state, and keeps initial-fit scaling. All 23-hour and 25-hour delivery days are preserved using UTC keys. The 24-hour price lag is masked where an autumn clock change would expose the delivery day’s own price.

Validation-loss early stopping uses April 2024–March 2025, following a fit through March 2024. The final model is initialized again and refitted through March 2025 for the chosen number of epochs. Its stopping loss combines absolute transformed weekly price-residual error and physical-border residual-spread error weighted by 0.5. Reported MAE is recovered in EUR/MWh. Dropout is 0.1, and weight decay is zero.

Paired intervals use 2,000 moving-block draws of seven consecutive delivery days. They carry all zones together and average per-seed errors before resampling. These intervals condition on the trained seeds. The follow-ups repeatedly inspected the same test period, and intervals are unadjusted for multiple comparisons. Confirm a selected recipe on a future period.

The prepared archive has unverified historical load-forecast and JAO publication vintages. The benchmark is our ridge price model using ENTSO-E load forecasts. It is fitted by zone and local hour over the preceding 730 days. Its source-vintage limitation carries into the comparison.

## Read and reproduce the work

### Website without the data archive

Python's standard library is sufficient. The Europe graph uses the tracked topology snapshot and geographic SVG alongside the experiment snapshot.

```bash
python scripts/reports/results_web.py --output runs/web-results
python scripts/reports/serve_reports.py --directory runs/web-results
```

Open `http://localhost:8080`. Every page also opens from disk and embeds its data. With the local experiment outputs available, regenerate the tracked snapshot first.

```bash
python scripts/reports/collect_experiments.py
```

The map reuses the earlier audited graph exploration from 2016 onward. Its 19 slides show zone and directed-interconnector changes over fixed geographic outlines. The map snapshot is `results/bidding_zone_timeline.json`, and the geography is `scripts/reports/assets/europe-zones.svg`. It contains the topology events, without the JAO-domain archive. The importer can recreate these assets from the earlier exported HTML.

```bash
python scripts/reports/import_graph_map.py /path/to/bidding_zone_graph_map.html
```

The snapshot records relative source paths under `runs/` and SHA-256 digests. Rendering uses the snapshot, so colleagues can inspect the evidence without raw data or a GPU. The earlier hourly explorer requires its larger source report, generated by the command below.

### Training environment and data

Install the model dependencies with `pip install -e '.[model]'` and use a PyTorch build appropriate for the device. All commands below run from the repository root. The local GPU environment used for these results is `/srv/cs224w/Project/arsen/cs_224w/.venv/bin/python` with PyTorch ROCm 7.2 on an RX 9070 XT.

Prepare `features/v1/zone_features_hourly.parquet` and the pinned zone-edge dataset. JAO node runs also require `constraints_hourly.parquet`, which is produced by the feature pipeline. The raw JAO views need to be available to build those constraints.

```bash
python -m epgnn.pipeline.build --jao-dir /path/to/jao_core_hourly_views
```

All study CLIs support `--features-dir`. Full-input JAO node runs accept `--constraints-file` if that table is elsewhere. On ROCm, the study launchers disable fused MIOpen GRUs because shuffled-batch CPU parity checks failed for the fused implementation. Run GPU commands in a session with device access.

### Experiment entry points

| Question | Entry point | Main outputs |
|---|---|---|
| Frozen, expanding or recent fits? | `python -m epgnn.walk_forward` | `summary.json`, `per_block.csv`, keyed hourly predictions |
| ENTSO-E load benchmark and hourly explorer? | `python -m epgnn.walk_forward_report --run RUN` | Standalone `report.html`, benchmark predictions |
| Synthetic price diagnostics? | `python -m epgnn.synthetic_prices` | Scenario diagnostics and HTML explorer |
| Simulation share on validation? | `python -m epgnn.augmentation_grid` | `ranking.csv`, `selected.json`, HTML table |
| Four price-only training cases? | `python -m epgnn.augmentation_study` | Fixed and updated real/augmented comparisons |
| Price-only source and share sensitivity? | `python -m epgnn.augmentation_followups --reference RUN --output OUT --deadline ISO_TIMESTAMP` | Exploratory sweep index |
| Full-input bootstrap and constraint nodes? | `python -m epgnn.rich_input_ablation` | Three variants and paired baseline comparisons |
| JAO summaries and compute-matched replay? | `python -m epgnn.rich_input_ablation --follow-up` | Zone-summary and replay controls |
| More two-month training or added data? | `python -m epgnn.gat_update_ablation` | Post-update comparisons from a shared checkpoint |

The existing modules remain the command-line entry points. The shared scorer is in `epgnn/experiment_scores.py`. Model input loading and scaling are in `epgnn/models/gat_scope.py`. Report collection and rendering are in `scripts/reports/`.

To regenerate the original full-input and JAO controls in the paths expected by later studies, run the following sequence.

```bash
python -m epgnn.walk_forward --device cuda --output runs/skl_two_month_walk_forward_gpu
python -m epgnn.walk_forward_report --run runs/skl_two_month_walk_forward_gpu/full
python -m epgnn.rich_input_ablation --device cuda --reference runs/skl_two_month_walk_forward_gpu/full --output runs/rich_input_ablation
python -m epgnn.rich_input_ablation --device cuda --follow-up --reference runs/skl_two_month_walk_forward_gpu/full --ablation-reference runs/rich_input_ablation/full --output runs/rich_input_ablation/controlled_followup
```

### Commands for the latest training comparison

Use fresh output folders when changing settings. Runs resume completed checkpoints with the recorded settings. Original result manifests retain the source hashes from the time of training, so their source hashes differ after this cleanup.

```bash
# One-seed validation search with a 250-epoch cap and patience of 25
python -m epgnn.walk_forward --device cuda --seed 0 --recent-only \
  --max-epochs 250 --patience 25 --output runs/early_stop_reproduction

# Update variants using that seed's initial checkpoint
python -m epgnn.gat_update_ablation --device cuda --seed 0 \
  --reference runs/early_stop_reproduction/full --output runs/update_reproduction

# Fit independent 54-epoch checkpoints, then compare every update recipe
python -m epgnn.gat_update_ablation --device cuda --seeds 0 1 2 \
  --initial-epochs 54 --reference runs/early_stop_reproduction/full \
  --output runs/update_seed_reproduction
```

The last command recreates the seed replication in one entry point. It refits each seed and writes individual and combined post-update scores. The published study reused seed 0's existing checkpoint and fitted seeds 1 and 2 separately, using the same data, 54 epochs and optimizer settings.

For a CPU smoke check of the shared calendar and forecast paths, use the small walk-forward run. It exercises the first update and writes separate outputs.

```bash
python -m epgnn.walk_forward --smoke --device cpu --recent-only \
  --output runs/walk_forward_smoke
python -m unittest discover -s tests
```

## Morning weather in the initial price fit

The physical GRU + GAT uses next-day temperature and wind and solar power proxies derived from the archived ECMWF run initialized at 00:00 UTC on the day before delivery. The price forecast starts at 10:00 UTC. The forecasts cover DE_LU, FR, DK_1, ES, NL, and PL. Forecast availability is aligned to the delivery-hour grid. The archived initialization time is known and historical receipt timestamps remain unverified.

The seed-0 expanding-history control and the fresh weather-aware fit used the same 3,865 training days through 31 July 2026 and the same 33-epoch budget. Only 61 training days had morning weather in the six pilot zones. The additional columns are standardized using available fit hours, with zero used for missing inputs. On the August–September 2026 historical test subset, price MAE fell from 25.210 to 22.892 EUR/MWh in the six pilot zones and from 23.302 to 22.724 EUR/MWh across all 43 scored zones. The 95% paired interval for the latter change is −0.884 to −0.312 EUR/MWh. Masking the three inputs at inference with fixed weights raised the pilot-zone MAE to 25.524. [Morning weather results](https://cs224w-project.ashebzukhov.com/morning-weather.html)

The separate three-seed update experiment starts both arms from their saved checkpoints and gives them four passes over June–July. On the same historical test dates, adding weather in that update lowers price MAE by 0.086 EUR/MWh in the six pilot zones. Each comparison has its own matched control.

The 90-day replay fits one new weather-aware starting checkpoint through 26 August 2026. It generates forecasts for 27 August–24 November. Each morning forecast is saved at the simulated cutoff before its auction prices are used in a one-epoch update over 60 days. A frozen model starts from the same weights and receives identical day-ahead features. The replay compares both against weekly persistence and a ridge price forecast using ENTSO-E load forecasts. August and September overlap the original historical test, and October and November are evaluated with an independent extension. [Daily fine-tuning replay](https://cs224w-project.ashebzukhov.com/weather-replay.html)

Run the snapshot, initial fit and replay with the ROCm environment. The snapshot step reuses the cached ENTSO-E and weather files under `runs/data_extension/20261205`. The morning archive step reuses existing receipt timestamps to respect the provider’s hourly limit.

```sh
python -m epgnn.weather_recency_study --prepare-snapshot
python -m epgnn.weather_recency_study --fit-only
python scripts/operations/fetch_morning_price_inputs.py \
  --output runs/weather_recency_90/morning_archive \
  --first-day 2026-10-01 --last-day 2026-11-24 \
  --prior-receipts runs/morning_price_study/receipts runs/forecast_inputs_study/coverage/receipts
python -m epgnn.weather_recency_study --replay
```

The replay writes each forecast before saving the corresponding post-auction optimizer checkpoint. Its per-day receipt records both event timestamps, the fit window, and the forecast and weather hashes.

### Completed 90-day replay

The seed-0 initial fit used 3,891 delivery days through 26 August 2026 and 33 epochs. Archived morning forecasts were available for 87 of the fit days in six zones. Both replay arms started from that checkpoint. The 90-day evaluation scored 92,659 matched zone-hours with a published auction price and all four forecasts present.

| Replay cohort | Matched zone-hours | Frozen GAT MAE | Daily GAT MAE | Load-based ridge MAE | Weekly persistence MAE |
|---|---:|---:|---:|---:|---:|
| 27 August–24 November 2026 | 92,659 | 29.177 | 28.274 | 32.326 | 51.355 |
| Six zones with morning weather | 12,894 | 32.762 | 30.307 | 37.653 | 64.712 |
| October–24 November extension | 56,563 | 30.971 | 30.174 | 35.194 | 58.478 |

Price MAE is in EUR/MWh. The paired daily-minus-frozen difference across the full replay is −0.903 EUR/MWh, with a 95% moving-week-block interval of −1.530 to −0.191. Across the six morning-weather zones the difference is −2.455, with an interval of −3.923 to −0.942. The comparison uses one seed and the same archived weather inputs in both GAT arms. It measures the effect of daily updating under this retrospective timing protocol. The forecast cutoff and assumed auction publication precede and follow each saved forecast as documented in the per-day receipts.

## Lagged weather, coverage and forecast net load

On 27 August–30 September 2026, swapping ERA5/PECD for the October pipeline's calibrated Open-Meteo lagged weather changed frozen-GAT MAE from 26.365 to 26.359 EUR/MWh over 36,096 matched zone-hours. We retained the same weights, input scalers, price and load data, and six-zone morning forecasts. The paired change was −0.005 EUR/MWh, with a 95% moving-week-block interval of −0.085 to +0.064. This isolates the source change on the overlap. The inputs may behave differently in October and November.

The next comparison starts three models at the same seed-0 checkpoint through 26 August. Each takes four passes over the last 60 days before issuing forecasts for 27 August–24 November. All three replay the same one-epoch post-auction update each day. The first uses ECMWF morning weather in the original six zones. The second adds Estonia, Latvia, Lithuania and the all-island Irish SEM. The third also receives estimated net load in MW. All use the original replay's lagged-weather inputs.

An Open-Meteo rate limit prevented a complete ECMWF panel in the four additional zones. Their fitting and replay weather uses the same 00:00 UTC NOAA GFS product, obtained via dynamical.org and aggregated at the existing six points per zone. Net load subtracts the weather-based wind and solar production estimates from the same ENTSO-E day-ahead load forecast used in every arm. The production estimates multiply the zone weather proxies by the installed capacity at the start of 2025. SEM receives the expanded weather inputs and a neutral net-load column because the snapshot has no SEM demand forecast over the fit and replay dates. Archive run initialization is recorded. Historical ENTSO-E load revisions and original weather receipt times remain unverified. [NOAA GFS archive](https://dynamical.org/catalog/noaa-gfs-forecast/) · [ENTSO-E API documentation](https://transparency.entsoe.eu/content/static_content/download?path=%2FStatic+content%2Fweb+api%2FRestfulAPI_IG.pdf#page=13)

```sh
python -m epgnn.weather_net_load_study --overlap --device cpu
python -m scripts.operations.fetch_renewable_capacity \
  --output runs/weather_net_load/capacity --zones DE_LU FR DK_1 ES NL PL EE LV LT IE_SEM
python -m scripts.operations.fetch_gfs_morning_weather \
  --output runs/weather_net_load/gfs --first-day 2026-06-01 --last-day 2026-11-24 --zones EE LV LT IE_SEM
python -m epgnn.weather_net_load_study --replay
```

All 90 evaluation days completed on ROCm. Each row compares the same observed auction prices and zone-hours across the three arms. MAE is in EUR/MWh.

| Evaluation cohort | Matched zone-hours | Six-zone weather | Ten-zone weather | Ten-zone weather plus net load |
|---|---:|---:|---:|---:|
| 27 August–24 November 2026, all scored zones | 92,659 | 28.325 | 28.094 | 28.049 |
| Four newly covered zones | 8,596 | 49.315 | 46.544 | 46.495 |
| Original six weather zones | 12,894 | 30.291 | 30.190 | 29.965 |
| 1 October–24 November 2026, all scored zones | 56,563 | 30.191 | 29.898 | 29.837 |
| Four newly covered zones, October–November | 5,236 | 54.539 | 51.020 | 50.968 |

Broadening coverage reduced overall MAE by 0.231 (paired 95% interval 0.114 to 0.359) and reduced MAE by 2.771 in the four newly covered zones (interval 1.654 to 4.102). The largest zone-level gain was in SEM, where MAE fell from 48.888 to 42.630. Adding net load to the broader-weather model lowered overall MAE by another 0.045 (interval 0.014 to 0.070). In the four-zone cohort its estimated reduction was 0.049 (interval −0.156 to 0.246). These intervals describe one seed and this retrospective replay. The hourly predictions, saved update receipts and per-zone scores are in `runs/weather_net_load/`.

## Morning weather and net load on the original splits

The static experiment fits the physical-interconnector GRU + GATv2 on 1 January 2016–31 March 2024, selects the checkpoint on 1 April 2024–31 March 2025 validation, and scores the frozen checkpoint on the 1 April 2025–30 September 2026 test. The three seed-0 fits use the same graph, initial shared weights, price-lag clock-change guard, loss and optimizer. Validation stopping uses the original transformed price-and-spread loss. Price MAE and RMSE are calculated in EUR/MWh using the same scoring code and observed zone-hour masks as the local model families. The earlier physical-GAT family row retains its original price-lag handling.

The base arm keeps the original day inputs. The weather arm adds temperature and wind and solar power fractions in ten zones. The net-load arm adds demand minus estimated wind and solar production, using the load forecast already in the base input and annual installed capacities. All ten weather zones use named 00:00 UTC NOAA GFS initializations on D−1. The pinned archive begins on 2 May 2021 by delivery date. Earlier training days still contribute their available original features and labels. New feature scaling is fitted by zone on available training hours. Missing values use zero after scaling. Archive initialization times are known. Historical load revisions and original weather receipt times remain unverified. [NOAA GFS archive](https://dynamical.org/catalog/noaa-gfs-forecast/)

```sh
uv pip install --target runs/weather_full_split/archive_dependencies icechunk==2.4.1 zarr==3.4.2
python -m scripts.operations.fetch_gfs_morning_weather \
  --output runs/weather_full_split/archive --first-day 2021-05-02 --last-day 2026-09-30 \
  --zones DE_LU FR DK_1 ES NL PL EE LV LT IE_SEM \
  --archive-dependencies runs/weather_full_split/archive_dependencies \
  --archive-snapshot WKR0Y70CVFH7DRY5BHVG
python -m scripts.operations.fetch_renewable_capacity \
  --output runs/weather_full_split/capacity --year 2021 --through-year 2026 \
  --zones DE_LU FR DK_1 ES NL PL EE LV LT IE_SEM
python -m epgnn.weather_full_split --fit
python -m epgnn.weather_full_split --score
python scripts/reports/collect_models.py --local-suite runs/model_families/20261205
python scripts/reports/results_web.py
```

All three seed-0 fits completed on ROCm. Validation uses 376,680 observed zone-hours and test uses 565,320. Prices are scored in EUR/MWh.

| Model | Selected epoch | Validation MAE | Test MAE |
|---|---:|---:|---:|
| Physical GAT, matched cutoff control | 33 | 17.895 | 18.635 |
| Ten-zone morning weather | 49 | 16.998 | 18.060 |
| Ten-zone morning weather plus forecast net load | 49 | 16.748 | 17.620 |

Morning weather reduced overall test MAE by 0.575, with a paired 95% moving-week-block interval of 0.410 to 0.719. Adding net load reduced it by a further 0.441, with an interval of 0.301 to 0.585. In the ten weather zones the combined model reduced test MAE from 24.566 to 21.791. In Estonia, Latvia, Lithuania and Irish SEM together, morning weather reduced test MAE from 30.912 to 28.406, and the net-load arm scored 28.656. Net-load coverage is nine zones. The pinned feature table has no usable Irish SEM demand forecast for the study. The test dates were withheld from fitting and checkpoint selection. Earlier experiments used part of the same period to develop the feature recipe. [Model comparison](https://cs224w-project.ashebzukhov.com/models.html?from=weather_full_split_control&to=weather_full_split_net_load&model=weather_full_split_net_load) · [Saved metrics](../results/weather_full_split.json)

### Export the morning weather for collaborators

After the GFS fetch above, this preparation step uses NumPy, pandas and PyArrow. It exports one row per available `(ts_utc, zone)`, adds the original split assignments, and computes the model's three per-zone scaled columns using only pretrain and train hours. The output contains 474,560 rows across ten zones from 2 May 2021 to 30 September 2026. The metadata records the archive snapshot, monthly hashes and frozen scalers. The points CSV records all 60 sampling coordinates with their population and area weights. [Preparation script](../scripts/operations/prepare_morning_weather.py)

```sh
python -m scripts.operations.prepare_morning_weather \
  --archive runs/weather_full_split/archive --splits configs/splits.json \
  --geography configs/live_weather_geography.json --output runs/weather_full_split/share
```

Left-join the exported `*_z` features onto the project feature grid using both `ts_utc` and `zone`. Use zero in those three scaled columns where forecasts are missing. To reproduce the net-load arm against the project market data, use the annual capacity fetch and net-load calculation above. The NOAA NWS NCEP forecasts are from dynamical.org's CC BY 4.0 archive. The 2020 population weights use the European Commission Joint Research Centre's GHS-POP R2023A data. [GFS attribution](https://dynamical.org/catalog/noaa-gfs-forecast/) · [GHS-POP R2023A](https://doi.org/10.2905/JRC.CXKEDRR)

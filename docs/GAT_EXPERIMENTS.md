# GAT adaptation and augmentation experiments

The clearest improvement in this series came from more training on recent real data. Four update epochs improved on two in all three seeds. Eight epochs had the lowest mean error, with a small, uncertain extra gain over four. Our block-bootstrap recipe gave similar or worse results than extra training on real windows at an equal step budget. Previous-day JAO summaries and constraint nodes showed no price-MAE gain over the full-input GAT.

Start with the [interactive review](https://jobs.ashebzukhov.com/). Its eight pages cover the historical Europe graph, update budgets, simulation, JAO representations, initial-fit early stopping, market scores and methods. The tracked [aggregate snapshot](../results/gat_experiments.json) contains the scores, seed results, block tables, loss history and checksums of the source result files. Large checkpoints and hourly forecasts live under the ignored `runs/` directory.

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

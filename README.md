# Weather, Interconnections, and Energy Prices

A spatio-temporal graph model of European day-ahead electricity markets. Stanford CS224W, Fall 2026, Project 1.

**Task.** Predict the next day's 24 hourly day-ahead prices for European bidding zones using only information available at noon the day before (gate closure). The graph has two node types: **zones** (price, load-forecast and weather history), connected by **interconnector edges** (physical flows), and **transmission constraints** from the JAO flow-based domain, each connected to the zones that load it with the PTDF as edge weight. Hypotheses: H1 the graph beats neighbours-as-features; H2 published constraints improve cross-border spread forecasts; H3 heat stress raises prices and spreads most under stress.

## Current state (6 Nov 2026)

- **Data is in place.** ENTSO-E prices, load forecasts and physical flows (Jan 2016 – Oct 2026), per-zone PECD/ERA5 weather (to Sep 2026) and JAO flow-based constraints (CWE + Core, May 2015 – Oct 2026) are cleaned, documented and versioned in the bucket (see *Data*).
- **Model tables.** `zone_nodes_hourly` and `zone_edges_hourly` are the per-(zone, hour) and per-(border, hour) inputs the model reads; `jao_cnec_hourly` supplies the constraint nodes. All three share the same zone codes (`DE_LU`, `NO_1`, `IT_NORD`, ...) and UTC hours.
- **Split** ([configs/splits.json](configs/splits.json)): pretrain 2016-01-01 – 2022-06-08 (no Core constraints yet), train 2022-06-09 – 2024-03-31, validation 2024-04-01 – 2025-03-31, test 2025-04-01 – 2026-09-30 (two summers). Tables stay whole; loaders filter by date.
- **Decided:** constraint nodes carry RAM and Fmax from the published JAO domain. Zone ids are the weather/JAO codes. Germany before Oct 2018 is the joint DE-AT-LU zone, reported under `DE_LU`.
- **Open:** ENTSO-E wind/solar day-ahead forecasts are in the bucket (`entsoe_wind_solar_forecast` v1.0) but not yet in the model tables, and their publication time is unverified; transfer capacities (NTC) are not pulled yet (weather capacity factors and JAO `maxbex` stand in); whether the detailed JAO domain is published before gate closure is unverified (fallback: use day D-1's constraints); whether to use CWE-era constraints in training or treat 2016-22 as constraint-free pretraining.
- **Code:** the basic structure is in place and runs end to end with one super simple, non-trainable model: weekly persistence (`c1_persistence`, forecast = same hour last week). It exercises the whole chain (samples, cutoff, masks, metrics, results file) and sets the reference score (test MAE 29.0 EUR/MWh). No trained model exists yet: XGBoost, GATv2 and the hetero model are stubs with fixed interfaces, one per teammate (see *Experiments*).

## Repository layout

```
cs_224w/
├── configs/
│   ├── datasets.json        # which dataset versions the code expects (tracked)
│   ├── splits.json          # the chronological split: pretrain / train / val / test by delivery day
│   └── experiments/         # one YAML per run: c1_persistence, c1_xgb_zone, c2_xgb_neighbours,
│                            #   c3_gat_interconnects, c3_gat_shuffled, c4a_gat_jao_summaries,
│                            #   c4b_hetero_constraints, c4b_hetero_heat
├── epgnn/                   # the package ("electricity price GNN")
│   ├── paths.py             # dataset_path(name, file): resolves datasets/<stem>_<version>.<ext>
│   ├── splits.py            # reads configs/splits.json; split_of(delivery_day)
│   ├── zones.py, jao.py     # zone codes, ENTSO-E mapping, JAO rules (used by the build scripts)
│   ├── data/                # shared data layer: every model reads through here
│   │   ├── tables.py        #   load the pinned tables, cached
│   │   ├── features.py      #   named feature sets + the gate-closure rule (what day D may see)
│   │   ├── samples.py       #   (zone, day) samples: 168 h history to the cutoff, day-D inputs, 24 targets + mask
│   │   ├── scaling.py       #   asinh / residual-vs-last-week target, train-only z-scores
│   │   ├── graph.py         #   zone graph + edge features; constraint nodes + PTDF relations (4b)
│   │   ├── constraints.py   #   the Core flow-based domain as link numbers, folded links or constraint nodes (config key constraints of the gat model)
│   │   ├── windsolar.py     #   day-ahead wind and solar forecasts as zone features (the ws_* columns of zone_features_hourly v1.1)
│   │   ├── outages.py       #   generation capacity out, as announced by the cutoff, as zone features (the outage_* columns of zone_features_hourly v1.2)
│   │   └── gfs.py           #   the morning weather forecast (NOAA GFS, Arsen's table) as zone features (the gfs_* columns of zone_features_hourly: ten zones in v1.3, all 45 in v1.4)
│   ├── models/              # one module per model family, same run(cfg, fit_splits, eval_splits) interface
│   │   ├── persistence.py   #   1a  (done)
│   ├── gru_mlp.py       #   2.5 GRU + MLP, no graph (done)
│   │   ├── xgb.py           #   1b, 2
│   │   ├── encoders.py      #   HistoryGRU shared by gat and hetero
│   │   ├── gat.py           #   3, 3', 4a
│   │   └── hetero.py        #   4b
│   ├── train.py             # masked + spread loss, training loop for the torch models
│   ├── metrics.py           # MAE, RMSE, rel-MAE vs persistence, spread MAE / F1, slices
│   ├── run.py               # python -m epgnn.run configs/experiments/<name>.yaml
│   ├── recalibrate.py       # python -m epgnn.recalibrate <config>: walk-forward refits, a new model per block of days
│   └── rolling.py           # monthly fine-tuning over the eval period (config key rolling of the gat model)
├── scripts/
│   └── datasets/            # dataset tools, run by hand; nothing here is model code
│       ├── datasets.py      #   pull / push / status / clean for versioned datasets
│       ├── build_jao_cnec_hourly.py        #   JAO bundle -> constraint-node table (jao_cnec_hourly)
│       ├── build_agg_zones_hourly.py       #   prices + load + weather -> one row per (zone, hour)
│       ├── build_agg_zone_edges_hourly.py  #   physical flows -> one row per (zone_from, zone_to, hour)
│       ├── pull_entsoe_extra.py                #   ENTSO-E API -> local cache: wind and solar forecasts and other items we do not have as bulk files
│       ├── build_entsoe_wind_solar_forecast.py #   that cache -> entsoe_wind_solar_forecast, in the layout of the other raw ENTSO-E tables
│       ├── add_windsolar_to_zone_features.py   #   zone_features_hourly v1.0 + the wind and solar columns of epgnn/data/windsolar.py -> v1.1
│       ├── pull_entsoe_files.py                #   ENTSO-E File Library (bulk files, account login) -> tmp/entsoe_bulk/
│       ├── build_entsoe_generation_outages.py  #   every version of every outage record -> capacity out per zone and hour as announced by the cutoff
│       ├── add_outages_to_zone_features.py     #   zone_features_hourly v1.1 + the outage columns of epgnn/data/outages.py -> v1.2
│       ├── add_gfs_to_zone_features.py         #   zone_features_hourly v1.2 + the morning-weather columns of epgnn/data/gfs.py -> v1.3; v1.3 with those columns rebuilt for all 45 zones -> v1.4
│       └── check_gfs_publication.py            #   when each 00:00 UTC GFS run reached NOAA's public archive, against the cutoff
├── results/                 # one JSON per run: metrics by split and slice, config, data versions, commit (tracked)
├── runs/                    # predictions and checkpoints per run (gitignored)
├── datasets/                # pulled from GCS: data files AND their docs,
│                            #   e.g. zone_nodes_hourly_v1.0.parquet (gitignored), zone_nodes_hourly_v1.0.md (tracked)
├── staging/                 # drop files here to push a new dataset version (gitignored)
├── tmp/                     # local scratch (gitignored)
└── lectures/                # course notes and the proposal (gitignored, course material)
```

## Setup

```bash
# Python deps
pip install -e ".[model]"            # pandas, pyarrow, GCS client, torch, torch_geometric, xgboost, ...

# Google Cloud SDK, then log in with the Google account that has bucket access
brew install --cask google-cloud-sdk          # macOS; cloud.google.com/sdk for others
gcloud auth login
gcloud auth application-default login         # credentials for the Python client

# Fetch the data
scripts/datasets/datasets.py pull
```

If `pull` fails with a permission error, your account has not been added to the bucket yet; ask Sasha.

## Experiments

The structure is in place; only the non-trainable persistence reference runs today. A run is a config, not a branch. Every YAML in `configs/experiments/` names a model, a feature set and the splits; the checkpoints of the Methods doc are these files:

| Config | Checkpoint | Model | Status |
|---|---|---|---|
| `c1_persistence` | 1a | price one week earlier | done |
| `c1_xgb_zone` | 1b | per-zone XGBoost, own features | done: test MAE 21.2, rel 0.73 |
| `c2_xgb_neighbours` | 2 | + neighbours' features | done: test MAE 21.0, rel 0.73 |
| `c25_gru_mlp` | 2.5 | GRU + MLP per zone, no graph (the no-edge case of 3) | done: test MAE 20.4, rel 0.70, spread 15.1 |
| `c3_gat_interconnects` | 3 | GRU + GATv2 on the interconnector graph | done: test MAE 19.9, rel 0.69, spread 15.2 |
| `c3_gat_shuffled` | 3' | same, shuffled graph (control) | to do |
| `c3_nograph` | 3 control | same network, messages off (size control for 3 vs 2.5) | to do |
| `c3_gat_pe_time` | 3 + PE | + zone positional encoding (Laplacian, k = 8) and cyclic time features | done: test MAE 20.3, rel 0.70, spread 15.0 |
| `c3_gat_hourmix` | 3 + hours | + cross-hour layer: bidirectional GRU over the 25 delivery hours, columns known at the cutoff only | done: test MAE 19.0, rel 0.66, spread 14.4 |
| `c3_gat_hist336` | 3 + history | 14-day history window (336 h) for the GRU | stopped after 5 epochs: validation loss tracked checkpoint 3 (0.3079 vs 0.3082 at epoch 4) |
| `c3_gat_hourmix_hist336` | 3 + hours + history | cross-hour layer and 14-day history together | stopped after 14 epochs: validation loss tracked `c3_gat_hourmix` (0.2705 vs 0.2709 by epoch 13) |
| `c3_gat_hourmix_shuffled` | control | `c3_gat_hourmix` with the links rewired at random (every zone keeps its number of links) | done: test MAE 18.7, rel 0.64, spread 14.3 (val MAE 17.9 vs 17.4 with real links) |
| `c3_gat_hourmix_self` | control | `c3_gat_hourmix` with every zone attending only to itself (same weights, no links) | done: test MAE 18.7, rel 0.64, spread 14.2 (val MAE 17.9) |
| `c3_gat_hourmix_edgefeat` (+ `_shuffled`) | 3 + hours + link features | lagged flows on every link, used inside the GATv2 attention; shuffled control gets random links with a random real link's flows | done: test MAE 18.5, rel 0.64, spread 14.3 (val 17.6); shuffled 18.3, 0.63, 14.5 (val 17.6) |
| `c3_gat_hourmix_pair` (+ `_shuffled`) | 3 + hours + pairwise messages | message computed from both zones and the link's lagged flows, summed over links; same shuffled control | done: test MAE 18.5, rel 0.64, spread 14.0 (val 17.6); shuffled 18.7, 0.64, 14.0 (val 17.9) |
| `c4a_gat_jao_summaries` | 4a | 3 + per-zone JAO summaries | to do |
| `c4b_hetero_constraints` | 4b | + constraint nodes and PTDF relations | tried 2026-11-25 with hourly constraint nodes: test MAE 20.6, worse than 3 (`results/c4b_hetero_constraints.json`); code removed, stub remains |
| `c4b_hetero_heat` | 4b + H3 | + heat-stress features | to do |

```bash
python -m epgnn.run configs/experiments/c1_persistence.yaml
# -> results/c1_persistence.json, runs/c1_persistence/pred_{val,test}.npy
```

Rules that keep the three model families comparable:

- **Same samples, same score.** `epgnn/data/samples.py` defines the (zone, delivery day) samples per split and the targets; `epgnn/metrics.py` scores every run against weekly persistence on exactly those hours. Model code never builds its own test set.
- **Leakage rule lives in one file.** `epgnn/data/features.py` lists which columns day D may see (lags, load forecast, calendar, JAO domain) and which are outcomes. Models ask for a feature set by name.
- **Cutoff.** History windows end at D-1 10:00 UTC (noon CEST); day-D inputs are only the columns allowed by the feature set.
- **Results are files.** `results/<run>.json` records metrics by split and slice, the config, the pinned dataset versions and the commit; report tables are generated from that folder.

Ownership for the milestone: A owns `data/` + `metrics.py` + `models/xgb.py` (checkpoint 1); B `models/encoders.py` + `models/gat.py` + `train.py` (checkpoint 3); C `data/graph.py` constraint part + `models/hetero.py` (checkpoint 4b).

### Link capacity ablation (not a checkpoint)

These runs are kept out of the checkpoint table on purpose. They are not a new model: they take one row of that table, `c3_gat_hourmix_pair`, and add one input to its links, to ask a single question (H2 in its simplest form): does knowing a link's capacity for the delivery day help?

`edge_capacity` adds three link features next to the lagged flows: JAO's maximum bilateral exchange (`maxbex`) in both directions and a 0/1 "has a capacity" column. `maxbex` exists for the Core borders from June 2022; the 0/1 column covers every other link and the years before. JAO publishes it at 10:30 local time on D-1 (Core Publication Tool handbook v2.2), before the cutoff, and derives it from the capacities handed to the auction. The edge table has no publication time per hour, so the delivery-hour version is conditional on on-time publication; the 24-hour-lag version is safe under any reading.

| Config | Capacity on the links | Core MAE, val / test | Core spread MAE, val / test | All-zone test MAE |
|---|---|---|---|---|
| `c3_gat_hourmix_pair` | none (the baseline, from the table above) | 20.19 / 20.50 | 13.90 / 12.12 | 18.53 |
| `c3_gat_hourmix_pair_cap` | of the delivery hour | 20.01 / 20.16 | 13.95 / 12.07 | 18.44 |
| `c3_gat_hourmix_pair_cap_lag24` | of 24 hours earlier (published on D-2) | 20.03 / 20.05 | 13.97 / 12.11 | 18.37 |
| `c3_gat_hourmix_pair_cap_scrambled` | control: capacity days permuted, same values and 0/1 column | 20.04 / 20.13 | 13.94 / 12.06 | 18.42 |

Single seed, 50 epochs each. Core = the 12 Core zones (`core_zones` slice in the results files), spreads over Core-Core borders.

Result: the capacity values add nothing. The real capacity and the scrambled control differ by 0.03 in Core MAE, far inside the 0.5 that single-seed variants of this model span. All three runs beat the baseline on Core MAE by 0.15 to 0.19 on validation and 0.34 to 0.45 on test, but the control gains the same, so that comes from the 0/1 column or the random start, not from the capacity, and one seed cannot tell those two apart. Spread MAE and spread F1 do not move.

### Engineered features and constraint exposure (not a checkpoint)

These runs are kept out of the checkpoint table too. They keep the layers of `c3_gat_hourmix` and change only what goes in: the day-D inputs come from Sophie-An's engineered zone table (`zone_features_hourly`, built by `epgnn.pipeline` on branch `skl`). Each run adds one group of inputs to the run before it, so a gain can be traced to that one addition. Every input is known at the cutoff (`tests/test_engineered_inputs.py`).

| Run | Config | What it adds to the run before | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|---|
| baseline | `c3_gat_hourmix` | from the table above: 11 day-D inputs, lag-24 weather | 17.43 | 19.00 | 20.87 | 14.35 |
| 1 | `c3_gat_hourmix_asof_e50` | cutoff-safe weather (`*_asof`) in place of the lag-24 weather | 17.57 | 18.80 | 20.70 | 14.33 |
| 2 | `c3_gat_hourmix_feat_e50` | 14 engineered columns: yesterday's price statistics, its mean over Europe and over the neighbours, load-forecast shape, heat stress, weekend. The cross-hour layer reads every day-D input (`mixer_inputs: all`) | 17.40 | 18.71 | 20.82 | 14.23 |
| 3 | `c3_gat_hourmix_feat_jao24` | each Core zone's exposure to the flow-based constraints of D-1: 6 columns and a 0/1 "has a value" column | **17.10** | **17.80** | **19.30** | 14.19 |
| 4 | `c3_gat_hourmix_feat_jao_e50` | run 2 plus the same exposure for day D itself. JAO publishes that domain at 10:30 local time on D-1, before the cutoff, but the table has no publication time per hour, so this run is conditional on on-time publication | 17.04 | 18.16 | 19.99 | 14.21 |

Single seed, 45 zones, 50 epochs each. Core = the 12 Core zones (`core_zones` slice in the results files).

Steps between runs, as MAE differences with a 95% interval from a paired bootstrap over calendar weeks (2,000 resamples of the saved predictions). Negative is better.

| Step | Validation | Test |
|---|---|---|
| run 1 − baseline (safe weather) | +0.15 [+0.09, +0.21] | −0.20 [−0.31, −0.09] |
| run 2 − run 1 (engineered columns) | −0.17 [−0.40, +0.08] | −0.09 [−0.31, +0.13] |
| run 3 − run 2 (constraints of D-1) | −0.30 [−0.48, −0.12] | −0.91 [−1.17, −0.66] |
| run 4 − run 2 (constraints of day D) | −0.37 [−0.59, −0.16] | −0.55 [−0.75, −0.35] |
| run 4 − run 3 (day D against D-1) | −0.07 [−0.21, +0.08] | +0.36 [+0.16, +0.57] |
| run 3 − baseline | −0.32 [−0.51, −0.16] | −1.20 [−1.48, −0.95] |

Result: the constraint exposure is the one addition that clearly helps. Run 3 is 0.91 below run 2 on test and 0.30 below on validation, and the gain is largest where the constraints are: 1.52 on the Core zones on test against 0.67 on the others. The constraints of day D are no better than those of D-1 (level on validation, 0.36 worse on test), so run 3, which needs no assumption about publication time, is the one to keep. The engineered columns alone and the cutoff-safe weather move the error by less than the noise below. This is one seed: the constraint gain needs other seeds before it counts as a finding.

**Same training for every run.** With the default `patience: 8`, runs 1, 2 and 4 first stopped early while run 3 and the baseline reached epoch 50. The `_e50` configs repeat them with `patience: 50`; the early epochs are identical, so each pair is one training at two stopping points:

| Run | Stopped early | Val / test MAE | 50 epochs | Val / test MAE |
|---|---|---|---|---|
| 1 | `c3_gat_hourmix_asof` (38 epochs, best 30) | 17.76 / 18.55 | `c3_gat_hourmix_asof_e50` (best 49) | 17.57 / 18.80 |
| 2 | `c3_gat_hourmix_feat` (40 epochs, best 32) | 17.44 / 18.38 | `c3_gat_hourmix_feat_e50` (best 41) | 17.40 / 18.71 |
| 4 | `c3_gat_hourmix_feat_jao` (32 epochs, best 24) | 17.25 / 18.01 | `c3_gat_hourmix_feat_jao_e50` (best 41) | 17.04 / 18.16 |

Training on lowered the validation error a little each time and raised the test error by 0.15 to 0.33. So run 3 did not win by training longer, and the test MAE of one run moves by about 0.3 with its stopping point: a step smaller than that cannot be told from noise.

**25-hour day.** On the day of the autumn clock change the 24-hour-lag columns of `zone_features_hourly` read day D's own first hour in their last slot, and `price_d1_*` include that price on every slot of the day. `samples.day_inputs` replaces those values (`features.LAG24_COLUMNS`, `features.PRICE_D1`), so the runs above do not see them; code that reads the table directly should apply the same rule.

### Attention heads and per-zone output heads (not a checkpoint)

Two architecture variations of the best run above, `c3_gat_hourmix_feat_jao24`, also kept out of the checkpoint table. Each run changes one thing and trains the full 50 epochs (`patience: 50`). `_seed1` changes nothing but the seed and is the noise the others are read against.

| Config | What changes | Parameters | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|---|
| `c3_gat_hourmix_feat_jao24` | the run above: 4 attention heads of 16, one output head shared by all zones, seed 0 | 121,089 | **17.10** | 17.80 | **19.30** | 14.19 |
| `..._seed1` | seed 1 | 121,089 | 17.17 | **17.71** | 19.39 | **14.01** |
| `..._heads1` | 1 attention head of 64 in both GATv2 layers | 121,089 | 17.34 | 18.06 | 20.08 | 14.17 |
| `..._heads8` | 8 attention heads of 8 | 121,089 | 17.22 | 18.08 | 20.05 | 14.16 |
| `..._zoneout` | `zone_head: linear`: the head's hidden layers stay shared, the last layer (128 → 1) is one per zone | 126,765 | 17.17 | 18.16 | 19.89 | 14.30 |
| `..._zonehead` | `zone_head: mlp`: the whole head (64 → 128 → 128 → 1) is one per zone | 1,219,373 | 17.25 | 17.93 | 19.49 | 14.59 |

45 zones, 50 epochs each. Differences from the first row, with a 95% interval from a paired bootstrap over calendar weeks. Positive is worse.

| Run | Validation MAE | Test MAE | Test Core MAE | Test spread MAE |
|---|---|---|---|---|
| `_seed1` | +0.07 [−0.03, +0.17] | −0.09 [−0.21, +0.04] | +0.09 [−0.15, +0.33] | −0.18 [−0.25, −0.11] |
| `_heads1` | +0.24 [+0.07, +0.42] | +0.26 [+0.11, +0.41] | +0.78 [+0.47, +1.12] | −0.02 [−0.09, +0.05] |
| `_heads8` | +0.12 [−0.05, +0.27] | +0.28 [+0.14, +0.41] | +0.75 [+0.46, +1.04] | −0.03 [−0.11, +0.04] |
| `_zoneout` | +0.07 [−0.04, +0.18] | +0.36 [+0.21, +0.51] | +0.59 [+0.29, +0.91] | +0.11 [+0.02, +0.20] |
| `_zonehead` | +0.15 [−0.01, +0.32] | +0.13 [+0.01, +0.26] | +0.19 [−0.09, +0.48] | +0.40 [+0.28, +0.50] |

Result: neither variation beats 4 heads with a shared output head.

- **Head count.** The GATv2 layer has the same number of parameters for any head count, so only the number of attention patterns differs. 1 head and 8 heads are both about 0.27 worse on test and 0.75 worse on the Core zones; on validation 1 head is 0.24 worse and 8 heads is level.
- **Per-zone heads.** Until now every weight was shared by all zones. The whole head per zone overfits: its best epoch is 35 and the training loss keeps falling after it (0.132 at epoch 50 against 0.140 for the shared head), and the spread MAE is 0.30 worse on validation and 0.40 worse on test, so the forecasts of neighbouring zones agree less. The last layer per zone is level on validation and 0.36 worse on test.
- **Seed.** The same model with seed 1 lands within 0.1 of seed 0 on validation and test MAE, so the score of the best run is not a lucky seed. The losses above are larger than that gap but about the size of the 0.3 a run moves with its stopping point (previous subsection): read them as "no gain", not as a ranking.

### The Tschora et al. 2023 benchmark: their zones, years and retraining (not a checkpoint)

Kept out of the checkpoint table: these runs do not change the model. They put it on the zones, years and retraining protocol of the closest published work, so that our error can be read next to theirs. Tschora, Pierre, Plantevit and Robardet, "Forecasting Electricity Prices: an Optimize then Predict-based approach" (IDA 2023; Tschora's thesis, chapter 4) train a graph network on 35 European zones and report a test MAE of 10.14 to 10.23 EUR/MWh on 2020-2021. Our own scores cannot be set against that number: they are on 45 zones and on 2025-26, when prices moved far more (weekly persistence scores 29.0 on our test period and 16.2 on theirs).

**What stays ours.** The model, the data tables and the cutoff. The config is `c3_gat_hourmix_feat_e50` (run 2 of the engineered-features subsection): same layers, sizes, loss and inputs. The constraint inputs of run 3 are left out because the Core constraint data starts in June 2022. No setting was searched on their data; the only one that differs is the epoch cap, 30 instead of 50, to make 25 refits per run affordable.

**What is theirs**, read from their code (github.com/Leonardbcm/OPALE), which is more specific than the paper:

- **Zones.** The 35 of the thesis's Figure 4.4: our 45 without BA, BG, HR, IE_SEM, IT_CALA, ME, MK, PL, RO and RS. They predict 33 of them; Swiss and British prices are inputs only. Here all 35 are predicted and the 33 are scored (the `score_zones` slice of the results files).
- **Test period.** 2020-01-01 to 2021-12-31, forecast in 25 blocks of 30 days.
- **Retraining.** Every block gets its own model, built from scratch on the 1,440 days that end the day before the block. 365 of those days, drawn at random, are held out to stop training and the weights are fitted on the other 1,075 (`run_recalibrate` in their `src/models/model_utils.py`: `MySplitter(n_val, shuffle = True)` with `n_val` 365, `step` 30 and `calibration_window` 1440). The held-out days lie between the fit days, not after them, so this is not a look-ahead check; what keeps the test honest is that a model never sees a day of its own block or a later one.

`epgnn/recalibrate.py` runs this protocol for any config that has a `recalibration:` section:

```bash
python -m epgnn.recalibrate configs/experiments/tschora23_gat_feat.yaml
# -> results/tschora23_gat_feat.json, runs/tschora23_gat_feat/pred_test.npy (the 25 block forecasts joined)
```

Blocks are independent: start the same command in several terminals and each process takes the next open block; an interrupted run resumes where it stopped. One refit of the 35-zone model takes about 20 minutes on one CPU core, 8.6 core-hours for a run.

| Forecast | Graph | MAE | MAE 2020 | MAE 2021 | sMAPE | CC |
|---|---|---|---|---|---|---|
| weekly persistence | | 16.23 | 8.32 | 24.16 | 33.0% | 0.791 |
| their dense network (paper, 5 variants) | | 12.96 to 13.97 | | | 28.3 to 29.8% | 0.893 to 0.909 |
| their graph network (paper, 5 variants) | 35 zones, 63 links | 10.14 to 10.23 | | | 24.5 to 24.6% | 0.925 to 0.926 |
| `tschora23_gat_feat` | 35 zones, 65 links | **9.82** | 5.04 | 14.62 | 20.2% | 0.929 |
| `tschora23_gat_feat_self` | 35 zones, links off (`graph: self`) | 9.97 | 5.14 | 14.82 | 20.6% | 0.927 |
| `tschora23_gat_feat_45zones` | all 45 zones, 90 links | 9.77 | 5.03 | 14.53 | 20.2% | 0.929 |

All rows are scored on their 33 target zones and all 578,952 zone-hours of 2020-2021; MAE in EUR/MWh. sMAPE and CC follow their `src/analysis/metrics.py`: sMAPE = 200 x |y - forecast| / (|y| + |forecast|), and CC is the correlation between forecast and price over the days, per zone and hour, averaged. Their five variants differ in the link features (transfer capacity or one of four flow estimates). Single seed, 120,193 parameters.

Differences from `tschora23_gat_feat`, with a 95% interval from a paired bootstrap over calendar weeks (2,000 resamples of the saved predictions):

| Run | MAE difference |
|---|---|
| `_self` (links off) | +0.15 [+0.03, +0.28] |
| `_45zones` | -0.05 [-0.15, +0.04] |

Result: on their benchmark the model is level with their graph network or slightly ahead of it.

- **Against the paper.** 9.82 against 10.14 to 10.23, with a lower sMAPE and about the same correlation. Read it as "on par", not as a win: this is one seed, our ENTSO-E download is not theirs, and the inputs differ in both directions. They feed next-day renewable and programmable generation forecasts, transfer capacities or estimated flows on the links, and the Swiss and British prices of the delivery day; we have none of these. We feed a week of hourly history, weather known at the cutoff and the engineered columns.
- **Links.** Turning the links off costs 0.15, and the links-on run is ahead in 20 of the 25 blocks and in 30 of the 33 zones. That is small next to the gap of about 3 between their graph and dense networks: our model without links (9.97) is already level with their graph network. The links-off run is not blind to its neighbours: `nb_price_lag24`, the mean of the neighbours' prices of the day before, stays among its inputs, so 0.15 is what message passing adds on top of that column.
- **Zone set.** Adding the ten zones they leave out changes nothing that can be told from noise. The 35-zone runs already see a little of those zones: `europe_price_lag24` and `nb_price_lag24` come from `zone_features_hourly`, where they are means over all 45 zones and over every interconnected neighbour. In the 35-zone graph IT_SICI has no link, because its only interconnector goes to IT_CALA.
- **Where the error is.** 2021 carries three times the error of 2020, and the four blocks from 22 September 2021, when gas prices rose, score 23 to 41 against 4 to 8 for all of 2020. Any model on this benchmark is ranked mostly on those months.
- **Stopping.** With held-out days between the fit days the validation loss keeps falling: every refit of the main run used all 30 epochs (best epoch 24 to 30). Their code stops on a 20-epoch moving average of the validation loss with a patience of 20 epochs and no epoch cap to speak of, so the two stopping rules are not the same.

Two notes on the files. The 45-zone refits ran at half speed to keep a laptop cool, so the `seconds` in that results file are not a measure of its cost. And the `rel_mae` of its `all` slice is NaN: IT_CALA starts on 2021-01-01 and has no price a week earlier for its first seven days; the `score_zones` slice does not contain that zone.

### Retraining on our own test period (not a checkpoint)

The retraining scheme of the previous subsection, applied to the best model on our own test period. `c3_gat_hourmix_feat_jao24` is unchanged: all 45 zones, the same layers and inputs, the constraint columns included. Only the training protocol differs: the test period is forecast in blocks, each by a model built from scratch on the 1,440 days before it, with 365 of those days held out at random to stop training (`epgnn.recalibrate`). The settings were fixed before the runs: the 30-epoch cap of the `tschora23_*` runs, seed 0, nothing tuned on the test period.

| Config | What it is | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|
| `c3_gat_hourmix_feat_jao24` | the best model, fit once on 2016 to March 2024 (from above) | 17.80 | 19.30 | 14.19 |
| `c3_gat_hourmix_feat_jao24_seed1` | the same, seed 1 | 17.71 | 19.39 | 14.01 |
| `c3_gat_hourmix_feat_jao24_refit_once` | one model, built on the 1,440 days before the test period and never replaced | 17.94 | 19.02 | 14.22 |
| `c3_gat_hourmix_feat_jao24_refit30` | a new model every 30 days, 19 in all | **17.41** | **18.56** | **13.84** |

45 zones, 565,320 zone-hours. Differences in test MAE, with a 95% interval from a paired bootstrap over calendar weeks (2,000 resamples of the saved predictions). Negative is better.

| Difference | Whole test period | Before Oct 2025 | From Oct 2025 |
|---|---|---|---|
| `refit30` - fit once | -0.39 [-0.62, -0.14] | -0.43 [-0.72, -0.14] | -0.36 [-0.69, -0.04] |
| `refit30` - fit once, seed 1 | -0.30 [-0.51, -0.11] | -0.18 [-0.42, +0.06] | -0.36 [-0.65, -0.10] |
| `refit_once` - fit once | +0.14 [-0.07, +0.35] | -0.16 [-0.42, +0.10] | +0.29 [+0.03, +0.56] |
| `refit30` - `refit_once` | -0.53 [-0.73, -0.34] | -0.27 [-0.56, +0.00] | -0.66 [-0.93, -0.40] |

Result: refitting every 30 days helps, by a modest amount.

- **Size.** 0.39 below the fit-once model (0.30 below its second seed), with intervals that exclude zero; 0.74 on the Core zones [-1.16, -0.36] and 0.35 on the spread MAE [-0.48, -0.23]. The gain is about the size of the 0.3 a single run moves with its stopping point, and `refit30` is one seed.
- **Where it comes from.** From replacing the model every 30 days: `refit30` and `refit_once` are trained the same way, and the difference between them is 0.53, growing with the distance from the single model's training data (0.27 before October 2025, 0.66 after). One model on the last 1,440 days is level with the model fitted on eight years, and worse from October 2025, but that pair differs in more than the years it sees: `refit_once` has 1,075 fit days against 3,013 and about 2,000 update steps against about 9,300. So it does not show that newer data alone is no help.
- **By block.** `refit30` is ahead of the fit-once model in 15 of the 19 blocks: all seven up to late October 2025, behind by 0.15 to 0.82 in the four blocks from 28 October 2025 to 24 February 2026, and ahead again in the last eight, by 0.06 to 1.71.

Read these numbers on test MAE only: under this protocol the validation year (April 2024 to March 2025) lies inside the training windows, so there is no validation score to set next to the tables above. The `seconds` in the two results files are not a measure of cost: the workers ran at three quarters of full speed and the machine slept twice.

### Monthly fine-tuning of the best model (not a checkpoint)

The other way to keep a model current: keep it and train it a little further every month, instead of building a new one. This is the method of `rolling` in `epgnn/models/gat_scope.py` on branch `skl` (Sophie-An's), with its settings, applied to the best model. `epgnn/rolling.py` implements it for the models of this branch; a config switches it on with `rolling:`.

- **The roll.** Validation and test are forecast one calendar month at a time, 30 months in all. Before each month but the first, the same weights are trained for 2 epochs at a learning rate of 0.0001 on the 730 days that end the day before the month. There is no early stopping and no held-out data inside the roll; the inputs keep the scaling of the initial fit.
- **The start.** `init_from: c3_gat_hourmix_feat_jao24` loads that run's saved weights instead of fitting again, and the run checks that the loaded model reproduces that run's forecasts (largest difference 0.0000 EUR/MWh). So the "fit once" row below is the same model before any update.

```bash
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_rolling.yaml   # needs runs/c3_gat_hourmix_feat_jao24/model.pt
# -> results/c3_gat_hourmix_feat_jao24_rolling.json; the forecasts of the initial fit in runs/<name>/pred_<split>_static.npy
```

| Config | What it is | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|
| `c3_gat_hourmix_feat_jao24` | the best model, fit once | 17.10 | 17.80 | 19.30 | 14.19 |
| `c3_gat_hourmix_feat_jao24_refit30` | a new model every 30 days (previous subsection) | | 17.41 | 18.56 | 13.84 |
| `c3_gat_hourmix_feat_jao24_rolling` | the best model, fine-tuned every month | 17.04 | **16.82** | **17.88** | **13.57** |

45 zones, seed 0, 16 minutes for the 29 updates on two CPU threads. Differences in test MAE, with a 95% interval from a paired bootstrap over calendar weeks. Negative is better.

| Difference | Whole test period | Before Oct 2025 | From Oct 2025 | Core | Spread |
|---|---|---|---|---|---|
| fine-tuned - fit once | -0.98 [-1.17, -0.79] | -0.87 [-1.08, -0.66] | -1.03 [-1.29, -0.77] | -1.41 [-1.77, -1.08] | -0.62 [-0.72, -0.52] |
| fine-tuned - fit once, seed 1 | -0.89 [-1.08, -0.72] | -0.62 [-0.79, -0.45] | -1.03 [-1.27, -0.79] | -1.51 [-1.86, -1.18] | -0.44 [-0.53, -0.35] |
| fine-tuned - `refit30` | -0.59 [-0.75, -0.44] | -0.44 [-0.65, -0.23] | -0.67 [-0.89, -0.46] | -0.67 [-0.91, -0.43] | -0.27 [-0.35, -0.20] |

Result: fine-tuning is the largest gain of any protocol tried, and the cheapest.

- **Size.** 0.98 below the same model without updates, about three times the 0.3 a run moves with its stopping point, and 0.59 below the model rebuilt every 30 days. By calendar month it is the lowest of fit once, `refit_once`, `refit30` and fine-tuned in 16 of the 18 test months and level with fit once in the other two (12.10 against 12.06 in December 2025, 16.13 for both in February 2026).
- **Validation barely moves** (17.10 to 17.04). The initial fit was trained up to the day before the validation year and its epoch was chosen on that year, so there is little to correct there; the test period starts a year later.
- **How far to trust it.** One seed. The settings are the ones of branch `skl`, unchanged and fixed before the run, but this test period has been looked at many times across the team's experiments.

For scale, on the same test period: weekly persistence 29.0, LEAR refitted monthly 18.43, and the fine-tuned interconnector GAT of branch `skl` 17.35 to 17.40 over three seeds (numbers from that branch, not rerun here).

### Constraint forms: on the links, as nodes, as folded links (not a checkpoint)

Seven other ways to give the model the Core flow-based constraints, next to the six per-zone summaries of `c3_gat_hourmix_feat_jao24`. Each run starts from `c3_gat_hourmix_feat_e50` (no constraint input) and adds one form through the config key `constraints:` (`epgnn/data/constraints.py`, `epgnn/models/gat.py`); none of them also has the six summaries. Every form reads the domain of the same UTC hour one day earlier, published on D-2 and so known at the cutoff under any reading of the publication times. The source is `constraints_hourly` (built by `epgnn.pipeline` on branch `skl`): about 109 constraints per hour, from June 2022, with a PTDF towards each of the 12 Core zones. Zones outside the Core region and days before June 2022 get no constraint input.

- **`form: links`.** Nine numbers on each existing link between two Core zones: for each direction of an exchange across it, how many constraints it loads (zone-to-zone PTDF of 0.05 or more), the smallest RAM/Fmax among them, their tightness and the room left in MW, plus a 0/1 column. `message: att` puts them in the GATv2 attention score, `message: pair` in pairwise messages.
- **`form: nodes`.** Every constraint of the hour as a node with eight scale-free features (the set of `gat_constraints.py` on branch `skl`). In each block the constraints collect the zones' states weighted by zone-to-rest PTDF, then each Core zone attends over the constraints it loads. `cnode_l3` has three blocks instead of two.
- **`form: meta`.** The two hops zone, constraint, zone folded into one: a link between every pair of Core zones (132) whose strength is summed over the constraints both load. `message: weight` uses that strength as a fixed weight; `att` and `pair` feed five numbers per link to an attention score or to pairwise messages.
- **`control: scrambled`** feeds the real domain of a random other day. It was not run for these forms.

Each run was fit once (50 epochs, `patience: 50`, seed 0) and then fine-tuned every month as in the previous subsection (`<name>_rolling`). `c3_gat_hourmix_feat_rolling` is the no-constraints model fine-tuned the same way.

```bash
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_cnode.yaml           # one form, fit once
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_cnode_rolling.yaml   # the same, fine-tuned; needs runs/c3_gat_hourmix_feat_cnode/model.pt
```

MAE in EUR/MWh on all zones. Differences are in test MAE against the no-constraints model under the same scheme, with a 95% interval from a paired bootstrap over calendar weeks. Negative is better.

| Config (`c3_gat_hourmix_feat_...`) | Constraint input | Parameters | Fit once: val / test MAE | Test difference to none | Fine-tuned (`..._rolling`): val / test MAE | Test difference to none |
|---|---|---|---|---|---|---|
| `e50` | none | 120,193 | 17.40 / 18.71 |  | 17.14 / 16.92 |  |
| `jao24` | six summaries per Core zone (the best model) | 121,089 | 17.10 / 17.80 | -0.91 [-1.16, -0.66] | 17.04 / 16.82 | -0.10 [-0.18, -0.01] |
| `clink_att` | link numbers in the attention score | 121,345 | 17.21 / 17.97 | -0.74 [-1.01, -0.49] | 17.06 / 16.87 | -0.06 [-0.13, +0.02] |
| `clink_pair` | link numbers in the message | 129,281 | 17.33 / 18.16 | -0.55 [-0.72, -0.39] | 17.08 / 16.76 | -0.17 [-0.25, -0.08] |
| `cnode` | constraint nodes, two blocks | 147,201 | 17.22 / 17.97 | -0.74 [-0.96, -0.51] | 17.10 / 16.85 | -0.07 [-0.15, +0.01] |
| `cnode_l3` | constraint nodes, three blocks | 185,313 | 17.29 / 18.08 | -0.63 [-0.84, -0.41] | 17.05 / 16.85 | -0.07 [-0.17, +0.05] |
| `cmeta_weight` | folded links, fixed weights | 136,577 | 17.19 / 17.88 | -0.83 [-1.06, -0.61] | 17.03 / 16.84 | -0.08 [-0.15, 0.00] |
| `cmeta_att` | folded links in the attention score | 137,345 | 17.17 / 18.13 | -0.58 [-0.79, -0.39] | 17.07 / 16.94 | +0.02 [-0.07, +0.10] |
| `cmeta_pair` | folded links in the message | 145,665 | 17.48 / 18.26 | -0.45 [-0.65, -0.25] | 17.19 / 16.86 | -0.06 [-0.14, +0.02] |

The same on the price difference across the 21 links that join two Core zones:

| Config | Fit once: Core-border spread MAE | Difference to none | Fine-tuned: Core-border spread MAE | Difference to none |
|---|---|---|---|---|
| `e50` | 12.34 |  | 11.81 |  |
| `jao24` | 12.34 | 0.00 [-0.14, +0.12] | 11.82 | +0.01 [-0.06, +0.08] |
| `clink_att` | 12.34 | 0.00 [-0.09, +0.10] | 11.77 | -0.04 [-0.10, +0.01] |
| `clink_pair` | 12.25 | -0.09 [-0.18, 0.00] | 11.78 | -0.03 [-0.10, +0.03] |
| `cnode` | 12.19 | -0.15 [-0.26, -0.04] | 11.64 | -0.17 [-0.24, -0.11] |
| `cnode_l3` | 12.03 | -0.31 [-0.42, -0.20] | 11.63 | -0.18 [-0.24, -0.11] |
| `cmeta_weight` | 12.16 | -0.18 [-0.29, -0.08] | 11.74 | -0.07 [-0.14, 0.00] |
| `cmeta_att` | 12.12 | -0.22 [-0.34, -0.09] | 11.65 | -0.16 [-0.23, -0.09] |
| `cmeta_pair` | 12.18 | -0.16 [-0.29, -0.03] | 11.61 | -0.20 [-0.28, -0.12] |

Result: every form helps a model that is fit once, none beats the six summaries, and monthly fine-tuning absorbs almost all of the gain.

- **Fit once.** The seven forms are 0.45 to 0.83 below no constraints and the six summaries 0.91. Folded links with fixed weights and constraint nodes with two blocks are level with the summaries inside their intervals; the other five are 0.17 to 0.46 behind. A third block does not help.
- **Fine-tuned.** The nine runs span 16.76 to 16.94. `clink_pair` is lowest, but it is not separable from the summaries (-0.06 [-0.15, +0.01]) and is no better on validation. Fine-tuning lowers the no-constraints model by 1.79 and the summaries model by 0.98: the two gains overlap.
- **Where the fit-once gain sits.** On the Core zones the six summaries lower the error by 4 to 6 between 09:00 and 16:00 Brussels time and raise it by up to 1.5 at night. Four fifths of the gain comes from June 2025 and April to September 2026. It is 3.77 in the hours when the 12 Core prices are within 10 EUR/MWh of each other and 0.65 when they are more than 100 apart. Zones with no constraint data gain too (0.67 on average). Fine-tuned, the summaries move no hour of the day by more than 0.5.
- **Core-border spreads.** The one difference that survives fine-tuning: constraint nodes and folded links in attention or in the message are 0.16 to 0.20 below no constraints, with intervals clear of zero. The six summaries and the link numbers are not. Four fit-once variants of the summaries model (two seeds, one or eight heads) span 12.30 to 12.38 on this metric; a forecast of no price difference would score 13.18.
- **How far to trust it.** One seed per run, 18 runs and several ways of slicing the same test period, no scrambled control. The fit-once gains are large against the 0.1 between seeds and the 0.3 a run moves with its stopping point; the fine-tuned differences are not. On Sophie-An's interconnector GAT, fine-tuned every two months, Arsen finds no gain from the six summaries or from constraint nodes either (branch `experiments/gat-adaptation-results`).

### Wind and solar forecasts as inputs (not a checkpoint)

The model's only input about the delivery day itself is the load forecast. These runs add ENTSO-E's day-ahead forecasts of wind and solar generation (item 14.1.D). The raw table is `entsoe_wind_solar_forecast` v1.0, downloaded through the API (`scripts/datasets/pull_entsoe_extra.py`, `build_entsoe_wind_solar_forecast.py`). Six zone features are computed from it by `epgnn/data/windsolar.py` and stored in `zone_features_hourly` v1.1 (`scripts/datasets/add_windsolar_to_zone_features.py`): solar and wind as shares of the load forecast, the load left after both relative to the zone's normal load, the change of the renewable share on last week, and the renewable share of the neighbours and of all zones together. Two 0/1 columns say whether solar and wind have a value.

Each feature exists in two versions, and the difference is the point of this subsection:

- **`ws_lag24` (safe).** The forecast of the same hour one day earlier. It was due on the evening of D-2, so it is known at the cutoff.
- **`ws_day` (not usable at our cutoff for most zones).** The forecast of the delivery hour itself. ENTSO-E only requires it by 18:00 Brussels time on D-1, and the raw table has no publication times. A live check on 6 Dec 2026 (polling the API every 30 minutes for the forecast of the next day) found it published for **10 of 45 zones by 10:00 UTC**, the cutoff, and for 11 by 11:00 UTC, when the day-ahead auction closes; 33 more zones followed between 12:00 and 17:30 UTC, after the auction results were out (AT, CZ, GR, HU, IE_SEM and NO_1 to NO_5 were the early ones). One day, a Sunday. So the `ws_day` runs measure what tomorrow's wind and solar are worth, not what a forecast made at the cutoff can use.

```bash
scripts/datasets/datasets.py pull                                                       # zone_features_hourly v1.1 is pinned on this branch
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_ws24.yaml             # fit once, 50 epochs
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_ws24_rolling.yaml     # fine-tuned every month; needs the fit's model.pt
```

Fit once (seed 0, 50 epochs, `patience: 50`):

| Config (`c3_gat_hourmix_feat_...`) | Inputs | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|
| `e50` | no constraints, no wind and solar (from above) | 17.40 | 18.71 | 20.82 | 14.23 |
| `jao24` | the best model: six constraint summaries (from above) | 17.10 | 17.80 | 19.30 | 14.19 |
| `ws24` | `e50` + the forecast of the same hour one day earlier | 16.99 | 17.50 | 19.02 | 14.10 |
| `jao24_ws24` | `jao24` + the forecast of the same hour one day earlier | 17.10 | 17.31 | 18.62 | 14.11 |
| `ws` | `e50` + the forecast of the delivery hour | 14.55 | 16.30 | 17.56 | 13.15 |
| `jao24_ws` | `jao24` + the forecast of the delivery hour | 14.53 | **15.37** | 16.04 | 12.98 |
| `cnode_ws` | constraint nodes (`cnode`) + the forecast of the delivery hour | 14.52 | 16.47 | 17.98 | 13.45 |

Fine-tuned every month (`<name>_rolling`, as in the subsection on monthly fine-tuning):

| Config (`c3_gat_hourmix_feat_...`) | Inputs | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|
| `rolling` | `e50` fine-tuned (from above) | 17.14 | 16.92 | 18.02 | 13.56 |
| `jao24_rolling` | `jao24` fine-tuned (from above) | 17.04 | 16.82 | 17.88 | 13.57 |
| `ws24_rolling` | `ws24` fine-tuned | 16.92 | 16.64 | 17.59 | 13.50 |
| `jao24_ws24_rolling` | `jao24_ws24` fine-tuned | 16.94 | 16.65 | 17.65 | 13.55 |
| `ws_rolling` | `ws` fine-tuned | 14.31 | 14.25 | 14.57 | 12.33 |
| `jao24_ws_rolling` | `jao24_ws` fine-tuned | 14.30 | 14.15 | 14.54 | 12.34 |
| `cnode_ws_rolling` | `cnode_ws` fine-tuned | 14.29 | **14.12** | 14.41 | 12.33 |

Differences in test MAE, with a 95% interval from a paired bootstrap over calendar weeks. Negative is better.

| Difference | Fit once | Fine-tuned |
|---|---|---|
| forecast of one day earlier: `ws24` - `e50` | -1.21 [-1.47, -0.97] | -0.28 [-0.39, -0.18] |
| forecast of one day earlier: `jao24_ws24` - `jao24` | -0.49 [-0.69, -0.31] | -0.17 [-0.28, -0.07] |
| forecast of the delivery hour: `ws` - `e50` | -2.41 [-2.86, -1.94] | -2.67 [-2.99, -2.36] |
| forecast of the delivery hour: `jao24_ws` - `jao24` | -2.43 [-2.79, -2.10] | -2.67 [-2.95, -2.39] |
| forecast of the delivery hour: `cnode_ws` - `cnode` | -1.50 [-1.95, -1.03] | -2.73 [-3.03, -2.44] |
| constraint summaries on top of it: `jao24_ws` - `ws` | -0.93 [-1.16, -0.72] | -0.10 [-0.18, -0.02] |
| constraint nodes on top of it: `cnode_ws` - `ws` | +0.17 [-0.03, +0.39] | -0.13 [-0.20, -0.07] |

Result: tomorrow's wind and solar are worth more than anything else tried, and almost none of it is available at our cutoff.

- **The forecast of the delivery hour** lowers the test error by 2.4 fit once and by 2.7 fine-tuned, to 14.12 to 14.25. Unlike the constraint gain it does not shrink under fine-tuning. Core zones improve by about 3.4 and spreads by 1.2 (13.56 to 12.33); validation moves the same way (17.1 to 14.3). Read it as an upper bound: it assumes a forecast that most operators publish after the auction.
- **The forecast of one day earlier**, the version that is safe, gives 0.2 to 0.3 fine-tuned: 16.64 against 16.92 without constraints and 16.65 against 16.82 with them. That is the best result on this branch that needs no assumption, and it is small against the 0.1 between seeds and the 0.3 a run moves with its stopping point. Spreads do not improve.
- **Constraints still add about 0.1 on top.** With tomorrow's wind and solar in the model, the summaries add 0.10 and constraint nodes 0.13 when fine-tuned, the same as without. Knowing what loads the constraints did not make them more useful.
- **How far to trust it.** One seed per run. The publication check is one day. The API returns the latest revision of a forecast, so even the safe version may hold values revised after the fact.

### Generation outages as inputs (not a checkpoint)

A second input about the delivery day's supply, and one with clean timing: the generation capacity that is out, as announced by the cutoff. The raw table is `entsoe_generation_outages` v1.0, built from ENTSO-E's bulk files of item 15.1.A-D (`scripts/datasets/pull_entsoe_files.py`, `build_entsoe_generation_outages.py`). Outage records are revised, often many times, and the bulk files keep every version with its publication time; for an hour of delivery day D the table counts only the newest version published by 10:00 UTC on D-1, so an outage prolonged or announced after the cutoff is not in the value (`tests/test_outage_build.py`). Over all areas the announced capacity out is 98% of what turned out. Nine zone features are computed from it by `epgnn/data/outages.py` and stored in `zone_features_hourly` v1.2: the share of the reporting fleet that is out, the capacity out against the zone's normal load and its change on last week, the forced, nuclear, fossil and hydro parts, and the same ratio for the neighbours and for all zones together.

```bash
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_out.yaml             # fit once, 50 epochs
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_out_rolling.yaml     # fine-tuned every month; needs the fit's model.pt
```

Each run adds the outage columns to a model that already has a score, so the difference is the effect of outages alone. Fit once (seed 0, 50 epochs); differences in test MAE with a 95% interval from a paired bootstrap over calendar weeks, negative is better:

| Config (`c3_gat_hourmix_feat_...`) | Inputs | Val MAE | Test MAE | Test MAE, Core | Test spread MAE | Test difference to the same model without outages |
|---|---|---|---|---|---|---|
| `out` | `e50` (no constraints) + outages | 17.32 | 18.13 | 19.75 | 14.13 | -0.58 [-0.82, -0.35] |
| `jao24_out` | `jao24` (the best model) + outages | 17.24 | 17.97 | 19.67 | 14.27 | +0.17 [+0.04, +0.30] |
| `jao24_ws24_out` | `jao24_ws24` (+ the wind and solar forecast of one day earlier) + outages | 17.21 | 17.46 | 19.09 | 14.10 | +0.15 [+0.05, +0.24] |
| `jao24_ws_out` | `jao24_ws` (+ the wind and solar forecast of the delivery hour) + outages | 14.55 | 15.31 | 16.24 | 13.10 | -0.06 [-0.20, +0.07] |

Fine-tuned every month:

| Config (`c3_gat_hourmix_feat_...`) | Inputs | Val MAE | Test MAE | Test MAE, Core | Test spread MAE | Test difference to the same model without outages |
|---|---|---|---|---|---|---|
| `out_rolling` | `out` fine-tuned | 17.16 | 16.89 | 17.91 | 13.54 | -0.03 [-0.12, +0.05] |
| `jao24_out_rolling` | `jao24_out` fine-tuned | 17.05 | 16.80 | 17.91 | 13.59 | -0.02 [-0.11, +0.08] |
| `jao24_ws24_out_rolling` | `jao24_ws24_out` fine-tuned | 17.02 | 16.63 | 17.75 | 13.58 | -0.01 [-0.08, +0.06] |
| `jao24_ws_out_rolling` | `jao24_ws_out` fine-tuned | 14.32 | 14.11 | 14.45 | 12.45 | -0.04 [-0.11, +0.03] |

Result: outages add nothing that the model can use beyond what it already has.

- **Fine-tuned, no difference in any of the four settings.** Every interval includes zero, and neither the Core zones nor the spreads move (spreads are 0.11 worse in the last row).
- **Fit once, they help only the model without constraint inputs**, by 0.58 (1.07 on the Core zones). With the constraint summaries already in, they are neutral to slightly worse. This is the pattern of the constraint forms: a model that is going stale gains from any fresh signal about the state of the market, the signals overlap, and monthly fine-tuning supplies the same from recent prices.
- **Why so little.** Capacity out as announced is mostly planned and changes slowly, and maintenance is scheduled for periods of low demand: within a zone its level hardly correlates with the hourly price (median correlation 0.0 on the test period). Yesterday's prices already reflect which plants are offline.
- **How far to trust it.** One seed per run. Reporting differs by country (a few areas file records late or after the fact, Croatia files none), and only units of 100 MW and plants of 200 MW and more are in the source.

### Morning weather forecast as inputs (not a checkpoint)

The wind and solar forecasts of the delivery hour are worth about 2.4 to 2.7 EUR/MWh (two subsections up), but most zones publish them after the cutoff. These runs use a forecast with clean timing: the NOAA GFS weather run that starts at 00:00 UTC on D-1 and is published about six hours before the cutoff. The raw table is `morning_weather_gfs`: v1.0 is Arsen's build for ten zones (branch `experiments/gat-adaptation-results`), v1.1 his scripts run for all 45 zones. `epgnn/data/gfs.py` turns it into nine columns per zone and hour (`gfs_*`): the forecast temperature, wind and solar as fractions of capacity, and megawatt versions of them, scaled by a fleet size that is estimated from ENTSO-E's published forecasts of at least two days earlier. They are stored in `zone_features_hourly` v1.3 (ten zones) and v1.4 (all 45) by `scripts/datasets/add_gfs_to_zone_features.py`. `scripts/datasets/check_gfs_publication.py` checks the timing against the upload times in NOAA's public archive: of the 1,978 runs behind the table, 1,976 were uploaded before the cutoff (median 3.8 hours after the run starts), and the two late ones are in the training period.

```bash
scripts/datasets/datasets.py pull                                                        # zone_features_hourly v1.4 and morning_weather_gfs v1.1 are pinned on this branch
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_gfs45.yaml             # fit once, 50 epochs
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_gfs45_rolling.yaml     # fine-tuned every month; needs the fit's model.pt
```

The three ten-zone runs (`gfs`, `jao24_gfs`, `jao24_gfs_rolling`) were made with `zone_features_hourly` v1.3 pinned; every result file records the versions it read. Two differences are given for each run: to the best model trained the same way (`jao24`, test 17.80, for a run fit once; `jao24_rolling`, 16.82, for a fine-tuned run), and to the same model without the morning weather, which is the effect of the weather alone. Fit once (seed 0, 50 epochs); differences in test MAE with a 95% interval from a paired bootstrap over calendar weeks, negative is better:

| Config (`c3_gat_hourmix_feat_...`) | Inputs | Zones with their own weather | Val MAE | Test MAE | Test MAE, Core | Test spread MAE | Test difference to the best model trained the same way | Test difference to the same model without the morning weather |
|---|---|---|---|---|---|---|---|---|
| `gfs` | `e50` (no constraints) + morning weather | 10 | 15.87 | 16.40 | 17.36 | 13.51 | -1.40 [-1.61, -1.20] | -2.31 [-2.68, -1.94] |
| `jao24_gfs` | `jao24` (the best model) + morning weather | 10 | 15.75 | 16.63 | 17.59 | 13.79 | -1.17 [-1.36, -0.97] | -1.17 [-1.36, -0.97] |
| `gfs45` | `e50` + morning weather | 45 | 15.39 | 15.75 | 16.83 | 13.37 | -2.05 [-2.35, -1.78] | -2.96 [-3.36, -2.57] |
| `jao24_gfs45` | `jao24` + morning weather | 45 | 15.45 | 16.29 | 17.87 | 13.61 | -1.51 [-1.88, -1.11] | -1.51 [-1.88, -1.11] |
| `jao24_ws24_gfs45` | `jao24_ws24` (+ the wind and solar forecast of one day earlier) + morning weather | 45 | 15.29 | 15.37 | 16.34 | 13.27 | -2.43 [-2.74, -2.12] | -1.93 [-2.22, -1.66] |

Fine-tuned every month (the ten-zone `gfs` was not fine-tuned):

| Config (`c3_gat_hourmix_feat_...`) | Inputs | Zones with their own weather | Val MAE | Test MAE | Test MAE, Core | Test spread MAE | Test difference to the best model trained the same way | Test difference to the same model without the morning weather |
|---|---|---|---|---|---|---|---|---|
| `jao24_gfs_rolling` | `jao24_gfs` fine-tuned | 10 | 15.64 | 15.58 | 16.10 | 13.09 | -1.24 [-1.42, -1.05] | -1.24 [-1.42, -1.05] |
| `gfs45_rolling` | `gfs45` fine-tuned | 45 | 15.16 | 14.97 | 15.65 | 12.80 | -1.85 [-2.08, -1.62] | -1.95 [-2.19, -1.72] |
| `jao24_gfs45_rolling` | `jao24_gfs45` fine-tuned | 45 | 15.20 | 14.89 | 15.51 | 12.80 | -1.93 [-2.16, -1.69] | -1.93 [-2.16, -1.69] |
| `jao24_ws24_gfs45_rolling` | `jao24_ws24_gfs45` fine-tuned | 45 | 15.08 | 14.64 | 15.40 | 12.75 | -2.18 [-2.42, -1.94] | -2.00 [-2.25, -1.76] |

Result: the largest gain from any input so far, and the first that does not fade when the model is fine-tuned.

- **Best model + morning weather for all 45 zones: 17.80 to 16.29 fit once, 16.82 to 14.89 fine-tuned.** The fine-tuned gain is 1.93 (1.69 to 2.16), and the spread error falls from 13.57 to 12.80. Constraint inputs and outages lost their gain under fine-tuning; this one does not.
- **Ten zones to 45.** Fine-tuned, the ten-zone weather gains 1.24 and the 45-zone weather 1.93. With ten zones the gain is 3.19 in those ten, 1.42 in the zones linked to them and 0.07 in the zones with no link to them; with 45 zones it is 3.53, 2.32 and 0.79.
- **Against the ceiling.** ENTSO-E's forecast of the delivery hour, which is not known at the cutoff for most zones, gives 14.15 fine-tuned. The morning weather reaches 72% of that gain; 0.74 is left.
- **It is a gain in seeing supply.** Fine-tuned, the error falls by 6% in hours where ENTSO-E's wind and solar forecast is under 10% of load and by 21% where it is over 75%. Hours with a price of 30 EUR/MWh or less are 20% of the test period and carry 55% of the gain. At night (00:00 to 05:00) almost nothing changes (-0.17).
- **Constraints on top of the weather.** With the 45-zone weather the model without constraint inputs scores 15.75 fit once and 14.97 fine-tuned, against 16.29 and 14.89 with the six summaries (differences +0.54 [+0.32, +0.78] and -0.08 [-0.15, -0.01]). Fine-tuned, the summaries are worth about 0.1 with or without weather.
- **The wind and solar forecast of one day earlier, on top of the morning weather:** 14.64 fine-tuned against 14.89 without it (-0.25 [-0.34, -0.17]); fit once 15.37 against 16.29 (-0.92 [-1.18, -0.67]).
- **How far to trust it.** One seed per run, and no run with the weather of a shuffled day as a control. The weather-based estimates are generic (one turbine curve and six points per zone): their wind share follows ENTSO-E's forecast of the delivery hour with a median correlation of 0.70 by zone, the solar share with 0.96. The publication check uses upload times of NOAA's archive, not of the copy the table was built from.

### Structure variants, seeds and fine-tuning passes (not a checkpoint)

The last runs on the best model, `jao24_ws24_gfs45` (the row above: test 15.37 fit once, 14.64 fine-tuned): four changes to the network, seeds 1 and 2, and more passes per monthly update. The variants are config keys of `epgnn/models/gat.py`, all off by default, so the default model is unchanged (121,089 parameters; `tests/test_structure_variants.py`):

- `post_mixer: bigru` (`mix2`): a second cross-hour layer after the graph blocks, so what a zone hears from its neighbours at one hour reaches its other hours. Allowed only when every day-D input is known at the cutoff and there are no link or constraint inputs.
- `layers: 3` (`l3`): a third graph block, so a message travels three links.
- `global_node: mean` (`vnode`): a market-wide node in every block. Per (day, hour) the zones' states are averaged, passed through a small network and handed back to every zone (about 50k more parameters).
- `zone_pe: 8, pe_signs: fixed` (`pe8`): the zone's position as 8 Laplacian eigenvectors of the interconnector graph, each with a fixed sign (`epgnn/data/graph.py`, `laplacian_pe(fix_signs=True)`).

```bash
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_ws24_gfs45_vnode.yaml            # fit once, 50 epochs
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_ws24_gfs45_vnode_rolling.yaml    # fine-tuned every month; needs the fit's model.pt
python -m epgnn.run configs/experiments/c3_gat_hourmix_feat_jao24_ws24_gfs45_rolling_e8.yaml       # the best model, 8 passes per update; needs its model.pt
```

Seed 0, fine-tuned with 2 passes per update; differences in test MAE to the best model trained the same way, with a 95% interval from a paired bootstrap over calendar weeks, negative is better:

| Config (`c3_gat_hourmix_feat_jao24_ws24_gfs45_...`) | Val MAE, fit once | Test MAE, fit once | Val MAE, fine-tuned | Test MAE, fine-tuned | Test MAE, Core, fine-tuned | Test spread MAE, fine-tuned | Test difference, fit once | Test difference, fine-tuned |
|---|---|---|---|---|---|---|---|---|
| (the best model) | 15.29 | 15.37 | 15.08 | 14.64 | 15.40 | 12.75 | | |
| `mix2` | 15.34 | 15.52 | 15.00 | 14.58 | 15.31 | 12.77 | +0.15 [+0.04, +0.25] | -0.07 [-0.14, +0.01] |
| `l3` | 15.21 | 15.48 | 15.07 | 14.71 | 15.42 | 12.72 | +0.10 [+0.00, +0.21] | +0.06 [-0.02, +0.14] |
| `vnode` | 15.14 | 15.33 | 15.03 | 14.63 | 15.32 | 12.64 | -0.04 [-0.16, +0.06] | -0.02 [-0.11, +0.07] |
| `pe8` | 15.18 | 15.82 | 15.03 | 14.63 | 15.34 | 12.70 | +0.44 [+0.27, +0.64] | -0.01 [-0.09, +0.07] |

- **No variant beats the best model once fine-tuned.** All are within 0.07 of it on test, every interval includes zero, and on validation none is ahead by more than 0.08 (`mix2`, -0.08 [-0.17, +0.01]). The best model stays as it is.
- **The market-wide node is the only one with an effect: on spreads.** Test spread MAE -0.11 [-0.16, -0.07] fine-tuned, -0.18 [-0.25, -0.11] fit once.
- **The fixed-sign position hurts the model fit once** (+0.44 on test, +0.83 on Core zones) although it is ahead on validation (-0.11 [-0.22, -0.00]). Fine-tuning removes the difference.

**Seeds.** Seeds 1 and 2 of the best model, fit once and fine-tuned (`_seed1`, `_seed2` and their `_rolling`; only the seed differs). Test MAE, seeds 0 / 1 / 2: fit once 15.37 / 15.67 / 15.44 (mean 15.49, standard deviation 0.15); fine-tuned 14.64 / 14.82 / 14.72 (mean 14.73, sd 0.09; validation 15.08 / 15.19 / 15.12). Seed 0, the run every comparison above uses, is the luckiest of the three on test. Fine-tuning shrinks the differences between seeds, so differences under about 0.1 between fine-tuned runs of one seed are noise.

**Passes per monthly update.** The fine-tuning above makes 2 passes over the 730-day window before each month. Arsen's study of update budgets (branch `experiments/gat-adaptation-results`, two-month updates) found 4 passes better than 2 (-0.08) and 8 a little better again (-0.04). The same here, on all three seeds from the same fitted weights (`_rolling_e4`, `_rolling_e8`; only `rolling.epochs` differs):

| Passes per update | Test MAE, seeds 0 / 1 / 2 | Mean (sd) | Val MAE, mean | Test spread MAE, mean | The three seeds' forecasts averaged: val / test |
|---|---|---|---|---|---|
| 2 | 14.64 / 14.82 / 14.72 | 14.73 (0.09) | 15.13 | 12.77 | 14.89 / 14.50 |
| 4 | 14.54 / 14.65 / 14.62 | 14.60 (0.06) | 15.10 | 12.70 | 14.86 / 14.36 |
| 8 | 14.52 / 14.59 / 14.59 | 14.57 (0.04) | 15.08 | 12.67 | 14.82 / 14.26 |

Differences pooled over the three seeds (paired bootstrap over calendar weeks): test 4 vs 2 passes -0.12 [-0.14, -0.10], 8 vs 2 -0.16 [-0.21, -0.10], 8 vs 4 -0.04 [-0.07, +0.00]; validation -0.03 [-0.05, -0.01], -0.05 [-0.09, -0.01], -0.02 [-0.05, +0.01]. For the averaged forecasts 8 vs 4 passes is -0.09 [-0.13, -0.05] on test and -0.04 [-0.07, -0.01] on validation.

Result: more passes help and flatten after 4, as in Arsen's study. 8 passes are kept, mainly because the averaged forecast keeps gaining. **The best usable model of the project is the best model fine-tuned with 8 passes: test MAE 14.52 for seed 0, 14.57 ± 0.04 over three seeds, and 14.26 for the three seeds' forecasts averaged.** An 8-pass run takes about 85 minutes with three running at once on a laptop (4 passes: 44 minutes).

## Data

The parquet files live in `gs://cs224w-epgnn-datasets` (GCP project `cs224w-epgnn-2026`), versioned by path:

```
gs://cs224w-epgnn-datasets/<dataset>/<version>/<file>
```

A dataset version is its data file(s) **plus its doc**, `<dataset>.md`: schema, quality findings, caveats, version history. They are stored together and pulled together, so the doc you read always describes the data you have.

The repo never commits the data files. It commits [configs/datasets.json](configs/datasets.json), which says which version of each dataset the code expects and the checksum of each file, and the docs (`datasets/*.md`) so they can be read on GitHub. **A commit pins a manifest; the manifest pins the data.** Old versions are never deleted, so checking out any commit and running `pull` reproduces the data that commit was built on.

Locally the files are flat with the version appended, so `ls datasets/` shows which versions you have:

```
datasets/
├── zone_nodes_hourly_v1.0.parquet   zone_nodes_hourly_v1.0.md
└── zone_edges_hourly_v1.0.parquet   zone_edges_hourly_v1.0.md
```

Code never hardcodes these paths. It asks the manifest, using the version-free name:

```python
from epgnn.paths import dataset_path
nodes = pd.read_parquet(dataset_path("zone_nodes_hourly", "zone_nodes_hourly.parquet"))
# -> datasets/zone_nodes_hourly_v1.0.parquet
```

so bumping a version in the manifest is the only change needed. `dataset_path` raises if the file isn't pulled or isn't part of that dataset.

| Dataset | Version | Contents | Doc |
|---|---|---|---|
| `zone_nodes_hourly` | v1.0 | per (zone, hour): day-ahead price (target), price lags, load forecast, weather (+ lags), net import, JAO Core summaries, `split`; 45 zones, Jan 2016 – Sep 2026 | [datasets/zone_nodes_hourly_v1.0.md](datasets/zone_nodes_hourly_v1.0.md) |
| `zone_edges_hourly` | v1.0 | per (from, to, hour): physical flow + lags, JAO `maxbex` / scheduled flow, `split`; 180 directed interconnectors | [datasets/zone_edges_hourly_v1.0.md](datasets/zone_edges_hourly_v1.0.md) |
| `zone_features_hourly` | v1.4 | per (zone, hour): the rows of `zone_nodes_hourly` plus 70 engineered columns: cutoff-safe weather (`*_asof`), yesterday's price statistics, load-forecast shape, heat stress, each Core zone's exposure to the flow-based constraints (`jao_*`), from v1.1 the day-ahead wind and solar forecasts as shares of the load forecast (`ws_*`; publication time unverified for the same-day columns), from v1.2 the generation capacity that is out as announced by the cutoff (`outage_*`), and from v1.3 the morning weather forecast (`gfs_*`: ten zones in v1.3, all 45 zones in v1.4) | [datasets/zone_features_hourly_v1.4.md](datasets/zone_features_hourly_v1.4.md) |
| `constraints_hourly` | v1.0 | per (constraint, hour): Core flow-based constraints with margins and PTDFs, 6,322 constraints, Jun 2022 – Oct 2026 | [datasets/constraints_hourly_v1.0.md](datasets/constraints_hourly_v1.0.md) |
| `constraint_catalog` | v1.0 | one row per Core constraint | [datasets/constraint_catalog_v1.0.md](datasets/constraint_catalog_v1.0.md) |

The first two are the model's zone-node and zone-edge tables (Sophie-An's build). The other three come from her feature pipeline (`epgnn.pipeline` on branch `skl`). The two constraint tables are pinned at the versions that branch pins. `zone_features_hourly` is at v1.4 here: her v1.0 with every column unchanged, plus twelve wind and solar columns (v1.1, `epgnn/data/windsolar.py`, appended by `scripts/datasets/add_windsolar_to_zone_features.py`) nine generation-outage columns (v1.2, `epgnn/data/outages.py`, appended by `scripts/datasets/add_outages_to_zone_features.py`) and nine morning-weather columns (`epgnn/data/gfs.py`, written by `scripts/datasets/add_gfs_to_zone_features.py`: for ten zones in v1.3, rebuilt for all 45 zones in v1.4); branch `skl` still pins v1.0. The raw tables `entsoe_wind_solar_forecast`, `entsoe_generation_outages` and `morning_weather_gfs` are pinned here too, because those scripts and the tests read them. On this branch only `zone_features_hourly` is read (`tables.engineered`, by the feature sets that start with `own_asof`); the two constraint tables are pinned but unused here. Constraint nodes for the full hetero graph come from `jao_cnec_hourly` (below). The split is defined once in [configs/splits.json](configs/splits.json) (read by `epgnn/splits.py`); tables are kept whole and filtered by date, there are no per-split files.

**Other datasets in the bucket, not pinned.** The sources and intermediate tables stay in `gs://cs224w-epgnn-datasets` but are not pulled by default. Pull one explicitly with `scripts/datasets/datasets.py pull NAME@VERSION` (add `--pin` to put it in the manifest so `dataset_path` and the build scripts can use it); `status` lists them.

| Dataset | Latest | Contents |
|---|---|---|
| `entsoe_prices` | v1.2 | hourly day-ahead prices, 62 areas, Jan 2016 – Oct 2026 |
| `entsoe_load_forecast` | v1.2 | hourly day-ahead load forecast, 68 areas, Jan 2016 – Oct 2026 |
| `entsoe_physical_flows` | v1.2 | hourly cross-border flows, 426 directed pairs, Jan 2016 – Oct 2026 |
| `entsoe_wind_solar_forecast` | v1.0 | hourly day-ahead forecasts of solar, onshore wind and offshore wind, 46 areas (our 45 zones and DE-AT-LU), Jan 2016 – Oct 2026; downloaded from the ENTSO-E API by [scripts/datasets/pull_entsoe_extra.py](scripts/datasets/pull_entsoe_extra.py) and built by [scripts/datasets/build_entsoe_wind_solar_forecast.py](scripts/datasets/build_entsoe_wind_solar_forecast.py). Publication time unverified: due by 18:00 Brussels time on D-1, after our cutoff |
| `entsoe_generation_outages` | v1.0 | hourly generation capacity that is out per bidding zone, **as announced by the cutoff** (10:00 UTC on D-1), split into planned and forced and by technology, 46 areas, Jan 2016 – Oct 2026; built from every version of every ENTSO-E outage record [15.1.A-D] by [scripts/datasets/build_entsoe_generation_outages.py](scripts/datasets/build_entsoe_generation_outages.py) from bulk files fetched with [scripts/datasets/pull_entsoe_files.py](scripts/datasets/pull_entsoe_files.py). Publication times are in the source, so the timing is verified |
| `morning_weather_gfs` | v1.1 | Arsen's build (his scripts on branch `experiments/gat-adaptation-results`, run for every zone): the NOAA GFS forecast of the run that starts at 00:00 UTC on D-1, per zone and hour, for all 45 zones (v1.0: ten zones, DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM), May 2021 – Sep 2026: temperature, wind speed, radiation, and a wind and a solar estimate as fractions of capacity. Its doc is `README.txt` in the bucket folder; only the table and that file are pinned here |
| `weather_hourly` | v1.1 | PECD/ERA5 hourly weather per bidding zone, 45 zones, 2010 – Sep 2026 |
| `jao_cnec_hourly` | v1.0 | JAO physical constraints per hour with RAM, Fmax and PTDF per zone (constraint nodes), May 2015 – Oct 2026; built from Arsen's raw bundle by [scripts/datasets/build_jao_cnec_hourly.py](scripts/datasets/build_jao_cnec_hourly.py) |
| `agg_zones_hourly` | v1.0 | our own join of prices + load + weather per (zone, hour), 44 zones; built by `scripts/datasets/build_agg_zones_hourly.py` (cross-check for `zone_nodes_hourly`) |
| `agg_zone_edges_hourly` | v1.0 | our own flows per (zone_from, zone_to, hour), 174 directed pairs; built by `scripts/datasets/build_agg_zone_edges_hourly.py` (cross-check for `zone_edges_hourly`) |

Each has a doc next to it in the bucket (`<dataset>.md`), pulled with the data; the docs are the reference for schema, cleaning rules, known gaps and how the tables were derived from each other.

### Pulling data

```bash
scripts/datasets/datasets.py pull                  # every dataset at the version the manifest pins
scripts/datasets/datasets.py pull zone_nodes_hourly   # one dataset, pinned version
scripts/datasets/datasets.py pull entsoe_prices@v1.2  # any dataset in the bucket, exact version; manifest untouched
scripts/datasets/datasets.py pull entsoe_prices@v1.2 --pin  # ...and pin it, so dataset_path() can resolve it
scripts/datasets/datasets.py pull --latest         # newest version in the bucket (may be newer than pinned)
scripts/datasets/datasets.py pull --latest --pin   # ...and write those versions into the manifest
scripts/datasets/datasets.py pull --prune          # also delete local copies of other versions
scripts/datasets/datasets.py clean                 # delete datasets/ files not at a pinned version, and staging dirs already pushed (-n to preview)
scripts/datasets/datasets.py status                # local vs manifest vs bucket
```

`pull` never re-downloads a file that is already on disk with the expected size, so it costs nothing to run after every `git pull`: if someone bumped a version in the manifest you get the new file, otherwise it's a no-op. Pass `--verify` to MD5-check local files too (slow, reads every file). Downloads are always MD5-checked.

Only one version of each dataset is pulled at a time. Pulling a different version adds a second local file (`zone_nodes_hourly_v1.1.parquet` next to `_v1.0`). `clean` deletes every local file that isn't at the manifest's pinned version; `pull --prune` does the same for just the dataset being pulled.

### Pushing a new version

When you have a new build of a dataset, for example a rebuilt node table:

```bash
# 1. stage the data file(s) and the doc, with unversioned names
staging/zone_nodes_hourly/
├── zone_nodes_hourly.parquet
└── zone_nodes_hourly.md  # start from datasets/zone_nodes_hourly_v1.0.md; add a version-history row:
                          #   | v1.1 | <what changed> |
# 2. push
scripts/datasets/datasets.py push zone_nodes_hourly v1.1
# 3. commit the manifest and the versioned doc copy that push wrote
git add configs/datasets.json datasets/zone_nodes_hourly_v1.1.md
git commit -m "zone_nodes_hourly v1.1: <what changed>"
git push
```

What `push` does:

1. **Refuses unless `staging/zone_nodes_hourly/zone_nodes_hourly.md` exists and has a history row for the new version.** This is the only thing you write by hand: one line saying what changed. Without it the push stops before uploading anything. For a brand-new dataset it prints a doc template to start from.
2. Rewrites the mechanical header lines of the doc (version, bucket path, local filenames) so they can't go stale.
3. Uploads everything in `staging/zone_nodes_hourly/` to `zone_nodes_hourly/v1.1/`. It won't overwrite a version that already exists (`--force` to override; object versioning on the bucket means even that is recoverable).
4. Updates `configs/datasets.json` with the new version, checksums and sizes.
5. Copies the staged files into `datasets/` under their versioned names, so you don't re-download what you just uploaded. The data file is gitignored; the doc copy (`datasets/zone_nodes_hourly_v1.1.md`) is tracked, so commit it with the manifest. `scripts/datasets/datasets.py clean` then removes `staging/zone_nodes_hourly/`, since its files now match the pinned version; a staging dir that hasn't been pushed is never deleted.
6. Teammates get the new data and doc on their next `git pull && scripts/datasets/datasets.py pull`.

Conventions:

- Files are named after their dataset: `<dataset>.md` for the doc, `<dataset>.parquet` for the main data file (granularity goes in the dataset id, e.g. `weather_hourly`). Names in the bucket, manifest and staging carry no version; `pull` appends it locally (`weather_hourly_v1.1.parquet`). Code goes through `dataset_path`, so bumping a version never changes a line of code.
- Version strings are `vMAJOR.MINOR`. Bump MINOR for fixes to the same source (masking, patching); bump MAJOR for a change in scope or schema (new zones, new columns, different time range).
- The doc is named `<dataset id>.md` and is part of every version: a header (maintained by `push`), a version-history table (maintained by you, cumulative), then schema, quality findings and caveats.
- Pushing needs `roles/storage.objectAdmin` on the bucket; pulling needs `roles/storage.objectViewer`.

### Giving someone access

Bucket owner, once per person:

```bash
gcloud storage buckets add-iam-policy-binding gs://cs224w-epgnn-datasets \
  --member=user:THEIR_EMAIL --role=roles/storage.objectViewer     # or objectAdmin to allow push
```

# Weather, Interconnections, and Energy Prices

A spatio-temporal graph model of European day-ahead electricity markets. Stanford CS224W, Fall 2026, Project 1.

**Task.** Predict the next day's 24 hourly day-ahead prices for European bidding zones using only information available at noon the day before (gate closure). The graph has two node types: **zones** (price, load-forecast and weather history), connected by **interconnector edges** (physical flows), and **transmission constraints** from the JAO flow-based domain, each connected to the zones that load it with the PTDF as edge weight. Hypotheses: H1 the graph beats neighbours-as-features; H2 published constraints improve cross-border spread forecasts; H3 heat stress raises prices and spreads most under stress.

## Current state (6 Nov 2026)

- **Data is in place.** ENTSO-E prices, load forecasts and physical flows (Jan 2016 – Oct 2026), per-zone PECD/ERA5 weather (to Sep 2026) and JAO flow-based constraints (CWE + Core, May 2015 – Oct 2026) are cleaned, documented and versioned in the bucket (see *Data*).
- **Model tables.** `zone_nodes_hourly` and `zone_edges_hourly` are the per-(zone, hour) and per-(border, hour) inputs the model reads; `jao_cnec_hourly` supplies the constraint nodes. All three share the same zone codes (`DE_LU`, `NO_1`, `IT_NORD`, ...) and UTC hours.
- **Split** ([configs/splits.json](configs/splits.json)): pretrain 2016-01-01 – 2022-06-08 (no Core constraints yet), train 2022-06-09 – 2024-03-31, validation 2024-04-01 – 2025-03-31, test 2025-04-01 – 2026-09-30 (two summers). Tables stay whole; loaders filter by date.
- **Decided:** constraint nodes carry RAM and Fmax from the published JAO domain. Zone ids are the weather/JAO codes. Germany before Oct 2018 is the joint DE-AT-LU zone, reported under `DE_LU`.
- **Open:** ENTSO-E wind/solar day-ahead forecasts are in the bucket (`entsoe_wind_solar_forecast` v1.0) but not yet in the model tables, and their publication time is unverified; transfer capacities (NTC) are not pulled yet (weather capacity factors and JAO `maxbex` stand in); whether the detailed JAO domain is published before gate closure is unverified (fallback: use day D-1's constraints); whether to use CWE-era constraints in training or treat 2016-22 as constraint-free pretraining.
- **Code:** the basic structure is in place and runs end to end with one super simple, non-trainable model: weekly persistence (`baseline_persistence`, forecast = same hour last week). It exercises the whole chain (samples, cutoff, masks, metrics, results file) and sets the reference score (test MAE 29.0 EUR/MWh). No trained model exists yet: XGBoost, GATv2 and the hetero model are stubs with fixed interfaces, one per teammate (see *Experiments*).

## Repository layout

```
cs_224w/
├── configs/
│   ├── datasets.json        # which dataset versions the code expects (tracked)
│   ├── splits.json          # the chronological split: pretrain / train / val / test by delivery day
│   └── experiments/         # one YAML per run (baseline_*, zonegat_seed*_fit, zonegat_seed*_finetuned); results/<name>.json is its output
├── epgnn/                   # the package ("electricity price GNN")
│   ├── run.py               # entry point: python -m epgnn.run configs/experiments/<name>.yaml
│   ├── paths.py             # dataset_path(name, file): resolves datasets/<stem>_<version>.<ext>
│   ├── data/                # shared data layer: every model reads through here
│   │   ├── tables.py        #   load the pinned tables, cached
│   │   ├── splits.py        #   the chronological split of configs/splits.json
│   │   ├── features.py      #   named feature sets + the gate-closure rule (what day D may see)
│   │   ├── samples.py       #   (zone, day) samples: 168 h history to the cutoff, day-D inputs, 25 target slots + mask
│   │   ├── scaling.py       #   asinh / residual-vs-last-week target, train-only z-scores
│   │   ├── graph.py         #   zone graph over the interconnectors and its shuffled control
│   │   └── tensors.py       #   arrays and day-major tensors of the torch models (gru_mlp, gat)
│   ├── models/              # one module per model family, same run(cfg, fit_splits, eval_splits) interface
│   │   ├── persistence.py   #   1a   weekly persistence
│   │   ├── xgb.py           #   1b, 2  XGBoost per zone, without and with neighbour features
│   │   ├── gru_mlp.py       #   2.5  GRU + MLP, no graph
│   │   ├── gat.py           #   3    ZoneGAT (GRU + GATv2); the best model is one of its configurations
│   │   └── encoders.py      #        the GRU history encoder of gru_mlp and gat
│   ├── training/            # training of the torch models
│   │   ├── loss.py          #   masked L1 + spread term
│   │   ├── loop.py          #   day batches, fit with early stopping, predict
│   │   └── rolling.py       #   monthly fine-tuning over the eval period (config key rolling of the gat model)
│   └── evaluation/
│       └── metrics.py       #   MAE, RMSE, rel-MAE vs persistence, spread MAE / F1, slices; every run scored the same way
├── tests/                   # pytest: no input from after the cutoff, graph controls, monthly fine-tuning schedule
├── scripts/                 # run by hand; nothing here is model code
│   ├── datasets.py          #   pull / push / status / clean for versioned datasets
│   ├── audit_destroy_future.py  # leak audit: overwrite everything after the cutoff with junk, count changed inputs
│   └── audit_price_fills.py #   where the gap-filled price lags come from (past or future)
├── results/                 # one JSON per run: metrics by split and slice, config, data versions, commit (tracked)
├── runs/                    # predictions and checkpoints per run (gitignored)
├── datasets/                # pulled from GCS: data files AND their docs,
│                            #   e.g. zone_edges_hourly_v1.0.parquet (gitignored), zone_edges_hourly_v1.0.md (tracked)
├── staging/                 # drop files here to push a new dataset version (gitignored)
├── tmp/                     # local scratch (gitignored)
└── lectures/                # course notes and the proposal (gitignored, course material)
```

## Setup

```bash
# Python deps
pip install -e ".[model]"            # pandas, pyarrow, GCS client, torch, torch_geometric, xgboost, pyyaml

# Google Cloud SDK, then log in with the Google account that has bucket access
brew install --cask google-cloud-sdk          # macOS; cloud.google.com/sdk for others
gcloud auth login
gcloud auth application-default login         # credentials for the Python client

# Fetch the data
scripts/datasets.py pull
```

If `pull` fails with a permission error, your account has not been added to the bucket yet; ask Sasha.

## Experiments

The structure is in place; only the non-trainable persistence reference runs today. A run is a config, not a branch. Every YAML in `configs/experiments/` names a model, a feature set and the splits; the checkpoints of the Methods doc are these files:

| Config | Checkpoint | Model | Status |
|---|---|---|---|
| `baseline_persistence` | 1a | price one week earlier | done |
| `baseline_xgb_zone` | 1b | per-zone XGBoost, own features | done: test MAE 21.2, rel 0.73 |
| `baseline_xgb_neighbours` | 2 | + neighbours' features | done: test MAE 21.0, rel 0.73 |
| `baseline_gru_mlp` | 2.5 | GRU + MLP per zone, no graph (the no-edge case of 3) | done: test MAE 20.4, rel 0.70, spread 15.1 |
| `c3_gat_interconnects` (branch `experiments_misc_explorations`) | 3 | GRU + GATv2 on the interconnector graph | done: test MAE 19.9, rel 0.69, spread 15.2 |
| `c3_gat_pe_time` (branch `experiments_misc_explorations`) | 3 + PE | + zone positional encoding (Laplacian, k = 8) and cyclic time features | done: test MAE 20.3, rel 0.70, spread 15.0 |
| `baseline_gat` | 3 + hours | + cross-hour layer: bidirectional GRU over the 25 delivery hours, columns known at the cutoff only | done: test MAE 19.0, rel 0.66, spread 14.4 |
| `baseline_gat_links_shuffled` | control | `baseline_gat` with the links rewired at random (every zone keeps its number of links) | done: test MAE 18.7, rel 0.64, spread 14.3 (val MAE 17.9 vs 17.4 with real links) |
| `baseline_gat_links_off` | control | `baseline_gat` with every zone attending only to itself (same weights, no links) | done: test MAE 18.7, rel 0.64, spread 14.2 (val MAE 17.9) |
| `baseline_gat_edgefeat` (+ `_shuffled`) (branch `experiments_misc_explorations`) | 3 + hours + link features | lagged flows on every link, used inside the GATv2 attention; shuffled control gets random links with a random real link's flows | done: test MAE 18.5, rel 0.64, spread 14.3 (val 17.6); shuffled 18.3, 0.63, 14.5 (val 17.6) |
| `baseline_gat_pair` (+ `_shuffled`) (branch `experiments_misc_explorations`) | 3 + hours + pairwise messages | message computed from both zones and the link's lagged flows, summed over links; same shuffled control | done: test MAE 18.5, rel 0.64, spread 14.0 (val 17.6); shuffled 18.7, 0.64, 14.0 (val 17.9) |

A 14-day history window (336 h) for the GRU was tried twice and stopped early because the validation loss tracked the 7-day window: after 5 epochs without the cross-hour layer (0.3079 vs 0.3082 at epoch 4) and after 14 with it (0.2705 vs 0.2709 by epoch 13). Their configs were removed in the cleanup.

```bash
python -m epgnn.run configs/experiments/baseline_persistence.yaml
# -> results/baseline_persistence.json, runs/baseline_persistence/pred_{val,test}.npy
```

Rules that keep the three model families comparable:

- **Same samples, same score.** `epgnn/data/samples.py` defines the (zone, delivery day) samples per split and the targets; `epgnn/evaluation/metrics.py` scores every run against weekly persistence on exactly those hours. Model code never builds its own test set.
- **Leakage rule lives in one file.** `epgnn/data/features.py` lists which columns day D may see (lags, load forecast, calendar, JAO domain) and which are outcomes. Models ask for a feature set by name.
- **Cutoff.** History windows end at D-1 10:00 UTC (noon CEST); day-D inputs are only the columns allowed by the feature set.
- **Results are files.** `results/<run>.json` records metrics by split and slice, the config, the pinned dataset versions and the commit; report tables are generated from that folder.

Ownership for the milestone: A owns `data/` + `metrics.py` + `models/xgb.py` (checkpoint 1); B `models/encoders.py` + `models/gat.py` + `train.py` (checkpoint 3); C `data/graph.py` constraint part + `models/hetero.py` (checkpoint 4b).

### Link capacity ablation (not a checkpoint)

Moved to branch `experiments_constraints`, with its code, configs and results. It gave the links of `baseline_gat_pair` JAO's maximum bilateral exchange (`maxbex`) of each Core border, for the delivery hour or for 24 hours earlier. The capacity values added nothing: a control with the capacities of random days gained as much (Core test MAE 20.13, against 20.16 with the capacity of the delivery hour, 20.05 with that of the day before and 20.50 without any).

### Run names

On 7 Dec 2026 the runs on `main` were renamed by their role. Each result file keeps its old name in `renamed_from`; the pages, the `experiments_*` branches and the bucket backup `model_runs` use the old names.

| Name on `main` | Old name |
|---|---|
| `baseline_persistence` | `c1_persistence` |
| `baseline_xgb_zone` | `c1_xgb_zone` |
| `baseline_xgb_neighbours` | `c2_xgb_neighbours` |
| `baseline_gru_mlp` | `c25_gru_mlp` |
| `baseline_gat` | `c3_gat_hourmix` |
| `baseline_gat_links_off` | `c3_gat_hourmix_self` |
| `baseline_gat_links_shuffled` | `c3_gat_hourmix_shuffled` |
| `zonegat_seed0_fit` | `c3_gat_hourmix_feat_jao24_ws24_gfs45` |
| `zonegat_seed1_fit` | `c3_gat_hourmix_feat_jao24_ws24_gfs45_seed1` |
| `zonegat_seed2_fit` | `c3_gat_hourmix_feat_jao24_ws24_gfs45_seed2` |
| `zonegat_seed0_finetuned` | `c3_gat_hourmix_feat_jao24_ws24_gfs45_rolling_e8` |
| `zonegat_seed1_finetuned` | `c3_gat_hourmix_feat_jao24_ws24_gfs45_seed1_rolling_e8` |
| `zonegat_seed2_finetuned` | `c3_gat_hourmix_feat_jao24_ws24_gfs45_seed2_rolling_e8` |

### Engineered features and constraint exposure (not a checkpoint)

Moved to branch `experiments_misc_explorations`, with its configs and results; the comparison is on the page "Cross-hour GAT on engineered features". Starting from the cross-hour GAT `baseline_gat` (test MAE 19.00), each run added one group of inputs: weather known at the cutoff instead of the 24-hour lag (18.80), Sophie-An's 14 engineered columns from `zone_features_hourly` (18.71), and the six constraint summaries of D-1 (17.80, the then-best model `jao24`). The summaries were the one clear gain fit once (-0.91 [-1.17, -0.66]); every input of the best model descends from this line.

**25-hour day.** On the day of the autumn clock change the 24-hour-lag columns of `zone_features_hourly` read day D's own first hour in their last slot, and `price_d1_*` include that price on every slot of the day. `samples.day_inputs` replaces those values (`features.LAG24_COLUMNS`, `features.PRICE_D1`), so no model sees them; code that reads the table directly should apply the same rule.

### Attention heads and per-zone output heads (not a checkpoint)

Moved to branch `experiments_architecture`, with the per-zone head code and the configs and results. On the earlier best model `baseline_gat_feat_jao24` (test MAE 17.80, 4 attention heads, one output head shared by all zones), 1 or 8 attention heads were about 0.27 worse on test and 0.75 worse on the Core zones. An output head per zone was no better: its last layer per zone +0.36 on test, the whole head per zone +0.13, with a spread error 0.40 worse, as it overfits. A second seed of the same model scored 17.71, within 0.1 of seed 0. Four heads and one shared head stayed.

### The Tschora et al. 2023 benchmark: their zones, years and retraining (not a checkpoint)

Moved to branch `experiments_tschora`, with its configs and results; the retraining code, `epgnn/recalibrate.py`, is on that branch too. The runs put our model on the zones, years and retraining protocol of the closest published work: Tschora, Pierre, Plantevit and Robardet, "Forecasting Electricity Prices: an Optimize then Predict-based approach" (IDA 2023), a graph network on 35 European zones with a test MAE of 10.14 to 10.23 EUR/MWh on 2020-2021, each 30-day block forecast by a model rebuilt on the 1,440 days before it (read from their code, github.com/Leonardbcm/OPALE). Our engineered-features model `baseline_gat_feat_e50`, with no setting searched on their data, scored **9.82** on their 33 target zones (weekly persistence: 16.23). With the links off it scored 9.97 (+0.15 [+0.03, +0.28], paired bootstrap over calendar weeks), and on all 45 zones 9.77. Read it as on par with their graph network, not a win: one seed, and the inputs differ in both directions (they feed next-day renewable and generation forecasts and transfer capacities, we feed a week of history and weather known at the cutoff).

### Monthly fine-tuning (not a checkpoint)

How the best model is kept current: it is kept and trained a little further every month, instead of being rebuilt. This is the method of `rolling` in `epgnn/models/gat_scope.py` on branch `skl` (Sophie-An's); `epgnn/training/rolling.py` implements it here, and a config switches it on with `rolling:`.

- **The roll.** Validation and test are forecast one calendar month at a time, 30 months in all. Before each month but the first, the same weights are trained further on the 730 days that end the day before the month, at a learning rate of 0.0001, with one Adam optimiser kept across months: 2 passes over that window in Sophie-An's settings, 8 in the best model (see its subsection). There is no early stopping and no held-out data inside the roll; the inputs keep the scaling of the initial fit.
- **The start.** `init_from: <run>` loads that run's saved weights instead of fitting again, and the run checks that the loaded model reproduces that run's forecasts. The forecasts of the model before any update are saved as `runs/<name>/pred_<split>_static.npy`.

```bash
python -m epgnn.run configs/experiments/zonegat_seed0_finetuned.yaml   # needs runs/zonegat_seed0_fit/model.pt
```

The comparison with fitting once and with rebuilding the model every 30 days (Tschora et al.'s protocol, branch `experiments_tschora`) is on the page "Fit once, rebuilt or fine-tuned".

### Constraint forms: on the links, as nodes, as folded links (not a checkpoint)

Moved to branch `experiments_constraints`, with their code (`epgnn/data/constraints.py` and the `constraints:` option of `epgnn/models/gat.py`), the constraint tables, configs and results. `main` keeps only what the best model uses: the six per-zone summaries of the constraints of D-1 (`jao_*_lag24` in `zone_features_hourly`). On that branch, seven other ways to give `baseline_gat_feat_e50` the Core flow-based constraints of the day before (`constraints_hourly`): numbers on the links between Core zones, every constraint as a node, or links folded through the constraints. Fit once they lowered the test MAE by 0.45 to 0.83, against 0.91 for the six summaries. Fine-tuned every month, the nine runs spanned 16.76 to 16.94 and none was separable from the summaries (16.82). The one gain that survived fine-tuning was on the spreads across the 21 links between Core zones, where constraint nodes and folded links in the attention or the message were 0.16 to 0.20 below no constraints. Constraint nodes in a heterogeneous graph, tried earlier as checkpoint 4b (2026-11-25), scored 20.6 on test, worse than checkpoint 3.

### Wind and solar forecasts as inputs (not a checkpoint)

The model's only input about the delivery day itself is the load forecast. These runs add ENTSO-E's day-ahead forecasts of wind and solar generation (item 14.1.D). The raw table is `entsoe_wind_solar_forecast` v1.0, downloaded through the API. Six zone features are computed from it and stored in `zone_features_hourly` v1.1; the download, build and feature code and their tests are on branch `experiments_windsolar`: solar and wind as shares of the load forecast, the load left after both relative to the zone's normal load, the change of the renewable share on last week, and the renewable share of the neighbours and of all zones together. Two 0/1 columns say whether solar and wind have a value.

Each feature exists in two versions, and the difference is the point of this subsection:

- **`ws_lag24` (safe).** The forecast of the same hour one day earlier. It was due on the evening of D-2, so it is known at the cutoff.
- **`ws_day` (not usable at our cutoff for most zones).** The forecast of the delivery hour itself. ENTSO-E only requires it by 18:00 Brussels time on D-1, and the raw table has no publication times. A live check on 6 Dec 2026 (polling the API every 30 minutes for the forecast of the next day) found it published for **10 of 45 zones by 10:00 UTC**, the cutoff, and for 11 by 11:00 UTC, when the day-ahead auction closes; 33 more zones followed between 12:00 and 17:30 UTC, after the auction results were out (AT, CZ, GR, HU, IE_SEM and NO_1 to NO_5 were the early ones). One day, a Sunday. So the `ws_day` runs measure what tomorrow's wind and solar are worth, not what a forecast made at the cutoff can use.

```bash
scripts/datasets.py pull                                                       # zone_features_hourly v1.1 is pinned on this branch
python -m epgnn.run configs/experiments/baseline_gat_feat_jao24_ws24.yaml             # fit once, 50 epochs; on branch experiments_bestmodel_ablations
python -m epgnn.run configs/experiments/baseline_gat_feat_jao24_ws24_rolling.yaml     # fine-tuned every month; needs the fit's model.pt; on branch experiments_bestmodel_ablations
```

Fit once (seed 0, 50 epochs, `patience: 50`):

| Config (`baseline_gat_feat_...`) | Inputs | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|
| `e50` (branch `experiments_misc_explorations`) | no constraints, no wind and solar | 17.40 | 18.71 | 20.82 | 14.23 |
| `jao24` (branch `experiments_misc_explorations`) | the then-best model: six constraint summaries | 17.10 | 17.80 | 19.30 | 14.19 |
| `ws24` (branch `experiments_windsolar`) | `e50` + the forecast of the same hour one day earlier | 16.99 | 17.50 | 19.02 | 14.10 |
| `jao24_ws24` (branch `experiments_bestmodel_ablations`) | `jao24` + the forecast of the same hour one day earlier | 17.10 | 17.31 | 18.62 | 14.11 |
| `ws` (branch `experiments_windsolar`) | `e50` + the forecast of the delivery hour | 14.55 | 16.30 | 17.56 | 13.15 |
| `jao24_ws` (branch `experiments_windsolar`) | `jao24` + the forecast of the delivery hour | 14.53 | **15.37** | 16.04 | 12.98 |
| `cnode_ws` (branch `experiments_constraints`) | constraint nodes (`cnode`) + the forecast of the delivery hour | 14.52 | 16.47 | 17.98 | 13.45 |

Fine-tuned every month (`<name>_rolling`, as in the subsection on monthly fine-tuning):

| Config (`baseline_gat_feat_...`) | Inputs | Val MAE | Test MAE | Test MAE, Core | Test spread MAE |
|---|---|---|---|---|---|
| `rolling` (branch `experiments_misc_explorations`) | `e50` fine-tuned | 17.14 | 16.92 | 18.02 | 13.56 |
| `jao24_rolling` (branch `experiments_misc_explorations`) | `jao24` fine-tuned | 17.04 | 16.82 | 17.88 | 13.57 |
| `ws24_rolling` (branch `experiments_windsolar`) | `ws24` fine-tuned | 16.92 | 16.64 | 17.59 | 13.50 |
| `jao24_ws24_rolling` (branch `experiments_bestmodel_ablations`) | `jao24_ws24` fine-tuned | 16.94 | 16.65 | 17.65 | 13.55 |
| `ws_rolling` (branch `experiments_windsolar`) | `ws` fine-tuned | 14.31 | 14.25 | 14.57 | 12.33 |
| `jao24_ws_rolling` (branch `experiments_windsolar`) | `jao24_ws` fine-tuned | 14.30 | 14.15 | 14.54 | 12.34 |
| `cnode_ws_rolling` (branch `experiments_constraints`) | `cnode_ws` fine-tuned | 14.29 | **14.12** | 14.41 | 12.33 |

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

Moved to branch `experiments_outages`, with its code, data, configs and results. Nine zone inputs from the generation capacity that is out, as announced by the cutoff (every version of every ENTSO-E outage record, `entsoe_generation_outages` v1.0). Fit once they helped only the model without constraint inputs (test MAE -0.58) and made the models with them worse (+0.15 to +0.17); fine-tuned every month, none of the four settings differed from the same model without outages (-0.04 to -0.01, every interval including zero). The `outage_*` columns stay in `zone_features_hourly` v1.4, but no model on `main` reads them.

### Morning weather forecast as inputs (not a checkpoint)

The wind and solar forecasts of the delivery hour are worth about 2.4 to 2.7 EUR/MWh (two subsections up), but most zones publish them after the cutoff. These runs use a forecast with clean timing: the NOAA GFS weather run that starts at 00:00 UTC on D-1 and is published about six hours before the cutoff. The raw table is `morning_weather_gfs`: v1.0 is Arsen's build for ten zones (branch `experiments/gat-adaptation-results`), v1.1 his scripts run for all 45 zones. The code on branch `experiments_windsolar` (`epgnn/data/gfs.py` there) turns it into nine columns per zone and hour (`gfs_*`): the forecast temperature, wind and solar as fractions of capacity, and megawatt versions of them, scaled by a fleet size that is estimated from ENTSO-E's published forecasts of at least two days earlier. They are stored in `zone_features_hourly` v1.3 (ten zones) and v1.4 (all 45). A check on that branch compares the timing with the upload times in NOAA's public archive: of the 1,978 runs behind the table, 1,976 were uploaded before the cutoff (median 3.8 hours after the run starts), and the two late ones are in the training period.

```bash
scripts/datasets.py pull                                                        # zone_features_hourly v1.4 holds the gfs_* columns
python -m epgnn.run configs/experiments/baseline_gat_feat_jao24_gfs45.yaml             # fit once, 50 epochs; on branch experiments_bestmodel_ablations
python -m epgnn.run configs/experiments/baseline_gat_feat_jao24_gfs45_rolling.yaml     # fine-tuned every month; needs the fit's model.pt; on branch experiments_bestmodel_ablations
```

The three ten-zone runs (`gfs`, `jao24_gfs`, `jao24_gfs_rolling`) read `zone_features_hourly` v1.3, which `main` does not pin; their configs and results are on branch `experiments_gfs10`. Two differences are given for each run: to the best model trained the same way (`jao24`, test 17.80, for a run fit once; `jao24_rolling`, 16.82, for a fine-tuned run), and to the same model without the morning weather, which is the effect of the weather alone. Fit once (seed 0, 50 epochs); differences in test MAE with a 95% interval from a paired bootstrap over calendar weeks, negative is better:

| Config (`baseline_gat_feat_...`) | Inputs | Zones with their own weather | Val MAE | Test MAE | Test MAE, Core | Test spread MAE | Test difference to the best model trained the same way | Test difference to the same model without the morning weather |
|---|---|---|---|---|---|---|---|---|
| `gfs` (branch `experiments_gfs10`) | `e50` (no constraints) + morning weather | 10 | 15.87 | 16.40 | 17.36 | 13.51 | -1.40 [-1.61, -1.20] | -2.31 [-2.68, -1.94] |
| `jao24_gfs` (branch `experiments_gfs10`) | `jao24` (the best model) + morning weather | 10 | 15.75 | 16.63 | 17.59 | 13.79 | -1.17 [-1.36, -0.97] | -1.17 [-1.36, -0.97] |
| `gfs45` (branch `experiments_bestmodel_ablations`) | `e50` + morning weather | 45 | 15.39 | 15.75 | 16.83 | 13.37 | -2.05 [-2.35, -1.78] | -2.96 [-3.36, -2.57] |
| `jao24_gfs45` (branch `experiments_bestmodel_ablations`) | `jao24` + morning weather | 45 | 15.45 | 16.29 | 17.87 | 13.61 | -1.51 [-1.88, -1.11] | -1.51 [-1.88, -1.11] |
| `jao24_ws24_gfs45` | `jao24_ws24` (+ the wind and solar forecast of one day earlier) + morning weather | 45 | 15.29 | 15.37 | 16.34 | 13.27 | -2.43 [-2.74, -2.12] | -1.93 [-2.22, -1.66] |

Fine-tuned every month (the ten-zone `gfs` was not fine-tuned):

| Config (`baseline_gat_feat_...`) | Inputs | Zones with their own weather | Val MAE | Test MAE | Test MAE, Core | Test spread MAE | Test difference to the best model trained the same way | Test difference to the same model without the morning weather |
|---|---|---|---|---|---|---|---|---|
| `jao24_gfs_rolling` (branch `experiments_gfs10`) | `jao24_gfs` fine-tuned | 10 | 15.64 | 15.58 | 16.10 | 13.09 | -1.24 [-1.42, -1.05] | -1.24 [-1.42, -1.05] |
| `gfs45_rolling` (branch `experiments_bestmodel_ablations`) | `gfs45` fine-tuned | 45 | 15.16 | 14.97 | 15.65 | 12.80 | -1.85 [-2.08, -1.62] | -1.95 [-2.19, -1.72] |
| `jao24_gfs45_rolling` (branch `experiments_bestmodel_ablations`) | `jao24_gfs45` fine-tuned | 45 | 15.20 | 14.89 | 15.51 | 12.80 | -1.93 [-2.16, -1.69] | -1.93 [-2.16, -1.69] |
| `jao24_ws24_gfs45_rolling` (branch `experiments_finetune_passes`) | `jao24_ws24_gfs45` fine-tuned | 45 | 15.08 | 14.64 | 15.40 | 12.75 | -2.18 [-2.42, -1.94] | -2.00 [-2.25, -1.76] |

Result: the largest gain from any input so far, and the first that does not fade when the model is fine-tuned.

- **Best model + morning weather for all 45 zones: 17.80 to 16.29 fit once, 16.82 to 14.89 fine-tuned.** The fine-tuned gain is 1.93 (1.69 to 2.16), and the spread error falls from 13.57 to 12.80. Constraint inputs and outages lost their gain under fine-tuning; this one does not.
- **Ten zones to 45.** Fine-tuned, the ten-zone weather gains 1.24 and the 45-zone weather 1.93. With ten zones the gain is 3.19 in those ten, 1.42 in the zones linked to them and 0.07 in the zones with no link to them; with 45 zones it is 3.53, 2.32 and 0.79.
- **Against the ceiling.** ENTSO-E's forecast of the delivery hour, which is not known at the cutoff for most zones, gives 14.15 fine-tuned. The morning weather reaches 72% of that gain; 0.74 is left.
- **It is a gain in seeing supply.** Fine-tuned, the error falls by 6% in hours where ENTSO-E's wind and solar forecast is under 10% of load and by 21% where it is over 75%. Hours with a price of 30 EUR/MWh or less are 20% of the test period and carry 55% of the gain. At night (00:00 to 05:00) almost nothing changes (-0.17).
- **Constraints on top of the weather.** With the 45-zone weather the model without constraint inputs scores 15.75 fit once and 14.97 fine-tuned, against 16.29 and 14.89 with the six summaries (differences +0.54 [+0.32, +0.78] and -0.08 [-0.15, -0.01]). Fine-tuned, the summaries are worth about 0.1 with or without weather.
- **The wind and solar forecast of one day earlier, on top of the morning weather:** 14.64 fine-tuned against 14.89 without it (-0.25 [-0.34, -0.17]); fit once 15.37 against 16.29 (-0.92 [-1.18, -0.67]).
- **How far to trust it.** One seed per run, and no run with the weather of a shuffled day as a control. The weather-based estimates are generic (one turbine curve and six points per zone): their wind share follows ENTSO-E's forecast of the delivery hour with a median correlation of 0.70 by zone, the solar share with 0.96. The publication check uses upload times of NOAA's archive, not of the copy the table was built from.

### Structure variants (not a checkpoint)

Moved to branch `experiments_architecture`, with their code (config keys `post_mixer`, `global_node`, `pe_signs` of `epgnn/models/gat.py`) and tests. Four changes to the network of the best model, ZoneGAT (then named `c3_gat_hourmix_feat_jao24_ws24_gfs45`), each fit once and fine-tuned with 2 passes per update (seed 0): a second cross-hour layer after the graph blocks (`mix2`), a third graph block (`l3`), a market-wide node in every block (`vnode`), and the zone's position as 8 Laplacian eigenvectors with fixed signs (`pe8`). None beat the best model once fine-tuned: all were within 0.07 of its 14.64 on test, with every interval including zero. The market-wide node lowered the spread error (-0.11 [-0.16, -0.07] fine-tuned); the fixed-sign position hurt the model fit once (+0.44 on test). The best model stays as it is.

### The best model: seeds and passes per update (not a checkpoint)

The final form of the best model, ZoneGAT (formerly `c3_gat_hourmix_feat_jao24_ws24_gfs45`): three seeds, each fit once (`zonegat_seed*_fit`) and then fine-tuned every month with 8 passes per update (`zonegat_seed*_finetuned`).

```bash
python -m epgnn.run configs/experiments/zonegat_seed0_fit.yaml              # fit once, 50 epochs, seed 0 (_seed1, _seed2: the other seeds)
python -m epgnn.run configs/experiments/zonegat_seed0_finetuned.yaml    # fine-tuned every month, 8 passes per update; needs the fit's model.pt
```

**Seeds.** Only the seed differs. Test MAE, seeds 0 / 1 / 2: fit once 15.37 / 15.67 / 15.44 (mean 15.49, standard deviation 0.15); fine-tuned with 8 passes 14.52 / 14.59 / 14.59 (mean 14.57, sd 0.04; validation 15.04 / 15.12 / 15.08). Fine-tuning shrinks the differences between seeds, so differences under about 0.1 between fine-tuned runs of one seed are noise.

**Passes per monthly update.** The fine-tuning first made 2 passes over the 730-day window before each month. Arsen's study of update budgets (branch `experiments/gat-adaptation-results`, two-month updates) found 4 passes better than 2 (-0.08) and 8 a little better again (-0.04). The same here, on all three seeds from the same fitted weights (only `rolling.epochs` differs). The 2- and 4-pass runs (`_rolling`, `_rolling_e4`) are on branch `experiments_finetune_passes`.

| Passes per update | Test MAE, seeds 0 / 1 / 2 | Mean (sd) | Val MAE, mean | Test spread MAE, mean | The three seeds' forecasts averaged: val / test |
|---|---|---|---|---|---|
| 2 (branch `experiments_finetune_passes`) | 14.64 / 14.82 / 14.72 | 14.73 (0.09) | 15.13 | 12.77 | 14.89 / 14.50 |
| 4 (branch `experiments_finetune_passes`) | 14.54 / 14.65 / 14.62 | 14.60 (0.06) | 15.10 | 12.70 | 14.86 / 14.36 |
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
├── zone_features_hourly_v1.4.parquet   zone_features_hourly_v1.4.md
└── zone_edges_hourly_v1.0.parquet      zone_edges_hourly_v1.0.md
```

Code never hardcodes these paths. It asks the manifest, using the version-free name:

```python
from epgnn.paths import dataset_path
zones = pd.read_parquet(dataset_path("zone_features_hourly", "zone_features_hourly.parquet"))
# -> datasets/zone_features_hourly_v1.4.parquet
```

so bumping a version in the manifest is the only change needed. `dataset_path` raises if the file isn't pulled or isn't part of that dataset.

| Dataset | Version | Contents | Doc |
|---|---|---|---|
| `zone_edges_hourly` | v1.0 | per (from, to, hour): physical flow + lags, JAO `maxbex` / scheduled flow, `split`; 180 directed interconnectors | [datasets/zone_edges_hourly_v1.0.md](datasets/zone_edges_hourly_v1.0.md) |
| `zone_features_hourly` | v1.4 | per (zone, hour): the 27 columns of `zone_nodes_hourly` (unchanged, same rows) plus 70 engineered columns: cutoff-safe weather (`*_asof`), yesterday's price statistics, load-forecast shape, heat stress, each Core zone's exposure to the flow-based constraints (`jao_*`), from v1.1 the day-ahead wind and solar forecasts as shares of the load forecast (`ws_*`; publication time unverified for the same-day columns), from v1.2 the generation capacity that is out as announced by the cutoff (`outage_*`), and from v1.3 the morning weather forecast (`gfs_*`: ten zones in v1.3, all 45 zones in v1.4) | [datasets/zone_features_hourly_v1.4.md](datasets/zone_features_hourly_v1.4.md) |

`zone_edges_hourly` is Sophie-An's zone-edge table and `zone_features_hourly` comes from her feature pipeline (`epgnn.pipeline` on branch `skl`). `zone_features_hourly` is at v1.4 here: her v1.0 with every column unchanged, plus twelve wind and solar columns (v1.1), nine generation-outage columns (v1.2) and nine morning-weather columns (ten zones in v1.3, all 45 in v1.4); branch `skl` still pins v1.0. The code that computed those columns, with the raw tables it reads, is on branch `experiments_windsolar` (wind, solar and weather) and branch `experiments_outages` (outages): `main` reads the stored columns and pins only `zone_features_hourly` and `zone_edges_hourly`. The models read every zone column from `zone_features_hourly` (`epgnn/data/tables.py`: the 27 base columns of `zone_nodes_hourly` through `nodes()`, the others through `engineered()`) and the interconnector list from `zone_edges_hourly`. The constraint tables of her pipeline (`constraints_hourly`, `constraint_catalog`) are pinned on branch `experiments_constraints`, which reads them. The split is defined once in [configs/splits.json](configs/splits.json) (read by `epgnn/data/splits.py`); tables are kept whole and filtered by date, there are no per-split files.

**Other datasets in the bucket, not pinned.** The sources and intermediate tables stay in `gs://cs224w-epgnn-datasets` but are not pulled by default. Pull one explicitly with `scripts/datasets.py pull NAME@VERSION` (add `--pin` to put it in the manifest so `dataset_path` and the build scripts can use it); `status` lists them.

| Dataset | Latest | Contents |
|---|---|---|
| `entsoe_prices` | v1.2 | hourly day-ahead prices, 62 areas, Jan 2016 – Oct 2026 |
| `entsoe_load_forecast` | v1.2 | hourly day-ahead load forecast, 68 areas, Jan 2016 – Oct 2026 |
| `entsoe_physical_flows` | v1.2 | hourly cross-border flows, 426 directed pairs, Jan 2016 – Oct 2026 |
| `entsoe_wind_solar_forecast` | v1.0 | hourly day-ahead forecasts of solar, onshore wind and offshore wind, 46 areas (our 45 zones and DE-AT-LU), Jan 2016 – Oct 2026; downloaded from the ENTSO-E API; the download and build scripts and the pin are on branch `experiments_windsolar`. Publication time unverified: due by 18:00 Brussels time on D-1, after our cutoff |
| `entsoe_generation_outages` | v1.0 | hourly generation capacity that is out per bidding zone, **as announced by the cutoff** (10:00 UTC on D-1), split into planned and forced and by technology, 46 areas, Jan 2016 – Oct 2026; built from every version of every ENTSO-E outage record [15.1.A-D]; the build scripts and the pin are on branch `experiments_outages`. Publication times are in the source, so the timing is verified |
| `morning_weather_gfs` | v1.1 | Arsen's build (his scripts on branch `experiments/gat-adaptation-results`, run for every zone): the NOAA GFS forecast of the run that starts at 00:00 UTC on D-1, per zone and hour, for all 45 zones (v1.0: ten zones, DE_LU, FR, ES, NL, PL, DK_1, EE, LV, LT, IE_SEM), May 2021 – Sep 2026: temperature, wind speed, radiation, and a wind and a solar estimate as fractions of capacity. Its doc is `README.txt` in the bucket folder; the pin is on branch `experiments_windsolar` |
| `zone_nodes_hourly` | v1.0 | Sophie-An's base zone table, per (zone, hour): day-ahead price (target), price lags, load forecast, weather (+ lags), net import, JAO Core summaries, `split`; 45 zones, Jan 2016 – Sep 2026. Its 27 columns are part of `zone_features_hourly`, unchanged and in the same rows, so the code reads them from there; their description is merged into [datasets/zone_features_hourly_v1.4.md](datasets/zone_features_hourly_v1.4.md) (the original doc stays in the bucket) |
| `weather_hourly` | v1.1 | PECD/ERA5 hourly weather per bidding zone, 45 zones, 2010 – Sep 2026 |
| `constraints_hourly` | v1.0 | per (constraint, hour): Core flow-based constraints with margins and PTDFs, 6,322 constraints, Jun 2022 – Oct 2026; from Sophie-An's pipeline, pinned on branch `experiments_constraints` |
| `constraint_catalog` | v1.0 | one row per Core constraint; from the same pipeline, pinned on branch `experiments_constraints` |
| `jao_cnec_hourly` | v1.0 | JAO physical constraints per hour with RAM, Fmax and PTDF per zone (constraint nodes), May 2015 – Oct 2026; built from Arsen's raw bundle (the build script is on branch `experiments_constraints`) |
| `agg_zones_hourly` | v1.0 | our own join of prices + load + weather per (zone, hour), 44 zones; built by our own scripts, removed from `main` (they are in git history, e.g. tag `pre-cleanup`) (cross-check for `zone_nodes_hourly`) |
| `agg_zone_edges_hourly` | v1.0 | our own flows per (zone_from, zone_to, hour), 174 directed pairs; built by our own scripts, removed from `main` (they are in git history, e.g. tag `pre-cleanup`) (cross-check for `zone_edges_hourly`) |

Each has a doc next to it in the bucket (`<dataset>.md`), pulled with the data; the docs are the reference for schema, cleaning rules, known gaps and how the tables were derived from each other.

### Pulling data

```bash
scripts/datasets.py pull                  # every dataset at the version the manifest pins
scripts/datasets.py pull zone_edges_hourly   # one dataset, pinned version
scripts/datasets.py pull entsoe_prices@v1.2  # any dataset in the bucket, exact version; manifest untouched
scripts/datasets.py pull entsoe_prices@v1.2 --pin  # ...and pin it, so dataset_path() can resolve it
scripts/datasets.py pull --latest         # newest version in the bucket (may be newer than pinned)
scripts/datasets.py pull --latest --pin   # ...and write those versions into the manifest
scripts/datasets.py pull --prune          # also delete local copies of other versions
scripts/datasets.py clean                 # delete datasets/ files not at a pinned version, and staging dirs already pushed (-n to preview)
scripts/datasets.py status                # local vs manifest vs bucket
```

`pull` never re-downloads a file that is already on disk with the expected size, so it costs nothing to run after every `git pull`: if someone bumped a version in the manifest you get the new file, otherwise it's a no-op. Pass `--verify` to MD5-check local files too (slow, reads every file). Downloads are always MD5-checked.

Only one version of each dataset is pulled at a time. Pulling a different version adds a second local file (`zone_edges_hourly_v1.1.parquet` next to `_v1.0`). `clean` deletes every local file that isn't at the manifest's pinned version; `pull --prune` does the same for just the dataset being pulled.

### Pushing a new version

When you have a new build of a dataset, for example a rebuilt edge table:

```bash
# 1. stage the data file(s) and the doc, with unversioned names
staging/zone_edges_hourly/
├── zone_edges_hourly.parquet
└── zone_edges_hourly.md  # start from datasets/zone_edges_hourly_v1.0.md; add a version-history row:
                          #   | v1.1 | <what changed> |
# 2. push
scripts/datasets.py push zone_edges_hourly v1.1
# 3. commit the manifest and the versioned doc copy that push wrote
git add configs/datasets.json datasets/zone_edges_hourly_v1.1.md
git commit -m "zone_edges_hourly v1.1: <what changed>"
git push
```

What `push` does:

1. **Refuses unless `staging/zone_edges_hourly/zone_edges_hourly.md` exists and has a history row for the new version.** This is the only thing you write by hand: one line saying what changed. Without it the push stops before uploading anything. For a brand-new dataset it prints a doc template to start from.
2. Rewrites the mechanical header lines of the doc (version, bucket path, local filenames) so they can't go stale.
3. Uploads everything in `staging/zone_edges_hourly/` to `zone_edges_hourly/v1.1/`. It won't overwrite a version that already exists (`--force` to override; object versioning on the bucket means even that is recoverable).
4. Updates `configs/datasets.json` with the new version, checksums and sizes.
5. Copies the staged files into `datasets/` under their versioned names, so you don't re-download what you just uploaded. The data file is gitignored; the doc copy (`datasets/zone_edges_hourly_v1.1.md`) is tracked, so commit it with the manifest. `scripts/datasets.py clean` then removes `staging/zone_edges_hourly/`, since its files now match the pinned version; a staging dir that hasn't been pushed is never deleted.
6. Teammates get the new data and doc on their next `git pull && scripts/datasets.py pull`.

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

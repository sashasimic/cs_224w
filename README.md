# Weather, Interconnections, and Energy Prices

A graph neural network for European day-ahead electricity prices. Stanford CS224W, Fall 2026.

## The project in short

**Task.** At 10:00 UTC on day D-1, before the day-ahead auction closes at noon, forecast the 24 hourly prices of day D for 45 European bidding zones. Every input must be known at that cutoff.

**Graph.** One node per bidding zone, and one edge per physical interconnector: 180 directed links. Each node carries the zone's last week of history and its inputs for every hour of day D (see [Inputs](#inputs)).

**Best model: ZoneGAT** ([epgnn/models/gat.py](epgnn/models/gat.py), config [zonegat_seed0_fit.yaml](configs/experiments/zonegat_seed0_fit.yaml)). It is built in three stages:

- **1. Pre-processing: node features.** A GRU reads each zone's last 168 hours. Joined with that hour's inputs for day D, this gives every zone a node embedding for every delivery hour. A bidirectional GRU then runs across the 25 delivery-hour slots of day D (25 so that the day of the autumn clock change fits), so each hour also sees the rest of the day.
- **2. Message passing.** Two GATv2 layers, with 4 heads, pass messages over the interconnectors, on one graph per delivery hour. A batch of days is one large graph made of all its hour snapshots, as in PyG's graph mini-batching.
- **3. Post-processing.** An MLP predicts each node's price as a change from the same hour last week (in asinh units, which squeeze price spikes and keep negative prices).
- **Loss.** Masked L1 plus a term on the price differences between linked zones (the spreads), with weight 0.5.
- **Training.** Adam at a learning rate of 1e-3, batches of 16 days, hidden size 64, dropout 0.1, 50 epochs, keeping the weights of the best validation epoch. The model is fit once on 2016-01-01 to 2024-03-31. Then, over validation and test, it is trained a little further before each calendar month (fine-tuned) on the 730 days before it: 8 passes at a learning rate of 1e-4.

**Split** ([configs/splits.json](configs/splits.json)), by delivery day: pretrain 2016-01-01 – 2022-06-08, train 2022-06-09 – 2024-03-31, validation 2024-04-01 – 2025-03-31, test 2025-04-01 – 2026-09-30.

### Inputs

Every input is known at the cutoff. The list is in [epgnn/data/features.py](epgnn/data/features.py), and the tests in `tests/` check the cutoff rule.

**History** (the GRU of stage 1): the last 168 hours up to the cutoff of 8 columns: the price 24 and 168 hours earlier, the load forecast, the net import, the temperature and its anomaly, and the wind and solar capacity factors.

**Inputs for each hour of day D** (ZoneGAT reads 50; the baselines read the 11 "own" columns marked ○):

| Group | Columns | What they are |
|---|---|---|
| Prices | 10 | the price one day ○ and one week ○ earlier, the change on last week, yesterday's mean, minimum, maximum and standard deviation, the Europe-wide average price and the zone's gap to it, the neighbours' average price |
| Load forecast | 5 | the day-ahead load forecast for the hour ○, last week's, the change on last week, the hourly ramp, the hour's level within the day |
| Weather already observed | 5 | temperature, temperature anomaly, wind and solar: the last observation before the cutoff (24 or 48 hours back); heat stress. The baselines use the same weather 24 hours back ○, which for the afternoon hours is observed after the cutoff |
| Transmission constraints (JAO, Core zones) | 7 | exposure to the previous day's flow-based constraints: how many constraints the zone loads, their smallest remaining margin and how scarce the margins are (each with and without the minimum-margin rule), and how often that rule lifted them; a flag for the zones that have this data |
| Wind and solar forecast (ENTSO-E) | 8 | the day-ahead forecast for the same hour of D-1: solar and wind shares of the load, the load left for other generation, its change on last week, the same share for the neighbours and for all of Europe; two flags for the zones that publish it |
| Morning weather forecast (NOAA GFS) | 10 | the forecast of the run starting at 00:00 UTC on D-1, for the delivery hour: temperature, wind and solar capacity factors, the same shares as above computed from them; a flag for the zones that have it |
| Flows | 1 | net import two days earlier ○ |
| Calendar | 4 | hour ○, weekday ○, month ○, weekend |

## Folders

| Folder | What it is for |
|---|---|
| `configs/` | The settings: the dates of the train, validation and test splits, the dataset versions to download, and one config file per run in `configs/experiments/`, which says which model to train with which inputs. |
| `epgnn/` | All the model code, as one Python package. It has the two commands of the pipeline: `prepare.py` (step 2, prepare the data) and `run.py` (step 3, train, forecast and score). |
| `epgnn/data/` | Reads the datasets and turns them into model inputs: the (zone, day) samples, the list of inputs allowed at the cutoff, the zone graph, and the tensors of the neural networks. |
| `epgnn/models/` | One file per model: ZoneGAT (`gat.py`) and the baselines (persistence, XGBoost, GRU + MLP). |
| `epgnn/training/` | Trains the neural networks: the loss, the training loop with early stopping, and the monthly fine-tuning. |
| `epgnn/evaluation/` | Scores every forecast in the same way (MAE, RMSE, error relative to persistence, spread error). |
| `results/` | The scores of every run, one JSON file each. They are in git, so the numbers can be read without running anything. |
| `tests/` | Automatic checks (pytest): no input comes from after the forecast cutoff, the graph controls work as intended, fine-tuning never trains on the month it forecasts, and prepared data is reused only when it is up to date. |
| `scripts/` | Tools run by hand: downloading and uploading the datasets (`datasets.py`) and two leak audits. |
| `datasets/` | Step 1 downloads the data tables here. The dataset documentation is in git; the data files are not. |
| `prepared/` | Step 2 saves the prepared model inputs here, so that later runs can reuse them. Not in git. |
| `runs/` | Step 3 saves each run's forecasts and trained weights here. Not in git. |

The full file list is at the end: [Code structure](#code-structure).

## Setup

```bash
pip install -e ".[model]"     # Python >= 3.10: pandas, pyarrow, google-cloud-storage, torch, torch_geometric, xgboost, pyyaml

# Google Cloud SDK, then log in with a Google account that has read access to the bucket
brew install --cask google-cloud-sdk      # macOS; see cloud.google.com/sdk for others
gcloud auth login
gcloud auth application-default login     # credentials for the Python client
```

The data is in a **private** Google Cloud Storage bucket, `gs://cs224w-epgnn-datasets`. To get read access, send the project team the Google account you will use. Without access you can still read every number, because the `results/*.json` files are in git.

## Running the pipeline

A run takes three steps. Each is one command, with the run's config file:

```bash
scripts/datasets.py pull                                                # 1. download the data into datasets/
python -m epgnn.prepare configs/experiments/zonegat_seed0_fit.yaml      # 2. prepare the model's inputs into prepared/
python -m epgnn.run configs/experiments/zonegat_seed0_fit.yaml          # 3. train, forecast and score into runs/ and results/
```

Step 3 does step 2 itself when the prepared data is missing, so step 2 can be skipped.

### Step 1: Download the data

```bash
scripts/datasets.py pull                       # the two datasets configs/datasets.json pins, about 900 MB, into datasets/:
                                               #   zone_features_hourly v1.4 (754 MB) and zone_edges_hourly v1.0 (145 MB), each with its doc
scripts/datasets.py status                     # what is local, what configs/datasets.json pins, what the bucket holds
```

`pull` checks every download against the MD5 checksum in [configs/datasets.json](configs/datasets.json) and skips files already on disk. Every commit pins its data versions, so checking out a branch and running `pull` gets the data that branch was built on.

| Dataset (pinned on `main`) | Contents | Doc |
|---|---|---|
| `zone_features_hourly` v1.4 | per (zone, hour), 45 zones, Jan 2016 – Sep 2026: price (the target), price lags, load forecast, weather and its lags, plus engineered columns: weather known at the cutoff, yesterday's price statistics, load-forecast shape, heat stress, Core zones' exposure to the flow-based constraints (`jao_*`), wind and solar forecasts (`ws_*`), outages (`outage_*`, unused on main), GFS morning weather (`gfs_*`) | [datasets/zone_features_hourly_v1.4.md](datasets/zone_features_hourly_v1.4.md) |
| `zone_edges_hourly` v1.0 | per (from zone, to zone, hour): physical flow and its lags, JAO `maxbex` and scheduled flow; 180 directed interconnectors. The model takes its list of links from here | [datasets/zone_edges_hourly_v1.0.md](datasets/zone_edges_hourly_v1.0.md) |

Both tables come from the project's feature pipeline; the `ws_*`, `outage_*` and `gfs_*` columns were added on the experiment branches. The raw sources are listed at the end.

### Step 2: Prepare the data

```bash
python -m epgnn.prepare configs/experiments/zonegat_seed0_fit.yaml
```

This builds, for every split the run uses:
- the samples: one per (zone, delivery day), with the prices of its 25 hour slots and last week's price (the persistence forecast);
- the model's inputs for them: the history windows and day-D inputs of the neural networks, or the per-hour input table of XGBoost;
- for the neural networks, the input scaling, fitted on the training days only.

It saves them in `prepared/<name>/`: one `<split>.npz` per split, `scaling.npz`, and `meta.json`, which records what the arrays were built from.

**When the prepared data is reused.** The folder name is built from everything the arrays depend on: the model family, the input settings of the config (the keys in the model's `PREPARE_KEYS`: feature set and history length, or for XGBoost feature set and neighbours), the zones, the training splits, the split dates, the checksums of the datasets and the code that builds the arrays.
- Runs that agree on all of these share a folder: the 13 runs on `main` use 5 folders, about 3.6 GB in all. Seeds, epochs, the network and fine-tuning do not change the name.
- Changing any of them, for example a longer history or a new dataset version, gives a new name, so the data is prepared again instead of reading old arrays.
- Old folders are kept; delete `prepared/` at any time. The logic is in `describe` and `load` in [epgnn/prepare.py](epgnn/prepare.py).

### Step 3: Train, forecast and score

```bash
python -m epgnn.run configs/experiments/baseline_persistence.yaml       # a quick check that the data is in place
python -m epgnn.run configs/experiments/zonegat_seed0_fit.yaml          # ZoneGAT, fit once (50 epochs) -> runs/zonegat_seed0_fit/model.pt
python -m epgnn.run configs/experiments/zonegat_seed0_finetuned.yaml    # monthly fine-tuning; needs runs/zonegat_seed0_fit/model.pt
pytest tests/                                                           # the tests
```

Each run trains its model on the fit splits, forecasts the validation and test splits, and scores the forecasts. It writes:
- `runs/<run>/`: the forecasts, and for the neural networks the weights (see [Code structure](#code-structure));
- `results/<run>.json`: the scores of every split and slice, the config, the dataset versions and the git commit. The [Results](#results) table below is read from these files.

The neural networks run on CPU. A ZoneGAT run needs about 10 GB of RAM. A fine-tuned run took about 85 minutes on a laptop, with three running at once.

The saved forecasts and weights of the 13 runs on `main` can be downloaded instead of training:

```bash
scripts/datasets.py pull model_runs@v1.5       # the runs/<run>/ folders of the 13 runs on main
tar -xf datasets/model_runs_v1.5.tar           # run in the repo root: restores runs/<run>/ (and results/, identical to git)
```

### Rules that keep every run comparable and free of leakage

- **Same samples, same score.** `epgnn/data/samples.py` builds the (zone, delivery day) samples for every model. `epgnn/evaluation/metrics.py` scores every run on exactly those hours, against weekly persistence.
- **One cutoff rule.** `epgnn/data/features.py` lists the columns day D may see; models ask for a feature set by name. History windows end at 10:00 UTC on D-1. The hour mixer of stage 1, which passes information between the hours of day D, reads only columns known at the cutoff. `tests/test_no_peek.py`, `tests/test_engineered_inputs.py` and `tests/test_weather_inputs.py` check that nothing from after the cutoff reaches the inputs. `scripts/audit_destroy_future.py` overwrites everything after the cutoff with junk and counts the inputs that change.
- **The 25-hour day.** On the day of the autumn clock change, some 24-hour-lag columns of `zone_features_hourly` would read day D's own first hour. `samples.day_inputs` replaces those values, so no model sees them. Code that reads the table directly should apply the same rule.

## Results

Errors are in EUR/MWh over all 45 zones. "Relative" is the MAE divided by the MAE of weekly persistence on the same hours. "Spread MAE" is the error on the price difference between two linked zones.

| Run | Model | Val MAE | Test MAE | Test relative | Test spread MAE |
|---|---|---|---|---|---|
| `baseline_persistence` | price of the same hour one week earlier | 30.15 | 29.01 | 1.00 | 19.72 |
| `baseline_xgb_zone` | XGBoost per zone, own features | 20.69 | 21.24 | 0.73 | 17.78 |
| `baseline_xgb_neighbours` | XGBoost per zone, plus neighbours' features | 20.36 | 21.03 | 0.73 | 17.49 |
| `baseline_gru_mlp` | GRU + MLP per zone, no graph | 20.03 | 20.40 | 0.70 | 15.06 |
| `baseline_gat` | GRU + cross-hour GRU + GATv2, basic inputs | 17.43 | 19.00 | 0.65 | 14.35 |
| `baseline_gat_links_off` | control: `baseline_gat`, each zone attends only to itself | 17.91 | 18.65 | 0.64 | 14.23 |
| `baseline_gat_links_shuffled` | control: `baseline_gat`, links rewired at random | 17.91 | 18.66 | 0.64 | 14.29 |
| `zonegat_seed{0,1,2}_fit` | ZoneGAT, fit once (seeds 0 / 1 / 2) | 15.29 / 15.25 / 15.24 | 15.37 / 15.67 / 15.44 | 0.53 | 13.27 |
| `zonegat_seed{0,1,2}_finetuned` | ZoneGAT, fine-tuned every month | 15.04 / 15.12 / 15.08 | **14.52 / 14.59 / 14.59** | 0.50 | 12.67 |

The relative and spread columns of the two ZoneGAT rows are for seed 0. The three fine-tuned seeds' forecasts, averaged, score 14.26 on test.

## Experiments on other branches

`main` holds only the final model, the baselines and the two graph controls. Every other experiment was moved to its own branch during the cleanup before the report.

| Branch | What was tried | Result (test MAE) |
|---|---|---|
| `experiments_misc_explorations` | The first GAT on the interconnector graph; zone positional encodings and cyclic time; lagged flows as link features and pairwise messages, with shuffled controls; then, one step at a time, weather known at the cutoff, engineered features and the six summaries of the previous day's constraints (`jao24`) | 19.9 for the first GAT, 20.3 with positional encodings. Link features and pairwise messages: 18.5 each, with shuffled controls at 18.3 and 18.7. Steps from `baseline_gat` (19.00): 18.80, 18.71, then 17.80 with the constraint summaries (16.82 fine-tuned) |
| `experiments_constraints` | JAO Core flow-based constraints wired in seven ways: as numbers on links, as constraint nodes (heterogeneous graph) and as links folded through constraints. Also each link's capacity (`maxbex`) | Fit once, all seven help (0.45–0.83), but less than the summaries (0.91). Fine-tuned: 16.76–16.94 against 16.82, so none can be told apart. Only constraint nodes and folded links keep a gain on the spread error between Core zones (0.16–0.20). Capacity gives no gain over a random-day control |
| `experiments_windsolar` | ENTSO-E day-ahead wind and solar forecasts as inputs: the forecast made one day earlier (known at the cutoff) or the forecast for the delivery hour. Includes the code that builds the `ws_*` and `gfs_*` columns and the check of publication times | Made one day earlier: -0.28 fine-tuned (16.92 → 16.64) without the constraint summaries. For the delivery hour: -2.7 (16.82 → 14.15). Only 10 of 45 zones publish that forecast by the cutoff, so -2.7 is an upper bound |
| `experiments_outages` | Generation capacity out of service, as announced by the cutoff (every version of every ENTSO-E outage record) | No gain when fine-tuned (-0.04 to -0.01) |
| `experiments_gfs10` | NOAA GFS morning weather forecast for 10 zones (the first build) | 16.82 → 15.58 fine-tuned |
| `experiments_bestmodel_ablations` | ZoneGAT with one input group taken out: without the morning weather, without the wind and solar forecast made one day earlier, and without both that forecast and the constraint summaries | Fine-tuned with 2 passes: 16.65, 14.89 and 14.97, against 14.64 for the full model |
| `experiments_architecture` | 1 or 8 attention heads; an output head per zone; a second cross-hour layer, a third graph block, a market-wide virtual node, Laplacian positional encodings with fixed signs | No change helped. 1 or 8 heads: about +0.27. Per-zone output heads: +0.13 to +0.36 (they overfit). The structure variants were all within 0.07 of 14.64 fine-tuned; the market-wide node lowered the spread error by 0.11 |
| `experiments_finetune_passes` | 2 or 4 passes per monthly update, three seeds each | Mean over seeds: 14.73 with 2 passes and 14.60 with 4, against 14.57 with the 8 used on `main` |
| `experiments_tschora` | The model on the zones, years and retraining protocol of Tschora et al. (2023), the closest published GNN work (35 zones, 2020–2021, a new model every 30 days). Also our own test period, retrained every 30 days | 9.82 against their 10.14–10.23 (9.97 with links off). On our test period, retraining every 30 days gives 17.41 against 17.80 fit once |

## Code structure

```
cs_224w/
├── configs/
│   ├── splits.json              # the chronological split by delivery day
│   ├── datasets.json            # which dataset version this commit uses, with checksums
│   └── experiments/             # one YAML per run on main (the 13 runs in the results table)
├── epgnn/                       # the Python package ("electricity price GNN")
│   ├── prepare.py               # step 2: python -m epgnn.prepare <config>, the arrays a run reads, into prepared/
│   ├── run.py                   # step 3: python -m epgnn.run <config>, fit, forecast and score
│   ├── data/                    # every model reads its data through here
│   │   ├── paths.py             #   dataset_path(): finds datasets/<name>_<version>.<ext> from the manifest
│   │   ├── tables.py            #   loads zone_features_hourly and the interconnector list of zone_edges_hourly
│   │   ├── splits.py            #   reads configs/splits.json
│   │   ├── features.py          #   named feature sets, and the cutoff rule: which columns day D may see
│   │   ├── samples.py           #   (zone, delivery day) samples: 168 h of history up to the cutoff, day-D inputs, 25 target slots + mask
│   │   ├── scaling.py           #   target as a change from last week (asinh); z-scores fit on training days only
│   │   ├── graph.py             #   the zone graph over the interconnectors, and its shuffled control
│   │   └── tensors.py           #   arrays and tensors for the two neural networks
│   ├── models/                  # one file per model, each with prepare() (step 2) and run(cfg, data) (step 3)
│   │   ├── persistence.py       #   weekly persistence
│   │   ├── xgb.py               #   XGBoost per zone, with or without neighbours' features
│   │   ├── gru_mlp.py           #   GRU + MLP per zone, no graph
│   │   ├── gat.py               #   ZoneGAT (the docstring describes the architecture and every config key)
│   │   └── encoders.py          #   the GRU history encoder of gru_mlp and gat
│   ├── training/
│   │   ├── loss.py              #   masked L1 + spread term
│   │   ├── loop.py              #   batches of days, early stopping, saves the weights
│   │   └── rolling.py           #   monthly fine-tuning over the evaluation period
│   └── evaluation/
│       └── metrics.py           #   MAE, RMSE, MAE relative to persistence, spread MAE and F1, per slice; one scorer for every run
├── results/                     # one JSON per run: metrics by split and slice, config, data versions, git commit
├── datasets/                    # the dataset docs (schema, cleaning, caveats); the data files land here on pull
├── tests/                       # pytest: no input from after the cutoff, graph controls, fine-tuning schedule, prepared data
└── scripts/                     # run by hand; no model code
    ├── datasets.py              #   pull / status / push / clean for the versioned datasets in the bucket
    ├── audit_destroy_future.py  #   leak audit: overwrite everything after the cutoff with junk, count changed inputs
    └── audit_price_fills.py     #   leak audit: where the gap-filled price lags come from
```

Folders created when you run things:

| Folder | Created by | Contents | In git |
|---|---|---|---|
| `datasets/` | `scripts/datasets.py pull` | data files named `<dataset>_<version>.parquet`, each next to its doc `<dataset>_<version>.md` | docs only |
| `prepared/<name>/` | `python -m epgnn.prepare`, or `epgnn.run` when missing | `<split>.npz` per split (the samples and the model's inputs), `scaling.npz` (neural networks), `meta.json` (what it was built from); see [Step 2](#step-2-prepare-the-data) | no |
| `runs/<run>/` | `python -m epgnn.run` | `pred_val.npy`, `pred_test.npy`: the forecasts, shape (zones × days, 25), one row per zone and day in sorted zone order. Also `model.pt` for the neural networks (GRU + MLP, GAT, ZoneGAT): the weights of the best validation epoch | no |
| | fine-tuned runs only | `model_rolled.pt` (the weights after the last monthly update) and `pred_<split>_static.npy` (the forecasts before any update) | no |
| `results/` | `python -m epgnn.run` | `<run>.json`: metrics by split and slice, the full config, the dataset versions and the git commit | yes |
| `staging/` | you, by hand | files waiting for `scripts/datasets.py push` (team only, see the end) | no |

**Saved models.** Weights are saved to `runs/<run>/model.pt`. A fine-tuned run starts from its fit's weights (config key `init_from`), checks that it reproduces that fit's forecasts, and saves its final weights as `model_rolled.pt`. XGBoost and persistence save forecasts only. `runs/` is not in git. The `runs/` folders of all 13 runs on `main` are backed up in the bucket as `model_runs` v1.5 (67 MB; see below).

<details>
<summary>Run names: the names on <code>main</code> and the old names that branches and the bucket backup use</summary>

On 7 Dec 2026 the runs on `main` were renamed by their role. Each result file keeps its old name in `renamed_from`.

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

Reading the old names on the branches:

| Part of the name | Meaning |
|---|---|
| `c3_gat_hourmix` | the GAT with the cross-hour layer |
| `_feat` | with engineered features (`_e50`: trained for 50 epochs) |
| `_jao24` | the six summaries of the previous day's constraints |
| `_ws24` / `_ws` | ENTSO-E's wind and solar forecast: made one day earlier, or for the delivery hour |
| `_gfs` / `_gfs45` | the morning weather forecast, for 10 or for 45 zones |
| `_rolling` | fine-tuned every month with 2 passes per update |
| `_rolling_e4` / `_rolling_e8` | fine-tuned with 4 or 8 passes per update |

</details>

<details>
<summary>Raw sources in the bucket (not pulled by default)</summary>

Pull any of these with `scripts/datasets.py pull NAME@VERSION`. Add `--pin` to put it in the manifest, so `dataset_path` can find it. Each has its doc next to it in the bucket.

| Dataset | Latest | Contents |
|---|---|---|
| `entsoe_prices` | v1.2 | hourly day-ahead prices, 62 areas, Jan 2016 – Oct 2026 |
| `entsoe_load_forecast` | v1.2 | hourly day-ahead load forecast, 68 areas, Jan 2016 – Oct 2026 |
| `entsoe_physical_flows` | v1.2 | hourly cross-border flows, 426 directed pairs, Jan 2016 – Oct 2026 |
| `entsoe_wind_solar_forecast` | v1.0 | day-ahead forecasts of solar, onshore and offshore wind, 46 areas, Jan 2016 – Oct 2026 (scripts on `experiments_windsolar`) |
| `entsoe_generation_outages` | v1.0 | generation capacity out, as announced by the cutoff, 46 areas (scripts on `experiments_outages`) |
| `morning_weather_gfs` | v1.1 | NOAA GFS forecast of the run starting 00:00 UTC on D-1, all 45 zones, May 2021 – Sep 2026 |
| `weather_hourly` | v1.1 | PECD/ERA5 hourly weather per bidding zone, 45 zones, 2010 – Sep 2026 |
| `zone_nodes_hourly` | v1.0 | the base zone table; its 27 columns are part of `zone_features_hourly`, unchanged |
| `constraints_hourly`, `constraint_catalog` | v1.0 | Core flow-based constraints with margins and PTDFs, Jun 2022 – Oct 2026 (pinned on `experiments_constraints`) |
| `jao_cnec_hourly` | v1.0 | JAO constraints per hour with RAM, Fmax and PTDF per zone, May 2015 – Oct 2026 |
| `model_runs` | v1.5 | saved weights and forecasts of the 13 runs on `main`; v1.4 holds the 77 experiment runs to 6 Dec, and v1.6 the 18 later ones (the passes and architecture runs and seeds 1 and 2), both under their old names |

</details>

<details>
<summary>For the team: pushing a new dataset version, giving access</summary>

Bucket layout: `gs://cs224w-epgnn-datasets/<dataset>/<version>/<file>`, in GCP project `cs224w-epgnn-2026`. A version is its data files plus its doc `<dataset>.md`. Old versions are never deleted. Code never hardcodes a path; it calls `dataset_path("zone_features_hourly", "zone_features_hourly.parquet")`, so bumping a version in the manifest is the only change needed.

```bash
# 1. stage the data file(s) and the doc, with unversioned names
staging/zone_edges_hourly/zone_edges_hourly.parquet
staging/zone_edges_hourly/zone_edges_hourly.md   # start from the current doc; add a version-history row for the new version
# 2. push: refuses without that history row, never overwrites an existing version (--force to override)
scripts/datasets.py push zone_edges_hourly v1.1
# 3. commit the manifest and the versioned doc copy that push wrote
git add configs/datasets.json datasets/zone_edges_hourly_v1.1.md
```

Other commands: `pull --latest [--pin]` takes the newest version in the bucket; `pull --prune` and `clean [-n]` delete local files that are not at the pinned version; `pull --verify` MD5-checks files already on disk. Versions are `vMAJOR.MINOR`: bump MINOR for fixes to the same source, and MAJOR for a change in scope or schema.

Pulling needs `roles/storage.objectViewer` on the bucket; pushing needs `roles/storage.objectAdmin`. The bucket owner grants access once per person:

```bash
gcloud storage buckets add-iam-policy-binding gs://cs224w-epgnn-datasets \
  --member=user:THEIR_EMAIL --role=roles/storage.objectViewer
```

</details>

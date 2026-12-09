# Weather, Interconnections, and Energy Prices

A graph neural network for European day-ahead electricity prices. Stanford CS224W, Fall 2026.

## The project in short

**Task.** At 10:00 UTC on day D-1, before the day-ahead auction closes at noon, forecast the 24 hourly prices of day D for 45 European bidding zones (the price areas of the market, mostly whole countries). Every input must be known at that cutoff.

**Graph.** One node per bidding zone, and one edge per physical interconnector: 180 directed links. Each node carries the zone's last week of history and its inputs for every hour of day D (see [Inputs](#inputs)).

**Best model: ZoneGAT** ([epgnn/models/gat.py](epgnn/models/gat.py), config [zonegat_seed0_fit.yaml](configs/experiments/zonegat_seed0_fit.yaml)). It is built in three stages:

![ZoneGAT in three stages: pre-processing, message passing over the interconnectors, post-processing](docs/zonegat.svg)

- **1. Pre-processing: node features.** A GRU reads each zone's last 168 hours. Joined with that hour's inputs for day D, this gives every zone a node embedding for every delivery hour. A bidirectional GRU then runs across the 25 delivery-hour slots of day D (25 so that the day of the autumn clock change fits), so each hour also sees the rest of the day.
- **2. Message passing.** Two GATv2 layers, with 4 heads, pass messages over the interconnectors, on one graph per delivery hour. A batch of days is one large graph made of all its hour snapshots, as in PyG's graph mini-batching.
- **3. Post-processing.** An MLP predicts each node's price as a change from the same hour last week (in asinh units, which squeeze price spikes and keep negative prices).
- **Loss.** The L1 error over the hours that have a price, plus 0.5 times the L1 error of the price differences between linked zones (the spreads).
- **Training.** Adam at a learning rate of 1e-3, batches of 16 days, hidden size 64, dropout 0.1, 50 epochs, keeping the weights of the best validation epoch. The model is fit once on 2016-01-01 to 2024-03-31. Then, over validation and test, it is trained a little further before each calendar month (fine-tuned) on the 730 days before it: 8 passes at a learning rate of 1e-4.

**Split** ([configs/splits.json](configs/splits.json)), by delivery day: pretrain 2016-01-01 – 2022-06-08, train 2022-06-09 – 2024-03-31, validation 2024-04-01 – 2025-03-31, test 2025-04-01 – 2026-09-30. The models train on pretrain and train together.

### Inputs

Every input is known at the cutoff. The list is in [epgnn/data/features.py](epgnn/data/features.py), and the tests in `tests/` check the cutoff rule.

**History**, read by the GRU of stage 1: 8 columns over the last 168 hours (one week) up to the cutoff: the price 24 and 168 hours earlier, the load forecast, the net import, the temperature and its difference from normal, and the wind and solar capacity factors (output as a share of installed capacity).

**Inputs for each hour of day D** (ZoneGAT reads all 50; the baselines read only the 11 marked ○):

| Group | Columns | What they are |
|---|---|---|
| Prices | 10 | the price one day ○ and one week ○ earlier, the change on last week, yesterday's mean, minimum, maximum and standard deviation, the Europe-wide average price and the zone's gap to it, the neighbours' average price |
| Load forecast | 5 | the day-ahead load forecast for the hour ○, last week's, the change on last week, the hourly ramp, the hour's level within the day |
| Weather already observed | 5 | temperature, temperature anomaly, wind and solar: the last observation before the cutoff (24 or 48 hours back); heat stress. The baselines use the same weather 24 hours back ○, which for the afternoon hours is observed after the cutoff |
| Transmission constraints (JAO, Core zones) | 7 | the grid limits the operators of the Core region set for the previous day (flow-based constraints): how many of them the zone's trades affect, and five measures of how close those lines were to their limit; a flag for the zones that have this data |
| Wind and solar forecast (ENTSO-E) | 8 | the day-ahead forecast for the same hour of D-1: expected solar and wind output as shares of the load, the load left for other power plants, the change of the wind and solar share on last week, and that share for the neighbours and for all of Europe; two flags for the zones that publish it |
| Morning weather forecast (NOAA GFS) | 10 | the weather forecast made at midnight UTC on D-1, for the delivery hour: temperature, wind and solar capacity factors, and the same shares as above computed from them; a flag for the zones that have it |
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
| `docs/` | The model diagram shown in this README (`zonegat.svg`). |
| `scripts/` | Tools run by hand: downloading and uploading the datasets (`datasets.py`) and two leak audits. |
| `datasets/` | Step 1 downloads the data tables here. The dataset documentation is in git; the data files are not. |
| `prepared/` | Step 2 saves the prepared model inputs here, so that later runs can reuse them. Not in git. |
| `runs/` | Step 3 saves each run's forecasts and trained weights here. Not in git. |

The full file list is at the end: [Detailed code structure](#detailed-code-structure).

## Environment and data access

```bash
pip install -e ".[model]"     # Python >= 3.10: pandas, pyarrow, google-cloud-storage, torch, torch_geometric, xgboost, pyyaml

# Google Cloud SDK, then log in with a Google account that has read access to the bucket
brew install --cask google-cloud-sdk      # macOS; see cloud.google.com/sdk for others
gcloud auth login
gcloud auth application-default login     # credentials for the Python client
```

The data is in a **private** Google Cloud Storage bucket, `gs://cs224w-epgnn-datasets`. To get read access, send the project team the Google account you will use. Without access you can still read every number, because the `results/*.json` files are in git.

## Running the pipeline

A run takes three steps, one command each. Step 3 runs step 2 itself when the prepared data is missing, so step 2 can be skipped.

### Step 1: Download the data

```bash
scripts/datasets.py pull                       # the two datasets configs/datasets.json pins, about 900 MB, into datasets/:
                                               #   zone_features_hourly v1.4 (754 MB) and zone_edges_hourly v1.0 (145 MB), each with its doc
scripts/datasets.py status                     # what is local, what configs/datasets.json pins, what the bucket holds
```

`pull` checks every download against the checksum in [configs/datasets.json](configs/datasets.json) and skips files already on disk. Every commit records the dataset versions it uses, so checking out a branch and running `pull` gets the data that branch was built on.

| Dataset (pinned on `main`) | Contents | Doc |
|---|---|---|
| `zone_features_hourly` v1.4 | per (zone, hour), 45 zones, Jan 2016 – Sep 2026: price (the target), price lags, load forecast, weather and its lags, plus engineered columns: weather known at the cutoff, yesterday's price statistics, load-forecast shape, heat stress, Core zones' exposure to the flow-based constraints (`jao_*`), wind and solar forecasts (`ws_*`), outages (`outage_*`, unused on main), GFS morning weather (`gfs_*`) | [datasets/zone_features_hourly_v1.4.md](datasets/zone_features_hourly_v1.4.md) |
| `zone_edges_hourly` v1.0 | per (from zone, to zone, hour): the physical power flow and its lags, the maximum trading capacity (JAO `maxbex`) and the scheduled flow; 180 directed interconnectors. The model takes its list of links from here | [datasets/zone_edges_hourly_v1.0.md](datasets/zone_edges_hourly_v1.0.md) |

Both tables come from the project's feature pipeline, built from public data: ENTSO-E (day-ahead prices, load forecasts, cross-border flows, wind and solar forecasts), JAO (the Core flow-based constraints), PECD/ERA5 weather, and the NOAA GFS weather forecast. The `ws_*`, `outage_*` and `gfs_*` columns were added on the experiment branches.

### Step 2: Prepare the data

```bash
python -m epgnn.prepare configs/experiments/zonegat_seed0_fit.yaml
```

This builds, for every split the run uses:
- the samples: one per (zone, delivery day), with the prices of its 25 hour slots and last week's price (the persistence forecast);
- the model's inputs for them: the history windows and day-D inputs of the neural networks, or the per-hour input table of XGBoost;
- for the neural networks, the input scaling, fitted on the training days only.

It saves them in `prepared/<name>/`: one `<split>.npz` per split, `scaling.npz`, and `meta.json`, which records what the arrays were built from.

**When the prepared data is reused.** The folder name is built from everything the arrays depend on: the model family, the config's input settings (feature set and history length; for XGBoost, feature set and neighbours), the zones, the training splits, the split dates, the checksums of the datasets and the code that builds the arrays.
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

Each run trains its model on the training splits, forecasts the validation and test splits, and scores the forecasts. It writes:
- `runs/<run>/`: the forecasts, and for the neural networks the weights (see [Detailed code structure](#detailed-code-structure));
- `results/<run>.json`: the scores for each split and for parts of it (summer, the Core zones, ...), the config, the dataset versions and the git commit. The [Results](#results) table below is read from these files.

A ZoneGAT run needs about 10 GB of RAM. A fine-tuned run took about 85 minutes on a laptop, with three running at once.

The saved forecasts and weights of the 13 runs on `main` can be downloaded instead of training:

```bash
scripts/datasets.py pull model_runs@v1.5       # the runs/<run>/ folders of the 13 runs on main
tar -xf datasets/model_runs_v1.5.tar           # run in the repo root: restores runs/<run>/ (and results/, identical to git)
```

### Rules that keep every run comparable and free of leakage

- **Same samples, same score.** `epgnn/data/samples.py` builds the (zone, delivery day) samples for every model. `epgnn/evaluation/metrics.py` scores every run on exactly those hours, against weekly persistence.
- **One cutoff rule.** `epgnn/data/features.py` lists the columns day D may see; models ask for a feature set by name. History windows end at 10:00 UTC on D-1. The bidirectional GRU of stage 1, which passes information between the hours of day D, reads only columns known at the cutoff. `tests/test_no_peek.py`, `tests/test_engineered_inputs.py` and `tests/test_weather_inputs.py` check that nothing from after the cutoff reaches the inputs. `scripts/audit_destroy_future.py` overwrites everything after the cutoff with junk and counts the inputs that change.
- **The 25-hour day.** On the day the clocks go back, day D has 25 hours, and for its last hour "24 hours earlier" falls on day D itself: for the price, that would be one of the prices we predict. `samples.day_inputs` uses the hour before instead, so no model sees it. Code that reads the table directly should apply the same rule.

## Results

MAE is the mean absolute error in EUR/MWh, over all 45 zones. "Relative" is the MAE divided by the MAE of weekly persistence on the same hours: below 1 is better than repeating last week's prices. "Spread MAE" is the error on the price difference between two linked zones.

| Run | Model | Val MAE | Test MAE | Test relative | Test spread MAE |
|---|---|---|---|---|---|
| `baseline_persistence` | price of the same hour one week earlier | 30.15 | 29.01 | 1.00 | 19.72 |
| `baseline_xgb_zone` | XGBoost per zone, the zone's own inputs | 20.69 | 21.24 | 0.73 | 17.78 |
| `baseline_xgb_neighbours` | XGBoost per zone, plus the neighbours' average inputs | 20.36 | 21.03 | 0.73 | 17.49 |
| `baseline_gru_mlp` | GRU + MLP per zone, no graph | 20.03 | 20.40 | 0.70 | 15.06 |
| `baseline_gat` | ZoneGAT's network with the baselines' 11 inputs | 17.43 | 19.00 | 0.65 | 14.35 |
| `baseline_gat_links_off` | control: `baseline_gat` with the links switched off (each zone attends only to itself) | 17.91 | 18.65 | 0.64 | 14.23 |
| `baseline_gat_links_shuffled` | control: `baseline_gat` with the links rewired at random | 17.91 | 18.66 | 0.64 | 14.29 |
| `zonegat_seed{0,1,2}_fit` | ZoneGAT, fit once (seeds 0 / 1 / 2) | 15.29 / 15.25 / 15.24 | 15.37 / 15.67 / 15.44 | 0.53 | 13.27 |
| `zonegat_seed{0,1,2}_finetuned` | ZoneGAT, fine-tuned every month | 15.04 / 15.12 / 15.08 | **14.52 / 14.59 / 14.59** | 0.50 | 12.67 |

The relative and spread columns of the two ZoneGAT rows are for seed 0. The three fine-tuned seeds' forecasts, averaged, score 14.26 on test.

## Graph controls (this branch)

Do the links between zones help? This branch holds every graph control of the project: the same network and training, with only its graph changed. Besides the real interconnector graph (`graph: interconnects`), there are three control graphs:

- **Links off** (`graph: self`): every zone attends only to itself. Same layers and number of weights, but no information passes between zones.
- **Links shuffled at random** (`graph: shuffled`): the links are rewired at random; every zone keeps its number of links ([epgnn/data/graph.py](epgnn/data/graph.py), `rewire`).
- **Wrong links** (`graph: wrong`): every link joins two zones at least 3 links apart on the real graph, so no zone is linked to a neighbour or a neighbour's neighbour (France, for example, is linked to Croatia, Serbia, Slovakia and zones in Norway and Sweden). Every zone keeps its number of links, and none of the 90 real links is left. It is built by swapping the ends of pairs of links and keeping the swaps that make the links longer (`rewire_wrong`).

[tests/test_graph_controls.py](tests/test_graph_controls.py) checks all three. In every control, the 7 inputs that are computed from other zones (the neighbours' and Europe's average price and wind and solar share) still come from the real neighbours; what the controls remove is the learned exchange between zones.

### On the best model: ZoneGAT, seed 0, fit once and fine-tuned

| Graph | Fit once: val MAE | Fit once: test MAE | Fine-tuned: val MAE | Fine-tuned: test MAE | Fine-tuned: test spread MAE |
|---|---|---|---|---|---|
| Real links (`zonegat_seed0_fit`, `zonegat_seed0_finetuned`, on `main`) | 15.29 | 15.37 | 15.04 | **14.52** | 12.67 |
| Wrong links (`zonegat_seed0_links_wrong_fit`, `..._finetuned`) | 15.64 | 15.99 | 15.38 | 15.00 | 13.28 |
| Links off (`zonegat_seed0_links_off_fit`, `..._finetuned`) | 15.86 | 16.15 | 15.62 | 15.24 | 13.20 |

A shuffled run of ZoneGAT was started and stopped in favour of the wrong links, which are the harder test.

### On the GAT baseline: `baseline_gat`, the baselines' 11 inputs, fit once

| Graph | Val MAE | Test MAE | Test spread MAE |
|---|---|---|---|
| Real links (`baseline_gat`, on `main`) | 17.43 | 19.00 | 14.35 |
| Links off (`baseline_gat_links_off`) | 17.91 | 18.65 | 14.23 |
| Links shuffled at random (`baseline_gat_links_shuffled`) | 17.91 | 18.66 | 14.29 |

These two controls were on `main` until 9 Dec 2026 and now live only on this branch (they were first run as `c3_gat_hourmix_self` and `c3_gat_hourmix_shuffled`).

### What they show

- **On the best model the graph helps.** Real links beat no links by 0.72 on test, fine-tuned, and beat wrong links by 0.48. The three seeds of the real-links model differ by about 0.07 fine-tuned (14.52, 14.59, 14.59 on test) and 0.3 fit once, so these differences are well above the seed-to-seed noise.
- **Wrong partners still beat none on the overall error** (by 0.24 fine-tuned), but not on the spreads between linked zones, where no links is 0.08 better than wrong links.
- **On the GAT baseline the links did not help on test.** Real links won on validation (17.43 against 17.91) but lost on test (19.00 against 18.65 and 18.66). With the best model's 50 inputs and monthly fine-tuning, the links pay off; why they do not with the basic inputs was not tested.

### To reproduce

One thread, as these runs were made:

```bash
export OMP_NUM_THREADS=1
python -m epgnn.run configs/experiments/zonegat_seed0_links_wrong_fit.yaml        # about 1 hour
python -m epgnn.run configs/experiments/zonegat_seed0_links_wrong_finetuned.yaml  # about 75 minutes; needs the fit
python -m epgnn.run configs/experiments/zonegat_seed0_links_off_fit.yaml
python -m epgnn.run configs/experiments/zonegat_seed0_links_off_finetuned.yaml
python -m epgnn.run configs/experiments/baseline_gat_links_off.yaml
python -m epgnn.run configs/experiments/baseline_gat_links_shuffled.yaml
```

The four ZoneGAT controls were run on 8 and 9 Dec 2026 with the code of `main` at `8ebfb26` plus this branch's wrong graph, which was then called `far`; the two wrong-links result files keep that name in `renamed_from`. After the rename the code builds exactly the same graph, and the saved weights reproduce the saved forecasts. Their saved forecasts and weights are in the bucket backup `model_runs` v1.7; those of the two GAT-baseline controls in v1.5 (saved before the code rework of 8 Dec, so their weights use the old layer names).

## Experiments on other branches

`main` holds only the final model and the baselines. Every other experiment was moved to its own branch during the cleanup before the report. These are experiments: some of them fed into the final model, and many did not improve on it.

| Branch | What was tried |
|---|---|
| `experiments_misc_explorations` | The first GAT on the interconnector graph; zone positional encodings and cyclic time; lagged flows as link features and pairwise messages, with shuffled controls; then, one step at a time, weather known at the cutoff, engineered features and the six summaries of the previous day's constraints (`jao24`) |
| `experiments_constraints` | JAO Core flow-based constraints wired in seven ways: as numbers on links, as constraint nodes (heterogeneous graph) and as links folded through constraints. Also each link's capacity (`maxbex`) |
| `experiments_windsolar` | ENTSO-E day-ahead wind and solar forecasts as inputs: the forecast made one day earlier (known at the cutoff) or the forecast for the delivery hour. Includes the code that builds the `ws_*` and `gfs_*` columns and the check of publication times |
| `experiments_outages` | Generation capacity out of service, as announced by the cutoff (every version of every ENTSO-E outage record) |
| `experiments_gfs10` | NOAA GFS morning weather forecast for 10 zones (the first build) |
| `experiments_bestmodel_ablations` | ZoneGAT with one input group taken out: without the morning weather, without the wind and solar forecast made one day earlier, and without both that forecast and the constraint summaries |
| `experiments_architecture` | 1 or 8 attention heads; an output head per zone; a second cross-hour layer, a third graph block, a market-wide virtual node, Laplacian positional encodings with fixed signs |
| `experiments_finetune_passes` | 2 or 4 passes per monthly update, three seeds each |
| `experiments_bestmodel_graph_controls` | Graph controls, to test whether the links help: ZoneGAT (seed 0) on two other graphs, fit once and fine-tuned, with the links switched off and with wrong links (every link replaced by one between zones at least 3 links apart on the real graph, each zone keeping its number of links); and the GAT baseline with its links switched off or rewired at random (until 9 Dec on `main`) |
| `experiments_tschora` | The model on the zones, years and retraining protocol of Tschora et al. (2023), the closest published GNN work (35 zones, 2020–2021, a new model every 30 days). Also our own test period, retrained every 30 days |

## Detailed code structure

```
cs_224w/
├── configs/
│   ├── splits.json               # the dates of the train, validation and test splits
│   ├── datasets.json             # which version of each dataset to download, with checksums
│   └── experiments/              # one config file per run: which model, which inputs, which settings
├── epgnn/                        # the Python package ("electricity price GNN")
│   ├── prepare.py                # step 2: builds the model's inputs for a config and saves them in prepared/
│   ├── run.py                    # step 3: trains the config's model, forecasts, scores, saves runs/ and results/
│   ├── data/                     # everything about the data; no model reads a data file directly
│   │   ├── paths.py              #   finds the downloaded file of each dataset version
│   │   ├── tables.py             #   loads the zone table and the list of interconnectors
│   │   ├── splits.py             #   reads the split dates
│   │   ├── features.py           #   the named input sets, and the cutoff rule: which inputs a forecast may use
│   │   ├── samples.py            #   one sample per zone and day: the prices to predict, the inputs, the last week
│   │   ├── scaling.py            #   the target (change from last week's price) and the input scaling
│   │   ├── graph.py              #   the zone graph over the interconnectors, and its shuffled and wrong controls
│   │   └── tensors.py            #   turns the samples into tensors for the two neural networks
│   ├── models/                   # one file per model; each has prepare() (step 2) and run() (step 3)
│   │   ├── persistence.py        #   baseline: last week's price
│   │   ├── xgb.py                #   baseline: XGBoost per zone, with or without the neighbours' inputs
│   │   ├── gru_mlp.py            #   baseline: GRU + MLP per zone, no graph
│   │   ├── gat.py                #   ZoneGAT, the GNN (its docstring explains the model and every setting)
│   │   └── encoders.py           #   the GRU that sums up each zone's last week (used by gru_mlp and gat)
│   ├── training/
│   │   ├── loss.py               #   the loss: L1 error, plus the error on price differences between linked zones
│   │   ├── loop.py               #   the training loop: batches of days, early stopping, saving the best weights
│   │   └── rolling.py            #   monthly fine-tuning over the validation and test periods
│   └── evaluation/
│       └── metrics.py            #   the scores (MAE, RMSE, relative to persistence, spread errors), same for every run
├── results/                      # one JSON file of scores per run
├── datasets/                     # the dataset documentation; the downloaded data files go here too
├── docs/                         # zonegat.svg, the model diagram in this README
├── tests/                        # automatic checks, run with pytest
│   ├── test_no_peek.py           #   no input comes from after the forecast cutoff
│   ├── test_engineered_inputs.py #   the engineered inputs respect the cutoff too
│   ├── test_weather_inputs.py    #   so do the wind, solar and weather forecast inputs
│   ├── test_graph_controls.py    #   the shuffled, wrong and links-off graphs work as intended
│   ├── test_rolling.py           #   fine-tuning never trains on the month it forecasts
│   └── test_prepare.py           #   prepared data equals a fresh build and is reused only when up to date
└── scripts/                      # tools run by hand
    ├── datasets.py               #   download (pull) and upload (push) the datasets in the bucket
    ├── audit_destroy_future.py   #   leak check: replace everything after the cutoff with junk, count what changes
    └── audit_price_fills.py      #   leak check: where the filled-in missing prices come from
```

### Data and output folders

| Folder | Created by | Contents | In git |
|---|---|---|---|
| `datasets/` | `scripts/datasets.py pull` | data files named `<dataset>_<version>.parquet`, each next to its doc `<dataset>_<version>.md` | docs only |
| `prepared/<name>/` | `python -m epgnn.prepare`, or `epgnn.run` when missing | `<split>.npz` per split (the samples and the model's inputs), `scaling.npz` (neural networks), `meta.json` (what it was built from); see [Step 2](#step-2-prepare-the-data) | no |
| `runs/<run>/` | `python -m epgnn.run` | `pred_val.npy`, `pred_test.npy`: the forecasts, shape (zones × days, 25), one row per zone and day in sorted zone order. Also `model.pt` for the neural networks (GRU + MLP, GAT, ZoneGAT): the weights of the best validation epoch | no |
| | fine-tuned runs only | `model_rolled.pt` (the weights after the last monthly update) and `pred_<split>_static.npy` (the forecasts before any update) | no |
| `results/` | `python -m epgnn.run` | `<run>.json`: the scores for each split and for parts of it, the full config, the dataset versions and the git commit | yes |
| `staging/` | a team member, by hand, before uploading a new dataset version | the data files and doc of that version, waiting for `scripts/datasets.py push` (see the team section at the end) | no |

**Saved models.** Weights are saved to `runs/<run>/model.pt`. A fine-tuned run starts from its fit's weights (config key `init_from`), checks that it reproduces that fit's forecasts, and saves its final weights as `model_rolled.pt`. XGBoost and persistence save forecasts only. `runs/` is not in git. The `runs/` folders of all 13 runs on `main` are backed up in the bucket as `model_runs` v1.5 (67 MB; see Step 3).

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

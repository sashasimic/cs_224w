# Attention-scope GAT (H1) and JAO-constraint arm (H2): what this branch adds

This branch starts from `c1_xgb_zone`. It adds the feature pipeline, the attention-scope GAT, the constraint arm, their configs, results and figures. **No existing file was changed** except `.gitignore`; everything else is new.

Start with [OVERVIEW.md](OVERVIEW.md): task, data, decisions, models and results. [PIPELINE_REVIEW.md](PIPELINE_REVIEW.md) is the detailed audit, with every fix and every result and its provenance. Both were written in a local layout where this repo sat in a folder called `cs_224w-c1_xgb_zone/`, so paths that start with that name point to the repo root here.

## What is new

| Path | What it is |
|---|---|
| `epgnn/pipeline/` | The feature pipeline: a registry giving every column a timing class, zone features with as-of weather, edge features, JAO constraint nodes, and the zone-to-constraint graph. Run it with `python -m epgnn.pipeline.build`. It writes to `features/v1/`; only the small docs (`feature_dictionary.csv`, `feature_summary_zone.csv`, `graph.json`, `build.json`) are committed. |
| `epgnn/models/gat_scope.py` | GRU + dense GATv2 with three attention scopes (self, interconnects, full), Laplacian positional encoding, and monthly rolling fine-tuning. |
| `epgnn/models/gat_constraints.py` | H2: JAO constraints as nodes, with signed-PTDF attention. |
| `epgnn/models/asof.py`, `epgnn/bootstrap.py` | As-of input variants of the c1/c2/c2.5 baselines, and the paired weekly block bootstrap. |
| `configs/experiments/c3s_*`, `c4s_*`, `*_asof` | Experiment configs. |
| `results/*.json` | Metrics and bootstrap comparisons. |
| `tests/` | Includes a numerical-equivalence test against PyG `GATv2Conv` and parameter-count checks. |
| `figures/` | Figure scripts and outputs: data (`d*`), JAO (`j*`), results (`r*`), model schematics (`m*`, `line/L*`). |
| `scripts/build/` | `build_model_dataset.py`, which builds the node and edge tables from ENTSO-E v1.2, weather and the Core JAO views, and `download_entsoe_ext.py`, which reads the token from `ENTSOE_API_KEY`. |

## Getting the data

Everything comes from the team bucket. Ask Sasha for access, then run `gcloud auth application-default login` once.

1. **Pull the five pinned datasets** (about 940 MB) into `datasets/`:

   ```bash
   python scripts/datasets/datasets.py pull
   ```

   This fetches the model tables `zone_nodes_hourly` and `zone_edges_hourly`, and the built feature tables `zone_features_hourly`, `constraints_hourly` and `constraint_catalog`. With the feature tables you don't need the JAO views or a pipeline rebuild.
2. **Link the feature tables to where the code reads them:**

   ```bash
   mkdir -p features/v1 && for f in zone_features_hourly constraints_hourly constraint_catalog; do ln -sf ../../datasets/${f}_v1.0.parquet features/v1/$f.parquet; done
   ```

3. **For the figure scripts only,** link the model tables as well:

   ```bash
   mkdir -p data/model && ln -sf ../../datasets/zone_nodes_hourly_v1.0.parquet data/model/nodes_hourly.parquet && ln -sf ../../datasets/zone_edges_hourly_v1.0.parquet data/model/edges_hourly.parquet
   ```

## What's already here

- **`runs/<experiment>/`** holds every run's outputs:
  - `pred_{val,test}.npy` (fine-tuned) and `pred_*_static.npy` (fit once)
  - `model.pt`, plus `model_rolled.pt` after the last monthly fine-tune
  - `attention.json`

  These are enough to remake the result figures (`python figures/make_result_figures.py`) and the bootstraps (`PYTHONPATH=. python -m epgnn.bootstrap A B`) without retraining.
- **`results/<experiment>.json`** holds the metrics and the config of each run.

## Running it

- **Rerun an experiment:**

  ```bash
  PYTHONPATH=. python -m epgnn.run configs/experiments/c3s_gat_interconnects_curves_rolling.yaml
  ```

  This overwrites `runs/<name>/` and `results/<name>.json`.
- **Rebuild the features instead of pulling them:**

  ```bash
  PYTHONPATH=. python -m epgnn.pipeline.build --jao-dir <jao_core_hourly_views>
  ```

  This needs Arsen's Core JAO views. `--skip-jao` leaves the `jao_*` columns empty, so the c4s (H2) arms can't run.
- **Run the tests:**

  ```bash
  PYTHONPATH=. python -m pytest tests
  ```

- **Baselines:** `PYTHONPATH=. python -m epgnn.lear` refits the naive ladder and LEAR fit once on train, in about 1 min. Add `--rolling` for the monthly refit (about 75 min) or `--weather actual` for the perfect-forecast upper bound. It writes `results/lear_*.json` and `runs/lear_*/pred_*.npy`, so `python -m epgnn.bootstrap <gat run> lear_rolling` compares a GAT with LEAR on identical cells.
- **Edge-shuffle test** (does the GAT use *which* zones are linked?):
  - At evaluation time, `PYTHONPATH=. python -m epgnn.edge_shuffle <run>` reloads a trained model and scores it on rewired graphs (each zone keeps its number of neighbours), random graphs (same number of links) and no edges. Results go to `results/edge_shuffle_<run>.json`.
  - For retraining, the `c5s_gat_shuffled_{rewired,random}_g{0,1,2}` configs train the best model on a shuffled graph, with the positional encoding rebuilt from that graph.
  - Results (test MAE, 3 seeds or graph draws each, paired weekly block bootstrap, `results/bootstrap_shuffle_*.json`):
    - Same weights, shuffled edges: rewired +0.28 to +0.46 vs the true graph, random +0.35 to +0.58, no edges +0.59 to +0.79. All 120 shuffled draws are worse than the true graph.
    - Retrained, fine-tuned: true 17.37, rewired 17.67 (+0.29 [+0.23, +0.36]), random 17.73 (+0.36 [+0.28, +0.44]), self 17.88. About 60 % of the gain over self needs the real interconnects; the rest comes from any graph of the same density.
    - Retrained, fit once: true 18.55, rewired 18.70 (+0.14 [+0.03, +0.25]), random 18.75 (+0.20 [+0.09, +0.32]), self 19.21.


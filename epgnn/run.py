"""Step 3 of 3: run one experiment from its config file and save the results.

    python -m epgnn.run configs/experiments/baseline_persistence.yaml

A run takes three steps:
  1. scripts/datasets.py pull                  download the data tables into datasets/
  2. python -m epgnn.prepare <config>          build the arrays the model reads, into prepared/
  3. python -m epgnn.run <config>              this file: train, forecast and score
This file does step 2 itself when the prepared data is missing (epgnn/prepare.py).

The config file (configs/experiments/<run>.yaml):
  name          the run's name (default: the file name)
  model         persistence | xgb | gru_mlp | gat   (a file in epgnn/models/)
  fit_splits    the training splits, e.g. [pretrain, train]   (persistence has no training)
  eval_splits   the splits to forecast and score, e.g. [val, test]
  zones         optional: only these zones (default: all 45)
  ...           the model's own keys, listed at the top of its model file

What it writes:
  runs/<name>/pred_<split>.npy   the forecasts, (samples, 25 hours) in EUR/MWh
  results/<name>.json            the scores of every eval split, the config, the dataset versions, the prepared
                                 data it read and the git commit
"""
import importlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from epgnn import prepare
from epgnn.data import samples
from epgnn.data.paths import ROOT, manifest
from epgnn.evaluation import metrics

# Config options whose code is no longer on main. A config that sets one of them to anything other than the value
# main runs with stops with an error that names the branch with the code, instead of the option being ignored.
#   {config key: (the value main runs with, the branch that has the code)}
MOVED = {
    "graph": ("interconnects", "experiments_bestmodel_graph_controls"),
    "graph_seed": (None, "experiments_bestmodel_graph_controls"),
    "hour_mixer": ("bigru", "experiments_misc_explorations"),
    "per_zone": (True, "experiments_misc_explorations"),
    "target": ("asinh", "experiments_misc_explorations"),
    "zone_pe": (0, "experiments_misc_explorations"),
    "time_encoding": ("raw", "experiments_misc_explorations"),
    "edge_feats": ("none", "experiments_misc_explorations"),
    "message": ("gat", "experiments_misc_explorations"),
    "constraints": (False, "experiments_constraints"),
    "edge_capacity": ("none", "experiments_constraints"),
    "pe_signs": ("random", "experiments_architecture"),
    "post_mixer": ("none", "experiments_architecture"),
    "global_node": ("none", "experiments_architecture"),
    "zone_head": ("none", "experiments_architecture"),
}


def check_moved(cfg: dict) -> None:
    """Stop when the config asks for an option whose code is only on an experiment branch."""
    for key, (main_value, branch) in MOVED.items():
        if key in cfg and cfg[key] not in (main_value, None):
            raise ValueError(f"config key {key}: {cfg[key]!r} is not on main; its code and runs are on branch {branch}")


def main(path: str) -> dict:
    """Run the config at `path`: load the prepared data, train and forecast, score, and save everything."""
    cfg = yaml.safe_load(Path(path).read_text())
    check_moved(cfg)
    name = cfg.get("name") or Path(path).stem
    cfg["name"] = name

    # step 2: the prepared data (built first if it is missing)
    data = prepare.load(cfg)

    # step 3: train and forecast, with the model file named in the config
    model_file = importlib.import_module(f"epgnn.models.{cfg['model']}")
    forecasts, info = model_file.run(cfg, data)

    # score every eval split against the true prices, and against last week's price (persistence)
    out_dir = ROOT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    for split, forecast in forecasts.items():
        split_arrays = data["splits"][split]
        scores[split] = metrics.score(samples.from_arrays(split_arrays), forecast, split_arrays["lag168"])
        np.save(out_dir / f"pred_{split}.npy", forecast)

    # save the results file
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    record = {
        "name": name,
        "config": cfg,
        "metrics": scores,
        "info": info,
        "datasets": {dataset: entry["version"] for dataset, entry in manifest()["datasets"].items()},
        "prepared": data["folder"].name,
        "git": commit,
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    results_file = ROOT / "results" / f"{name}.json"
    results_file.parent.mkdir(exist_ok=True)
    results_file.write_text(json.dumps(record, indent=2))

    # print a summary
    for split, split_scores in scores.items():
        overall = split_scores["all"]
        print(f"{name:28s} {split:5s} mae={overall['mae']:.2f} rmse={overall['rmse']:.2f} "
              f"rel_mae={overall['rel_mae']:.3f} spread_mae={overall.get('spread_mae', float('nan')):.2f} "
              f"n_hours={overall['n_hours']:,}")
    print(f"-> {results_file.relative_to(ROOT)}")
    return record


if __name__ == "__main__":
    main(sys.argv[1])

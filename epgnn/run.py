"""Step 3 of 3: run one experiment from a YAML config and write its results.

    python -m epgnn.run configs/experiments/baseline_persistence.yaml

The steps: 1. scripts/datasets.py pull (the tables), 2. python -m epgnn.prepare <config> (the arrays the model
reads, kept in prepared/), 3. this module (fit, forecast, score). It loads the prepared data and prepares it
first when it is missing or out of date (epgnn.prepare).

Config:
  name          run id (defaults to the file stem)
  model         persistence | xgb | gru_mlp | gat
  fit_splits    e.g. [pretrain, train]      (ignored by persistence)
  eval_splits   e.g. [val, test]
  zones         optional subset; default all zones in the table
  ...           model-specific keys, see the model module docstrings

Output: results/<name>.json with metrics per eval split and slice, the config, the pinned dataset
versions, the prepared data it read and the git commit, plus runs/<name>/pred_<split>.npy with the predictions.
"""
import importlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from epgnn import prepare as P
from epgnn.evaluation import metrics
from epgnn.data.paths import ROOT, manifest

# Config options whose code left main with their runs: {key: (value that means off, branch that has the code)}.
MOVED = {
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
    """Raise when the config switches on an option whose code is on an experiment branch, instead of ignoring it."""
    for key, (off, branch) in MOVED.items():
        if key in cfg and cfg[key] not in (off, None):
            raise ValueError(f"config key {key}: {cfg[key]!r} is not on main; its code and runs are on branch {branch}")


def main(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    check_moved(cfg)
    name = cfg.get("name") or Path(path).stem
    cfg["name"] = name
    model = importlib.import_module(f"epgnn.models.{cfg['model']}")
    data = P.load(cfg)                                     # step 2: prepared data, built first if missing
    preds = model.run(cfg, data)

    out_dir = ROOT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for split, yhat in preds.items():
        a = data["splits"][split]
        results[split] = metrics.score(P.samples(a), yhat, a["lag168"])     # lag168 = the persistence forecast
        np.save(out_dir / f"pred_{split}.npy", yhat)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    record = {"name": name, "config": cfg, "metrics": results, "info": getattr(model.run, "info", {}),
              "datasets": {k: v["version"] for k, v in manifest()["datasets"].items()}, "prepared": data["folder"].name,
              "git": commit, "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    res = ROOT / "results" / f"{name}.json"
    res.parent.mkdir(exist_ok=True)
    res.write_text(json.dumps(record, indent=2))
    for split, r in results.items():
        a = r["all"]
        print(f"{name:28s} {split:5s} mae={a['mae']:.2f} rmse={a['rmse']:.2f} rel_mae={a['rel_mae']:.3f} "
              f"spread_mae={a.get('spread_mae', float('nan')):.2f} n_hours={a['n_hours']:,}")
    print(f"-> {res.relative_to(ROOT)}")
    return record


if __name__ == "__main__":
    main(sys.argv[1])

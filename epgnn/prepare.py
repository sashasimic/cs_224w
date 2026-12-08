"""Step 2 of 3: prepare the data of a run once and keep it on disk.

    python -m epgnn.prepare configs/experiments/zonegat_seed0_fit.yaml

A run takes three steps:
  1. scripts/datasets.py pull                  the pinned tables, into datasets/
  2. python -m epgnn.prepare <config>          this module: the arrays the model reads, into prepared/
  3. python -m epgnn.run <config>              fit, forecast and score, into runs/ and results/
Step 3 runs step 2 itself when the prepared data is missing or out of date, so step 2 may be skipped.

What is prepared, for every split the run uses (its fit and eval splits):
  - the samples (epgnn.data.samples): one per (zone, delivery day), with the hourly prices of the day in 25 slots,
    their mask, the UTC hour of each slot, and the price one week earlier, which is the persistence forecast
    that every run is scored against
  - what the model reads, from its module's prepare(cfg, s): the history windows and day-D inputs of the torch
    models (epgnn.data.tensors), or the per-hour table of XGBoost
  - for the torch models, the input scaling, fitted on the fit splits only
Everything goes to prepared/<name>/: one <split>.npz per split, scaling.npz for the torch models, and
meta.json, which records what the arrays were built from. The folder name ends in a hash of that record: the
config keys that define the model's inputs, the split dates, the checksums of the pinned dataset files and the
source code that builds the arrays. A change to any of them gives another folder, so stale arrays are never read.
"""
import hashlib
import importlib
import inspect
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from epgnn.data import samples as S
from epgnn.data.splits import splits
from epgnn.data.paths import ROOT, manifest

PREPARED = ROOT / "prepared"
SAMPLE_FIELDS = ("zone", "day", "y", "mask", "hours")


def _show(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _model(cfg: dict):
    return importlib.import_module(f"epgnn.models.{cfg['model']}")


def _splits_of(cfg: dict) -> list[str]:
    return list(dict.fromkeys(cfg.get("fit_splits", []) + cfg["eval_splits"]))


def _code_hash(module) -> str:
    """Hash of the source that builds the arrays: the data package, this file, and the model module's prepare
    functions (not the whole module, so models that prepare the same way, gru_mlp and gat, share their arrays)."""
    files = sorted((ROOT / "epgnn" / "data").glob("*.py")) + [Path(__file__)]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + f.read_bytes())
    for fn in ("prepare", "prepare_scaling", "_inputs", "_columns"):
        if hasattr(module, fn):
            h.update(inspect.getsource(getattr(module, fn)).encode())
    return h.hexdigest()[:16]


def describe(cfg: dict) -> tuple[str, dict]:
    """The folder name of a config's prepared data, and the record meta.json keeps of what it is built from."""
    module = _model(cfg)
    used = _splits_of(cfg)
    inputs = {k: cfg[k] for k in module.PREPARE_KEYS if k in cfg}
    data = {name: [ds["files"][f]["md5"] for f in sorted(ds["files"])] for name, ds in manifest()["datasets"].items()}
    record = {"family": module.PREPARE_FAMILY, "inputs": inputs, "zones": cfg.get("zones"),
              "fit_splits": cfg.get("fit_splits", []), "splits": {sp: splits()[sp] for sp in used},
              "datasets": data, "code": _code_hash(module)}
    record = json.loads(json.dumps(record))                 # as meta.json will hold it: tuples become lists
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:10]
    words = [k if v is True else str(v).replace("+", "_") for k, v in inputs.items() if v not in (False, None)]
    label = "-".join([module.PREPARE_FAMILY, *words])         # e.g. xgb-own-neighbours, torch-own-168
    return f"{label}-{digest}", record


def prepare(cfg: dict) -> Path:
    """Build the prepared data of a config and save it; returns its folder."""
    module = _model(cfg)
    name, record = describe(cfg)
    folder = PREPARED / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"preparing {_show(folder)}", flush=True)
    arrays = {}
    for sp in _splits_of(cfg):
        s = S.build(sp, cfg.get("zones"))
        a = {f: getattr(s, f) for f in SAMPLE_FIELDS}
        a["zone"], a["day"] = a["zone"].astype(str), a["day"].astype(str)
        a["lag168"] = S.day_inputs(s, ["price_lag168"])[:, :, 0]
        a.update(module.prepare(cfg, s))
        np.savez(folder / f"{sp}.npz", **a)
        arrays[sp] = a
        print(f"  {sp}: {len(s):,} samples", flush=True)
    if hasattr(module, "prepare_scaling"):
        np.savez(folder / "scaling.npz", **module.prepare_scaling([arrays[sp] for sp in cfg["fit_splits"]]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    meta = {**record, "git": commit, "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))          # written last: marks the folder complete
    return folder


def load(cfg: dict) -> dict:
    """The prepared data of a config, prepared first when it is not on disk yet.

    Returns {"splits": {split: {array name: array}}, "scaling": {name: array} or None, "folder": Path}."""
    name, record = describe(cfg)
    folder = PREPARED / name
    meta = folder / "meta.json"
    if not meta.exists() or {k: v for k, v in json.loads(meta.read_text()).items() if k in record} != record:
        prepare(cfg)
    else:
        print(f"prepared data: {_show(folder)}", flush=True)
    data = {sp: dict(np.load(folder / f"{sp}.npz")) for sp in _splits_of(cfg)}
    scaling = dict(np.load(folder / "scaling.npz")) if (folder / "scaling.npz").exists() else None
    return {"splits": data, "scaling": scaling, "folder": folder}


def samples(a: dict) -> S.Samples:
    """The samples of one prepared split."""
    return S.Samples(**{f: a[f] for f in SAMPLE_FIELDS})


if __name__ == "__main__":
    prepare(yaml.safe_load(Path(sys.argv[1]).read_text()))

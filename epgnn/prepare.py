"""Step 2 of 3: prepare the data of a run once and keep it on disk.

    python -m epgnn.prepare configs/experiments/zonegat_seed0_fit.yaml

A run takes three steps:
  1. scripts/datasets.py pull                  download the data tables into datasets/
  2. python -m epgnn.prepare <config>          this file: build the arrays the model reads, into prepared/
  3. python -m epgnn.run <config>              train, forecast and score, into runs/ and results/
Step 3 does step 2 itself when the prepared data is missing, so step 2 can be skipped.

What is prepared, for every split the run uses (its fit and eval splits):
  - the samples (epgnn/data/samples.py): one per (zone, delivery day), with the prices of the day's 25 hour slots,
    which of them exist, and last week's price (the persistence forecast every run is compared with)
  - the model's inputs, from the prepare() function of its model file: for the neural networks the history windows
    and the day-D inputs (epgnn/data/tensors.py), for XGBoost a table of inputs per hour
  - for the neural networks, the mean and standard deviation of every input, from the training splits only

Where it goes: prepared/<name>/ holds one <split>.npz per split, scaling.npz (neural networks only) and meta.json.

How a run finds its prepared data: the folder name is made from everything the arrays depend on: the model
family, the config keys that choose the inputs (the model file's PREPARE_KEYS, e.g. feature_set and
history_window), the zones, the training splits, the split dates, the checksums of the dataset files and the code
that builds the arrays. Runs that agree on all of these get the same name and share the folder (the 11 runs on
main use 5 folders). Change any of them, e.g. a longer history_window or a new dataset version, and the name
changes, so the data is prepared again instead of reading old arrays.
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

from epgnn.data import samples
from epgnn.data.paths import ROOT, manifest
from epgnn.data.splits import splits

PREPARED = ROOT / "prepared"


def _short_path(path: Path) -> str:
    """A path for printing: relative to the repo when it is inside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _model_file(cfg: dict):
    """The model file of a config: epgnn/models/<model>.py."""
    return importlib.import_module(f"epgnn.models.{cfg['model']}")


def _splits_used(cfg: dict) -> list[str]:
    """Every split a run uses, fit splits first, each once."""
    return list(dict.fromkeys(cfg.get("fit_splits", []) + cfg["eval_splits"]))


def _code_fingerprint(model_file) -> str:
    """A hash of the code that builds the arrays: the files of epgnn/data, this file, and the model file's prepare
    functions. Only those functions of the model file count, so models that prepare their data the same way
    (gru_mlp and gat) share their prepared folders, and a change to a network does not prepare the data again."""
    files = sorted((ROOT / "epgnn" / "data").glob("*.py")) + [Path(__file__)]
    fingerprint = hashlib.sha256()
    for file in files:
        fingerprint.update(file.name.encode() + file.read_bytes())
    for function in ("prepare", "prepare_scaling", "_inputs", "_columns"):
        if hasattr(model_file, function):
            fingerprint.update(inspect.getsource(getattr(model_file, function)).encode())
    return fingerprint.hexdigest()[:16]


def describe(cfg: dict) -> tuple[str, dict]:
    """The folder name of a config's prepared data, and the record of what the data is built from (kept in
    meta.json). The name is a readable label plus a hash of the record, e.g. torch-own-168-060acebabb."""
    model_file = _model_file(cfg)
    inputs = {key: cfg[key] for key in model_file.PREPARE_KEYS if key in cfg}
    dataset_checksums = {name: [dataset["files"][file]["md5"] for file in sorted(dataset["files"])]
                         for name, dataset in manifest()["datasets"].items()}

    record = {
        "family": model_file.PREPARE_FAMILY,
        "inputs": inputs,
        "zones": cfg.get("zones"),
        "fit_splits": cfg.get("fit_splits", []),
        "splits": {split: splits()[split] for split in _splits_used(cfg)},
        "datasets": dataset_checksums,
        "code": _code_fingerprint(model_file),
    }
    record = json.loads(json.dumps(record))          # as meta.json will hold it (tuples become lists)
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:10]

    # a readable label: the family and the input settings, e.g. xgb-own-neighbours or torch-own-168
    words = [key if value is True else str(value).replace("+", "_")
             for key, value in inputs.items() if value not in (False, None)]
    label = "-".join([model_file.PREPARE_FAMILY, *words])
    return f"{label}-{digest}", record


def prepare(cfg: dict) -> Path:
    """Build the prepared data of a config and save it. Returns its folder."""
    model_file = _model_file(cfg)
    name, record = describe(cfg)
    folder = PREPARED / name
    folder.mkdir(parents=True, exist_ok=True)
    print(f"preparing {_short_path(folder)}", flush=True)

    split_arrays = {}
    for split in _splits_used(cfg):
        split_samples = samples.build(split, cfg.get("zones"))

        # the samples themselves, and last week's price (the persistence forecast)
        arrays = {field: getattr(split_samples, field) for field in samples.FIELDS}
        arrays["zone"], arrays["day"] = arrays["zone"].astype(str), arrays["day"].astype(str)
        arrays["lag168"] = samples.day_inputs(split_samples, ["price_lag168"])[:, :, 0]

        # what the model reads
        arrays.update(model_file.prepare(cfg, split_samples))

        np.savez(folder / f"{split}.npz", **arrays)
        split_arrays[split] = arrays
        print(f"  {split}: {len(split_samples):,} samples", flush=True)

    # the input scaling of the neural networks, from the training splits only
    if hasattr(model_file, "prepare_scaling"):
        stats = model_file.prepare_scaling([split_arrays[split] for split in cfg["fit_splits"]])
        np.savez(folder / "scaling.npz", **stats)

    # meta.json is written last, so a folder without it is unfinished
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    meta = {**record, "git": commit, "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return folder


def load(cfg: dict) -> dict:
    """The prepared data of a config. It is prepared first if its folder is missing or unfinished.

    Returns {"splits": {split: {array name: array}}, "scaling": {name: array} or None, "folder": the folder}."""
    name, record = describe(cfg)
    folder = PREPARED / name
    meta_file = folder / "meta.json"

    # use the folder only if it is complete and was built from the same things
    up_to_date = False
    if meta_file.exists():
        saved = json.loads(meta_file.read_text())
        up_to_date = {key: value for key, value in saved.items() if key in record} == record

    if up_to_date:
        print(f"prepared data: {_short_path(folder)}", flush=True)
    else:
        prepare(cfg)

    split_arrays = {split: dict(np.load(folder / f"{split}.npz")) for split in _splits_used(cfg)}
    scaling_file = folder / "scaling.npz"
    stats = dict(np.load(scaling_file)) if scaling_file.exists() else None
    return {"splits": split_arrays, "scaling": stats, "folder": folder}


if __name__ == "__main__":
    prepare(yaml.safe_load(Path(sys.argv[1]).read_text()))

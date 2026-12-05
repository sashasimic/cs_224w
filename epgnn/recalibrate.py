"""Walk-forward refits ("recalibration"): forecast a period in blocks, each with a model built from scratch on
the days just before it.

    python -m epgnn.recalibrate CONFIG [CONFIG ...]                  work through the open blocks, then score
    python -m epgnn.recalibrate CONFIG [CONFIG ...] --collect        only assemble the block forecasts and score
    python -m epgnn.recalibrate CONFIG [CONFIG ...] --reset-claims   free blocks left in progress by a crash

This is the protocol of Tschora et al. 2023 (github.com/Leonardbcm/OPALE: run_recalibration.py,
src/models/parallel_scikit.py, src/models/splitter.py). For every block of step_days days:
  1. take the window_days days that end the day before the block
  2. build a new model: val_days of the window are held out to stop training, the weights are fitted on the
     rest; nothing is carried over from the previous block's model
  3. forecast the block, one delivery day at a time, each from the inputs known at its cutoff
A model never sees a day of its own block or a later one, and every day of the period is forecast exactly once.

Which days are held out (val_pick). The paper's code draws them at random from the whole window
(run_recalibrate in src/models/model_utils.py builds MySplitter(n_val = 365, shuffle = True), which overrides
the graph model's default of the last 25%): the weights then also learn from the most recent days, and the
held-out days lie between fit days, not after them. "random" repeats that draw with the code's own seed, so
the same positions of the window are held out in every block. "tail" holds out the last val_days instead: a
true look-ahead check, with weights that stop val_days before the block.

Config: the keys of epgnn.run (fit_splits, eval_splits and split_dates are not read: the splits are set here,
per block) plus
  recalibration:
    first_day, last_day   the period to forecast
    step_days             block length (30)
    window_days           days before a block that its model may use (1440)
    val_days              days of that window held out to stop training (365)
    val_pick              random (the paper's code) | tail
  score_zones             optional zone subset, reported as the extra slice "score_zones" in the results file

Blocks are independent, so several processes can work on the same configs at once: each claims a block with a
lock file and skips blocks that already have a forecast, so an interrupted run resumes where it stopped.
Configs are worked through in the order given, blocks in time order.
Output: runs/<name>/blocks/pred_<first day>.npy and info_<first day>.json per block (and the block's model in
runs/<name>/blocks/<first day>/), then results/<name>.json and runs/<name>/pred_test.npy for the whole period,
which is called "test" there.
"""
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

from epgnn import metrics, splits
from epgnn.data import samples as S
from epgnn.data import tables
from epgnn.models import persistence
from epgnn.paths import ROOT, manifest

DAY = timedelta(days=1)
SPLITTER_SEED = 90125        # SPLITER_SEED in the paper's src/models/splitter.py


def blocks(rc: dict) -> list[dict[str, list[str]]]:
    """The blocks of a recalibration section, in time order. "test" and "window" are [first_day, last_day];
    "fit_days" and "stop_days" list the window's days that fit the weights and that stop training."""
    first, last = date.fromisoformat(str(rc["first_day"])[:10]), date.fromisoformat(str(rc["last_day"])[:10])
    step, window, val = int(rc.get("step_days", 30)), int(rc.get("window_days", 1440)), int(rc.get("val_days", 365))
    pick = rc.get("val_pick", "random")
    if not (step > 0 and 0 < val < window and first <= last and pick in ("random", "tail")):
        raise ValueError(f"recalibration: need step_days > 0, 0 < val_days < window_days, first_day <= last_day "
                         f"and val_pick random or tail, got {rc}")
    held = np.zeros(window, dtype=bool)
    held[window - val:] = True                                   # tail: the last val days of the window
    if pick == "random":                                         # MySplitter.get_splitter with shuffle = True
        held = np.random.default_rng(SPLITTER_SEED).permutation(held)
    out, a = [], first
    while a <= last:
        days = [(a - (window - i) * DAY).isoformat() for i in range(window)]
        out.append({"test": [a.isoformat(), min(a + (step - 1) * DAY, last).isoformat()], "window": [days[0], days[-1]],
                    "fit_days": [x for x, h in zip(days, held) if not h], "stop_days": [x for x, h in zip(days, held) if h]})
        a += step * DAY
    return out


def load(path: str) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["name"] = cfg.get("name") or Path(path).stem
    rc = cfg["recalibration"]
    rc["first_day"], rc["last_day"] = str(rc["first_day"])[:10], str(rc["last_day"])[:10]
    return cfg


def _dir(cfg: dict) -> Path:
    d = ROOT / "runs" / cfg["name"] / "blocks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _claim(path: Path) -> bool:
    """Create the lock file; False if another process holds it."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def _next(cfgs: list[dict]) -> tuple[dict, dict] | None:
    """Claim the first block that has neither a forecast nor a claim."""
    for cfg in cfgs:
        d = _dir(cfg)
        for blk in blocks(cfg["recalibration"]):
            day = blk["test"][0]
            if not (d / f"pred_{day}.npy").exists() and _claim(d / f"{day}.claim"):
                return cfg, blk
    return None


def run_block(cfg: dict, blk: dict) -> None:
    d, day = _dir(cfg), blk["test"][0]
    c = {k: v for k, v in cfg.items() if k not in ("recalibration", "score_zones", "split_dates", "fit_splits", "eval_splits")}
    c["name"] = f"{cfg['name']}/blocks/{day}"                    # the torch models save their weights under runs/<name>/
    splits.override({"test": blk["test"]}, days={"train": blk["fit_days"], "val": blk["stop_days"]})
    pick = cfg["recalibration"].get("val_pick", "random")
    print(f"{cfg['name']}  block {day} to {blk['test'][1]}: window {blk['window'][0]} to {blk['window'][1]}, "
          f"{len(blk['fit_days'])} fit days, {len(blk['stop_days'])} stop days ({pick})", flush=True)
    model = importlib.import_module(f"epgnn.models.{c['model']}")
    t0 = time.time()
    preds = model.run(c, ["train"], ["val", "test"])
    info = getattr(model.run, "info", {})
    hist = info.get("history", [])
    note = {"test": blk["test"], "window": blk["window"], "fit_days": len(blk["fit_days"]), "stop_days": len(blk["stop_days"]),
            "val_pick": pick, "last_fit_day": blk["fit_days"][-1],
            "epochs": info.get("epochs"), "best_val": info.get("best_val"), "n_params": info.get("n_params"),
            "best_epoch": min(hist, key=lambda h: h["val"])["epoch"] if hist else None, "seconds": round(time.time() - t0)}
    (d / f"info_{day}.json").write_text(json.dumps(note, indent=2))
    tmp = d / f".pred_{day}.{os.getpid()}.npy"
    np.save(tmp, preds["test"].astype("float32"))
    os.replace(tmp, d / f"pred_{day}.npy")                       # the forecast file appears complete or not at all
    print(f"{cfg['name']}  block {day} done: {note['epochs']} epochs (best {note['best_epoch']}), {note['seconds']}s", flush=True)


def complete(cfg: dict) -> bool:
    d = _dir(cfg)
    return all((d / f"pred_{b['test'][0]}.npy").exists() for b in blocks(cfg["recalibration"]))


def collect(cfg: dict) -> dict:
    """Join the block forecasts into one forecast of the whole period, score it and write the results file."""
    rc, d = cfg["recalibration"], _dir(cfg)
    zones = cfg.get("zones") or tables.zones()
    splits.override({"test": [rc["first_day"], rc["last_day"]]})
    s, days = S.build("test", zones), S.days_of("test")
    pos = {x: i for i, x in enumerate(days)}
    yhat = np.full((len(zones), len(days), S.H), np.nan, dtype="float32")
    notes = []
    for blk in blocks(rc):
        day = blk["test"][0]
        splits.override({"test": blk["test"]})
        bdays = S.days_of("test")
        p = np.load(d / f"pred_{day}.npy")
        assert p.shape == (len(zones) * len(bdays), S.H), (day, p.shape)
        yhat[:, [pos[x] for x in bdays]] = p.reshape(len(zones), len(bdays), S.H)
        notes.append(json.loads((d / f"info_{day}.json").read_text()))
    splits.override({"test": [rc["first_day"], rc["last_day"]]})
    yhat = yhat.reshape(len(zones) * len(days), S.H)
    assert np.isfinite(yhat[s.mask]).all(), "a priced hour has no forecast"
    naive = persistence.predict(s)
    res = metrics.score(s, yhat, naive)
    if cfg.get("score_zones"):
        res["score_zones"] = metrics._block(s, yhat, naive, np.flatnonzero(np.isin(s.zone, cfg["score_zones"])))
    out = ROOT / "runs" / cfg["name"]
    np.save(out / "pred_test.npy", yhat)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    record = {"name": cfg["name"], "config": cfg, "metrics": {"test": res},
              "info": {"protocol": "walk-forward refits from scratch (epgnn.recalibrate)", "n_blocks": len(notes),
                       "n_params": notes[0].get("n_params"), "blocks": notes},
              "datasets": {k: v["version"] for k, v in manifest()["datasets"].items()},
              "git": commit, "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = ROOT / "results" / f"{cfg['name']}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str))
    (d / "collected").write_text(record["ran_at"])
    a = res["all"]
    line = f"{cfg['name']:28s} test  mae={a['mae']:.2f} rmse={a['rmse']:.2f} rel_mae={a['rel_mae']:.3f} spread_mae={a.get('spread_mae', float('nan')):.2f} n_hours={a['n_hours']:,}"
    if "score_zones" in res:
        line += f" | score_zones mae={res['score_zones']['mae']:.2f} rel_mae={res['score_zones']['rel_mae']:.3f}"
    print(line, flush=True)
    print(f"-> {path.relative_to(ROOT)}", flush=True)
    return record


def _collect_if_ready(cfg: dict, force: bool = False) -> None:
    d = _dir(cfg)
    if not complete(cfg) or ((d / "collected").exists() and not force) or not _claim(d / "collect.claim"):
        return
    try:
        collect(cfg)
    finally:
        (d / "collect.claim").unlink(missing_ok=True)


def main(argv: list[str]) -> None:
    cfgs = [load(a) for a in argv if not a.startswith("--")]
    if "--reset-claims" in argv:
        for cfg in cfgs:
            for f in _dir(cfg).glob("*.claim"):
                f.unlink()
        return
    if "--collect" not in argv:
        while (job := _next(cfgs)) is not None:
            run_block(*job)
            for cfg in cfgs:                                     # a config is scored as soon as its last block lands
                _collect_if_ready(cfg)
    for cfg in cfgs:
        _collect_if_ready(cfg, force="--collect" in argv)


if __name__ == "__main__":
    main(sys.argv[1:])

"""Rank short, seed-zero augmentation fits on real pre-test validation days."""

import argparse
import fcntl
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epgnn import augmentation_study as aug
from epgnn import bootstrap, synthetic_prices, train, walk_forward as wf
from epgnn.models import gat_scope
from epgnn.paths import ROOT, dataset_path
from epgnn.pipeline import tensors

OUT = ROOT / "runs/augmentation_grid"
TRIALS = (
    ("real_only", "replace", 0.0),
    ("replace_10", "replace", 0.10),
    ("add_05", "add", 0.05),
    ("add_10", "add", 0.10),
    ("add_20", "add", 0.20),
)


def run(study, output, smoke, epochs):
    fit = study.base_fit
    validation = study.zt.day_indices("val")
    if smoke:
        validation = validation[:8]
    first = validation[0]
    keys = wf.forecast_keys(study.zt, validation)
    days = pd.Categorical(keys.delivery_date, categories=study.zt.days[validation]).codes
    counts = np.bincount(days, keys.target_valid, minlength=len(validation))
    pool_size = max(aug.simulation_count(len(fit), share, mode) for _, mode, share in TRIALS)
    pool = None
    rows, baseline = [], None
    for name, mode, share in TRIALS:
        folder = output / name
        folder.mkdir(exist_ok=True)
        checkpoint = folder / "model.pt"
        study.mode, study.ratio = mode, share
        if not (folder / "result.json").exists():
            model = study.model(0)
            if checkpoint.exists():
                state = torch.load(checkpoint, map_location=study.dev, weights_only=True)
                model.load_state_dict(state["model"])
            else:
                if share and pool is None:
                    pool = study.simulate(fit, 0, pool_size)
                print(f"{name} with {epochs} epochs", flush=True)
                study.fit_stage(model, fit, first, 0, epochs, study.optimizer(model, study.cfg["lr"]),
                                share > 0, checkpoint, simulation=pool)
            study.predict(model, study.base_data, validation, folder, {"checkpoint": "model.pt"})
        frame = pd.read_parquet(folder / "predictions.parquet")
        pd.testing.assert_frame_equal(frame.drop(columns="prediction"), keys)
        totals, errors = wf.errors(frame, study.pairs, study.zt.zones)
        daily = np.bincount(days, errors, minlength=len(validation))
        if baseline is None:
            baseline = daily
        cmp = bootstrap.block_bootstrap(daily, baseline, counts)
        fit_info = json.loads(checkpoint.with_suffix(".json").read_text())
        row = {
            "trial": name,
            "mode": mode,
            "simulation_share": share,
            **wf.scores(totals),
            **{key:fit_info[key] for key in ("real_windows_per_epoch", "simulated_windows_per_epoch",
                                             "training_steps_per_epoch")},
            "delta_vs_real_only": cmp["delta"],
            "paired_ci95_low": cmp["ci95"][0],
            "paired_ci95_high": cmp["ci95"][1],
        }
        rows.append(row)
        print(f"{name}: validation MAE {row['mae']:.4f}", flush=True)
    ranking = sorted(rows, key=lambda row: (row["mae"], row["training_steps_per_epoch"], row["simulation_share"]))
    selected = next(row for row in ranking if row["simulation_share"])
    baseline_won = ranking[0]["simulation_share"] == 0
    df = pd.DataFrame(ranking)
    temporary = output / "ranking.partial"
    df.to_csv(temporary, index=False)
    os.replace(temporary, output / "ranking.csv")
    summary = {
        "seed": 0,
        "epochs": epochs,
        "validation_period": [study.zt.days[validation[0]], study.zt.days[validation[-1]]],
        "target_count": int(counts.sum()),
        "selection_rule": "Lowest real validation price MAE among augmented arms. Ties favor fewer steps, then less simulation.",
        "best_overall": ranking[0]["trial"],
        "real_only_won": baseline_won,
        "selected_augmentation": selected,
        "ranked_trials": ranking,
    }
    wf.publish_json(output / "selected.json", summary)
    table = df[["trial", "mae", "core_spread_mae", "real_windows_per_epoch", "simulated_windows_per_epoch",
                "training_steps_per_epoch", "delta_vs_real_only"]].rename(columns={
        "trial": "Trial", "mae": "Price MAE", "core_spread_mae": "CORE spread MAE",
        "real_windows_per_epoch": "Real windows", "simulated_windows_per_epoch": "Simulated windows",
        "training_steps_per_epoch": "Updates per epoch", "delta_vs_real_only": "MAE difference vs real only",
    }).to_html(index=False, float_format=lambda v: f"{v:.3f}")
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Simulation ratio validation</title>
<style>body{{margin:2rem auto;width:min(1100px,calc(100% - 36px));font:16px system-ui;background:#14191d;color:#edf2f3}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;border:0}}td,th{{padding:.55rem;border:0;border-bottom:1px solid #3a4853;white-space:nowrap;text-align:right}}td:first-child,th:first-child{{text-align:left}}p{{color:#bac6ce}}</style>
<h1>Simulation ratio validation</h1>
<p><strong>Scoring data: Validation.</strong> Price MAE pools observed real zone-hours; CORE spread MAE pools connected CORE border-hours with valid prices at both ends. Both use EUR/MWh. Seed 0 only. This grid selects an augmentation ratio and is separate from test evaluation.</p>
<p>One seed and {epochs} epochs per trial. Scores in EUR/MWh on {summary["target_count"]:,} real zone-hours from {summary["validation_period"][0]} through {summary["validation_period"][1]}.</p>
<p>Selected augmentation <strong>{selected["trial"]}</strong>. Lowest MAE overall <strong>{summary["best_overall"]}</strong>.</p>
<div>{table}</div><p>Added windows retain every real day and increase the updates per epoch. Replacement keeps the original update budget.</p></html>"""
    (output / "report.html").write_text(page)
    print(f"Selected {selected['trial']} at {selected['mae']:.4f} EUR/MWh", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Use at least one epoch")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm unavailable")
    epochs = 1 if args.smoke else args.epochs
    cfg = aug.model_config(args.device)
    output = args.output / ("smoke" if args.smoke else "validation")
    output.mkdir(parents=True, exist_ok=True)
    files = [wf.CONFIG, wf.SPLITS, args.features_dir / "zone_features_hourly.parquet",
             dataset_path("zone_edges_hourly", "zone_edges_hourly.parquet"), Path(__file__)]
    files.extend(Path(mod.__file__) for mod in (aug, gat_scope, tensors, wf, train, synthetic_prices))
    native_rocm = args.device.startswith("cuda") and torch.version.hip is not None
    manifest = {"settings": cfg, "epochs": epochs, "trials": [list(row) for row in TRIALS],
                "threads": args.threads, "torch": str(torch.__version__), "native_rocm": native_rocm,
                "source_sha256": {p.name: wf.sha256(p) for p in files}}
    torch.set_num_threads(args.threads)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = output / "manifest.json"
        if marker.exists() and json.loads(marker.read_text()) != manifest:
            parser.error("Output belongs to another run. Choose a new --output directory.")
        wf.publish_json(marker, manifest)
        study = aug.Study(cfg, output, args.features_dir, args.smoke, first_split="val")
        with torch.backends.cudnn.flags(enabled=False) if native_rocm else nullcontext():
            run(study, output, args.smoke, epochs)


if __name__ == "__main__":
    main()

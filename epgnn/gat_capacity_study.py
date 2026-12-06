"""Compare GAT dropout locations during adaptation and capacity at a fixed fit budget."""

import argparse
import fcntl
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn import bootstrap, walk_forward as wf
from epgnn.experiment_scores import score
from epgnn.models import gat_scope
from epgnn.paths import ROOT, dataset_path
from epgnn.pipeline import tensors
from epgnn.splits import splits

DROPOUT = {
    "baseline": {},
    "head_zero": {"head_dropout": 0.0},
    "head_high": {"head_dropout": 0.2},
    "graph_zero": {"graph_dropout": 0.0},
    "graph_high": {"graph_dropout": 0.2},
}
CAPACITY = {
    "baseline": {},
    "wider": {"ffn": 256},
    "deeper": {"layers": 3},
}
INITIAL_EPOCHS = 33
UPDATE_EPOCHS = 4
LARGE_SPREAD = 50.0


def fit_capacity(study, directory, seed):
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "model.pt"
    if checkpoint.exists() and (directory / "fit.json").exists():
        return checkpoint
    dates = wf.fit_dates(study.zt.days, study.base_fit, study.first_eval)
    model = study.model(seed)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"Fitting {directory.name}: {parameters:,} parameters, {study.initial_fit_epochs} epochs", flush=True)
    study.fixed_fit(model, study.base_data, study.base_fit, seed, study.initial_fit_epochs,
                    study.optimizer(model, study.cfg["lr"]))
    wf.publish_checkpoint(checkpoint, model, study.base_stats)
    wf.publish_json(directory / "fit.json", {
        **dates, "epochs": study.initial_fit_epochs, "parameters": parameters,
        "layers": study.cfg["layers"], "ffn": study.cfg["ffn"],
    })
    return checkpoint


def dropout_study(study, checkpoint, output, cfg, seed):
    roots = {}
    for arm, overrides in DROPOUT.items():
        study.output = roots[arm] = output / arm
        study.cfg = cfg | overrides
        link = study.output / f"seed_{seed}" / "base.pt"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(checkpoint.resolve())
        if link.resolve() != checkpoint.resolve():
            raise ValueError(f"Unexpected starting checkpoint at {link}")
        print(f"Dropout arm {arm}", flush=True)
        study.run_seed(seed)
    score(output, roots, [(name, "baseline") for name in roots if name != "baseline"],
          [seed], False, after_first_block=True)
    marker = output / "summary.json"
    blocks = list(study.blocks.values())
    period = study.zt.days[[blocks[1][0], blocks[-1][-1]]].tolist()
    wf.publish_json(marker, json.loads(marker.read_text()) | {
        "split": "validation", "delivery_period": period, "units": "EUR/MWh",
        "update_epochs": cfg["rolling"]["epochs"],
        "update_lr": cfg["rolling"]["lr"],
        "dropout": {arm: {key: overrides.get(key, cfg["dropout"])
                          for key in ("graph_dropout", "head_dropout")}
                    for arm, overrides in DROPOUT.items()},
    })


def embedding_distances(study, model, days):
    """Mean cosine distance of states at the ends of active, priced borders."""
    pairs = study.extra["spread_pairs"]
    left, right = pairs
    batches = study.batches(study.base_data, days, seed=0, shuffle=False)
    distance_sums = np.zeros(len(model.blocks) + 1)
    count = 0
    mask = None

    def accumulate(position, state):
        distance = 1.0 - torch.nn.functional.cosine_similarity(state[:, left], state[:, right], dim=-1)
        distance_sums[position] += distance[mask].sum(dtype=torch.float64).item()

    hooks = [model.blocks[0].register_forward_pre_hook(
        lambda _module, args: accumulate(0, args[0]))]
    for position, block in enumerate(model.blocks, 1):
        hooks.append(block.register_forward_hook(
            lambda _module, _args, state, position=position: accumulate(position, state)))
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                valid = batch["mask"].to(study.dev).transpose(1, 2).reshape(-1, len(study.zt.zones))
                mask = valid[:, left] & valid[:, right]
                count += int(mask.sum())
                model(batch["hist"].to(study.dev), batch["xday"].to(study.dev))
    finally:
        for hook in hooks:
            hook.remove()
    return {"border_hours": count, "cosine_distance": (distance_sums / count).tolist()}


def large_spread_stats(frame, study):
    pairs = study.pairs
    core = np.isin(study.zt.zones, wf.CORE_ZONES)
    left, right = pairs[:, core[pairs].all(axis=0)]
    n_zones = len(core)
    actual = frame.actual.to_numpy().reshape(-1, n_zones)
    pred = frame.prediction.to_numpy().reshape(-1, n_zones)
    valid = frame.target_valid.to_numpy().reshape(-1, n_zones)
    observed_spread = actual[:, left] - actual[:, right]
    predicted_spread = pred[:, left] - pred[:, right]
    strong = valid[:, left] & valid[:, right] & (np.abs(observed_spread) >= LARGE_SPREAD)
    observed, forecast = observed_spread[strong], predicted_spread[strong]
    return {
        "border_hours": len(observed),
        "spread_mae": float(np.abs(forecast - observed).mean()) if len(observed) else None,
        "mean_absolute_observed_spread": float(np.abs(observed).mean()) if len(observed) else None,
        "mean_absolute_predicted_spread": float(np.abs(forecast).mean()) if len(observed) else None,
    }


def capacity_study(study, output, cfg, seed):
    days = np.concatenate(list(study.blocks.values()))
    expected = wf.forecast_keys(study.zt, days)
    day_codes = pd.Categorical(expected.delivery_date, categories=study.zt.days[days]).codes
    counts = np.bincount(day_codes, expected.target_valid, minlength=len(days))
    report, daily_errors = {}, {}
    for arm, overrides in CAPACITY.items():
        study.cfg = cfg | overrides
        directory = output / arm
        checkpoint = fit_capacity(study, directory, seed)
        model = study.model(seed)
        bundle = torch.load(checkpoint, map_location=study.dev, weights_only=True)
        if bundle["scalers"] != study.base_stats:
            raise ValueError(f"Unexpected scalers in {checkpoint}")
        model.load_state_dict(bundle["model"])
        path = directory / "predictions.parquet"
        if not path.exists():
            study.predict(model, study.base_data, days, directory, {"split": "validation"})
        forecasts = pd.read_parquet(path)
        pd.testing.assert_frame_equal(forecasts.drop(columns="prediction"), expected)
        totals, row_errors = wf.errors(forecasts, study.pairs, study.zt.zones)
        daily_errors[arm] = np.bincount(day_codes, row_errors, minlength=len(days))
        report[arm] = {
            **json.loads((directory / "fit.json").read_text()), **wf.scores(totals),
            "large_core_spreads": large_spread_stats(forecasts, study),
            "embedding_distances": embedding_distances(study, model, days),
        }
        print(arm, wf.scores(totals), flush=True)
        wf.publish_json(output / "partial_scores.json", report)
    wf.publish_json(output / "summary.json", {
        "split": "validation", "delivery_period": [study.zt.days[days[0]], study.zt.days[days[-1]]],
        "seed": seed, "units": "EUR/MWh", "price_zone_hours": int(counts.sum()),
        "core_border_hours": int(totals[2, 1]), "large_spread_threshold": LARGE_SPREAD,
        "embedding_distance_order": "Input to the graph blocks followed by the output of each block",
        "scores": report,
        "price_mae_paired": {f"{arm}_minus_baseline": bootstrap.block_bootstrap(
            errors, daily_errors["baseline"], counts
        ) for arm, errors in daily_errors.items() if arm != "baseline"},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/gat_capacity_study")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="One initial epoch on two days and two short validation blocks")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm is unavailable")
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(wf.CONFIG.read_text()) | {"device": args.device, "seed": args.seed}
    cfg["rolling"]["epochs"] = UPDATE_EPOCHS
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    files = (wf.CONFIG, wf.SPLITS, Path(__file__), Path(gat_scope.__file__), Path(wf.__file__),
             tensors.FEATURES_DIR / "zone_features_hourly.parquet",
             dataset_path("zone_edges_hourly", "zone_edges_hourly.parquet"))
    manifest = {
        "config": cfg, "dropout_arms": DROPOUT, "capacity_arms": CAPACITY,
        "initial_epochs": 1 if args.smoke else INITIAL_EPOCHS, "smoke": args.smoke,
        "validation_delivery_period": list(splits()["val"]),
        "dropout_scoring": "Matched hours after the first four-pass update in the validation year",
        "capacity_scoring": "Static validation forecasts from fresh fits at a common epoch budget",
        "hashes": {str(path.relative_to(ROOT)): wf.sha256(path) for path in files},
    }
    rocm = args.device.startswith("cuda") and torch.version.hip is not None
    with (output / ".lock").open("a") as lock, torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError(f"Settings differ from the saved run in {output}")
        wf.publish_json(path, manifest)
        study = wf.Study(cfg, output, tensors.FEATURES_DIR, args.smoke, eval_split="val")
        study.initial_fit_epochs = manifest["initial_epochs"]
        study.strategies = ("recent",)
        checkpoint = fit_capacity(study, output / "capacity" / "baseline", args.seed)
        dropout_study(study, checkpoint, output / "dropout", cfg, args.seed)
        capacity_study(study, output / "capacity", cfg, args.seed)


if __name__ == "__main__":
    main()

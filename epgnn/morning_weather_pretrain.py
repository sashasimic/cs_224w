"""Fit a weather-aware physical GAT from scratch and score the same final test block."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epgnn import walk_forward as wf
from epgnn.models.gat_scope import build_model, scale_inputs
from epgnn.morning_price_study import (
    DEFAULT_OUTPUT as WEATHER_ROOT, FEATURES, FIT_BLOCK, TEST_BLOCK, augment_inputs, pad_projection, summarize,
)
from epgnn.paths import ROOT
from epgnn.pipeline import tensors

REFERENCE = ROOT / "runs/skl_two_month_walk_forward_gpu/full"
OUTPUT = ROOT / "runs/morning_weather_pretrain"


def initialize_with_weather(study, seed):
    # Reproduce the control initialization and preserve its random stream for training.
    control = study.model(seed)
    rng = torch.get_rng_state()
    history, day = study.dimensions
    candidate = build_model(study.cfg, study.zt.zones, study.edges, study.pe, history, day + len(FEATURES))
    position = control.gru.hidden_size + study.base_data["xday"].shape[-1]
    weights = control.state_dict()
    weights["inp.weight"] = pad_projection(weights["inp.weight"], position, len(FEATURES))
    candidate.load_state_dict(weights)
    torch.set_rng_state(rng)
    return candidate.to(study.dev)


def run(output, weather_root, seed, device):
    original = json.loads((REFERENCE / "manifest.json").read_text())
    if seed not in original["seeds"] or not original["guard_price_lag24"]:
        raise ValueError("The chosen seed requires a matching, cutoff-guarded reference")
    if bool(original["native_rocm"]) != (torch.version.hip is not None and device.startswith("cuda")):
        raise ValueError("Use the same ROCm execution mode as the expanding-history control")
    feature_file = tensors.FEATURES_DIR / "zone_features_hourly.parquet"
    feature_hash = wf.sha256(feature_file)
    if feature_hash != original["hashes"][feature_file.name]:
        raise ValueError("The prepared price archive differs from the saved control")
    cfg = original["config"] | {"device": device}
    study = wf.Study(cfg, output, tensors.FEATURES_DIR, False)
    test = study.blocks[TEST_BLOCK]
    fit = np.arange(test[0])
    dates = wf.fit_dates(study.zt.days, fit, test[0])
    reference_seed = REFERENCE / f"seed_{seed}"
    control = reference_seed / "expanding" / TEST_BLOCK
    control_info = json.loads((control / "result.json").read_text())
    if any(control_info[key] != value for key, value in dates.items()):
        raise ValueError("The saved expanding-history control used a different fit calendar")
    reference_epochs = json.loads((reference_seed / "selection.json").read_text())["best_epoch"]
    study.base_data, study.base_stats = scale_inputs(study.zt, study.inputs, fit)
    bundle = torch.load(control / "model.pt", map_location="cpu", weights_only=True)
    if bundle["scalers"] != study.base_stats:
        raise ValueError("Original feature standardization differs from the saved control")
    reference_keys = wf.forecast_keys(study.zt, test)
    reference_predictions = control / "predictions.parquet"
    pd.testing.assert_frame_equal(reference_keys, pd.read_parquet(reference_predictions).drop(columns="prediction"))

    coverage = json.loads((weather_root / "weather_coverage.json").read_text())
    weather_file = weather_root / "weather_inputs.parquet"
    weather_fit = study.blocks[FIT_BLOCK]
    panel = pd.read_parquet(weather_file)
    enhanced, weather_stats = augment_inputs(study, panel, weather_fit, test)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        **dates,
        "protocol": "Fresh physical GAT fit, same epoch count and full expanding history as saved control",
        "epochs": reference_epochs, "seed": seed, "config": cfg,
        "weather_fit_period": study.zt.days[[weather_fit[0], weather_fit[-1]]].tolist(),
        "weather_fit_days": len(weather_fit),
        "fit_weather_zone_hours": int(panel.delivery_day.isin(study.zt.days[weather_fit]).sum()),
        "weather_missing_policy": "New weather channels are zero wherever the archived forecast is unavailable",
        "weather_scalers": weather_stats, "weather_source": coverage["source"],
        "fallback_days": coverage.get("fallback_18_utc_days", {}),
        "feature_sha256": feature_hash, "weather_input_sha256": wf.sha256(weather_file),
        "saved_control_checkpoint_sha256": wf.sha256(control / "model.pt"),
        "saved_control_predictions_sha256": wf.sha256(reference_predictions),
    }
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f"Experiment settings differ from the saved run in {output}")
    wf.publish_json(path, manifest)
    del bundle

    directory = output / "weather_fit"
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "model.pt"
    model = initialize_with_weather(study, seed)
    if checkpoint.exists():
        model.load_state_dict(torch.load(checkpoint, map_location=study.dev, weights_only=True)["model"])
    else:
        eligible = manifest["fit_weather_zone_hours"]
        print(f"Seed {seed}: {reference_epochs} fresh-fit epochs, {len(fit):,} delivery days, "
              f"archived weather on {eligible:,} fit zone-hours", flush=True)
        study.fixed_fit(model, enhanced, fit, seed, reference_epochs, study.optimizer(model, cfg["lr"]))
        wf.publish_checkpoint(checkpoint, model, {"base": study.base_stats, "weather": weather_stats})
    study.predict(model, enhanced, test, directory, dates | {"seed": seed, "fit_epochs": reference_epochs})
    summarize({"baseline": [reference_predictions], "morning_weather": [directory / "predictions.parquet"]},
              study, test, output, seeds=[seed])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--weather-root", type=Path, default=WEATHER_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm unavailable")
    torch.set_num_threads(4)
    rocm = args.device.startswith("cuda") and torch.version.hip is not None
    with torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        run(args.output or OUTPUT / f"seed_{args.seed}", args.weather_root, args.seed, args.device)


if __name__ == "__main__":
    main()

"""Add D-1 00 UTC weather forecasts to the physical GAT and compare matched updates."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epgnn import bootstrap, walk_forward as wf
from epgnn.models.gat_scope import build_model
from epgnn.paths import ROOT
from epgnn.pipeline import tensors
from scripts.operations.fetch_morning_price_inputs import DEFAULT_OUTPUT, FEATURES, FIRST_DAY, LAST_DAY, REGION_ZONES

REFERENCE = ROOT / "runs/gat_loss_early_stop/full"
UPDATES = ROOT / "runs/gat_update_ablation/multi_seed/combined/real_4_epochs"
FIT_BLOCK, TEST_BLOCK = "2026-06", "2026-08"
UPDATE_EPOCHS = 4
SEEDS = (0, 1, 2)


def align_weather(zt, panel, days, *, zones=REGION_ZONES):
    """Match archived issue times and delivery slots to the price calendar."""
    expected = wf.forecast_keys(zt, days)
    expected = expected.loc[expected.zone.isin(zones), ["ts_utc", "zone", "delivery_date", "forecast_origin_utc"]]
    columns = ["ts_utc", "zone"]
    data = expected.merge(panel, on=columns, how="outer", validate="one_to_one", indicator=True)
    if data["_merge"].eq("right_only").any():
        raise ValueError("Weather forecasts fall outside the requested dates or zones")
    available = data.loc[data["_merge"].eq("both")].copy()
    if not available["delivery_date"].eq(available["delivery_day"]).all():
        raise ValueError("Weather forecast has a different delivery day than the price grid")
    issue = pd.to_datetime(available["delivery_date"], utc=True) - pd.Timedelta(days=1)
    from_expected_cycle = available["run_initialization_utc"].eq(issue)
    if "fallback_run_initialization_utc" in available:
        fallback = available["fallback_run_initialization_utc"]
        from_expected_cycle &= fallback.isna() | fallback.eq(issue - pd.Timedelta(hours=6))
    if not from_expected_cycle.all() or not available["forecast_cutoff_utc"].eq(available["forecast_origin_utc"]).all():
        raise ValueError("Unexpected weather run or forecast origin")
    if not np.isfinite(available[FEATURES]).all().all():
        raise ValueError("Weather inputs have non-finite values")
    return available, int(data["_merge"].eq("left_only").sum())


def put_weather(zt, target, available, means, scales, *, features=FEATURES):
    """Write standardized forecasts into the selected day-input channels."""
    standard = ((available[list(features)].to_numpy() - means.loc[available.zone].to_numpy())
                / scales.loc[available.zone].to_numpy())
    stamps = available.ts_utc.to_numpy(dtype="datetime64[ns]").view(np.int64)
    hour = np.searchsorted(zt.hours, stamps)
    if (hour >= len(zt.hours)).any() or not np.array_equal(zt.hours[hour], stamps):
        raise ValueError("Weather forecast timestamps are outside the model grid")
    zone = pd.Index(zt.zones).get_indexer(available.zone)
    target[hour, zone] = torch.as_tensor(standard, dtype=target.dtype)


def augment_inputs(study, panel, fit_days, test_days, *, zones=REGION_ZONES):
    """Align forecasts with the hourly grid and standardize each zone using the fit period."""
    days = np.concatenate([fit_days, test_days])
    available, missing = align_weather(study.zt, panel, days, zones=zones)
    fit_end = study.zt.days[fit_days[-1]]
    train_weather = available.loc[available["delivery_date"] <= fit_end].groupby("zone")[FEATURES]
    means = train_weather.mean()
    scales = train_weather.std(ddof=0).replace(0, 1)
    if set(means.index) != set(zones):
        raise ValueError("At least one requested zone has no archived weather in the update window")
    extra = torch.zeros((*study.base_data["xday"].shape[:2], len(FEATURES)), dtype=torch.float32)
    put_weather(study.zt, extra, available, means, scales)
    enhanced = study.base_data | {"xday": torch.cat([study.base_data["xday"], extra], dim=-1)}
    scalers = {"features": FEATURES, "mean": means.to_dict(orient="index"), "std": scales.to_dict(orient="index"),
               "missing_zone_hours": missing}
    return enhanced, scalers


def pad_projection(weights, position, channels):
    """Insert weather channels before the price curves, preserving all original coefficients."""
    missing = weights.new_zeros(weights.shape[0], channels)
    return torch.cat((weights[:, :position], missing, weights[:, position:]), dim=1)


def build_from_checkpoint(study, checkpoint, seed, with_weather):
    saved = torch.load(checkpoint, map_location=study.dev, weights_only=True)
    if saved["scalers"] != study.base_stats:
        raise ValueError(f"Saved and current input standardization differ for seed {seed}")
    additions = len(FEATURES) if with_weather else 0
    history, day = study.dimensions
    model = build_model(study.cfg, study.zt.zones, study.edges, study.pe, history, day + additions).to(study.dev)
    weights = saved["model"]
    position = model.gru.hidden_size + study.base_data["xday"].shape[-1]
    if additions:
        weights["inp.weight"] = pad_projection(weights["inp.weight"], position, additions)
    model.load_state_dict(weights)
    optimizer = study.optimizer(model, study.cfg["rolling"]["lr"])
    optimizer.load_state_dict(saved["optimizer"])
    if additions:
        # Carry Adam's moments on the original input columns and initialize the new moments to zero.
        state = optimizer.state[model.inp.weight]
        for name in ("exp_avg", "exp_avg_sq"):
            state[name] = pad_projection(state[name], position, additions)
    return model, optimizer


def summarize(forecasts, study, days, output, *, seeds=SEEDS):
    reference = wf.forecast_keys(study.zt, days)
    zone_masks = {
        "all_zones": np.ones(len(reference), dtype=bool),
        "weather_zones": reference.zone.isin(REGION_ZONES).to_numpy(),
        **{zone: reference.zone.eq(zone).to_numpy() for zone in REGION_ZONES},
    }
    codes = pd.Categorical(reference.delivery_date, categories=study.zt.days[days]).codes
    scores, daily, spread_scores = {}, {}, {}
    for arm, paths in forecasts.items():
        errors, spreads = [], []
        for path in paths:
            frame = pd.read_parquet(path)
            pd.testing.assert_frame_equal(reference, frame.drop(columns="prediction"))
            counts, row_errors = wf.errors(frame, study.pairs, study.zt.zones)
            errors.append(row_errors)
            spreads.append(counts)
        row_mae = np.mean(errors, axis=0)
        spread_scores[arm] = wf.scores(np.mean(spreads, axis=0))["core_spread_mae"]
        scores[arm], daily[arm] = {}, {}
        for key, mask in zone_masks.items():
            selected = mask & reference.target_valid.to_numpy()
            sums = np.bincount(codes[selected], row_mae[selected], minlength=len(days))
            hours = np.bincount(codes[selected], minlength=len(days))
            daily[arm][key] = sums, hours
            scores[arm][key] = {"price_mae": float(sums.sum() / hours.sum()), "zone_hours": int(hours.sum())}
    comparisons = {
        key: bootstrap.block_bootstrap(daily["morning_weather"][key][0], *daily["baseline"][key])
        for key in zone_masks
    }
    result = {
        "split": "historical test subset", "unit": "EUR/MWh", "seeds": seeds,
        "period": study.zt.days[[days[0], days[-1]]].tolist(), "weather_zones": REGION_ZONES,
        "scores": scores, "core_spread_mae": spread_scores, "weather_minus_baseline": comparisons,
    }
    wf.publish_json(output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


def run(output, device):
    original = json.loads((REFERENCE / "manifest.json").read_text())
    feature_file = tensors.FEATURES_DIR / "zone_features_hourly.parquet"
    panel_path = output / "weather_inputs.parquet"
    coverage = json.loads((output / "weather_coverage.json").read_text())
    if list(coverage["requested_period"]) != [FIRST_DAY, LAST_DAY]:
        raise ValueError("The weather panel was not collected for the entire price study calendar")
    feature_hash = wf.sha256(feature_file)
    if feature_hash != original["hashes"][feature_file.name]:
        raise ValueError("The historical feature archive differs from the reference run")
    cfg = original["config"] | {"device": device}
    study = wf.Study(cfg, output, tensors.FEATURES_DIR, False)
    fit, test = study.blocks[FIT_BLOCK], study.blocks[TEST_BLOCK]
    enhanced, weather_stats = augment_inputs(study, pd.read_parquet(panel_path), fit, test)
    cutoffs = wf.fit_dates(study.zt.days, fit, test[0])
    wf.publish_json(output / "manifest.json", {
        **cutoffs, "base_feature_sha256": feature_hash, "morning_weather_sha256": wf.sha256(panel_path),
        "weather_source": coverage["source"], "weather_scalers": weather_stats, "epochs": UPDATE_EPOCHS,
        "missing_weather_days": coverage["failures"], "fallback_18_utc_days": coverage.get("fallback_18_utc_days", []),
        "lr": cfg["rolling"]["lr"], "graph": cfg["graph"], "weather_zones": REGION_ZONES,
        "initial_checkpoint_sha256": {
            str(seed): wf.sha256(UPDATES / f"seed_{seed}" / "recent" / FIT_BLOCK / "model.pt") for seed in SEEDS
        },
    })
    forecasts = {"baseline": [], "morning_weather": []}
    for seed in SEEDS:
        history = UPDATES / f"seed_{seed}" / "recent" / FIT_BLOCK
        previous = json.loads((history / "result.json").read_text())
        if previous["last_fit_delivery_day"] >= study.zt.days[fit[0]]:
            raise ValueError("The warm start has already seen the update labels")
        update_seed = seed * 1000 + list(study.blocks).index(TEST_BLOCK)
        for arm, inputs in (("baseline", study.base_data), ("morning_weather", enhanced)):
            directory = output / arm / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            model, optimizer = build_from_checkpoint(study, history / "model.pt", seed, arm == "morning_weather")
            torch.manual_seed(update_seed)
            print(f"{arm}, seed {seed}", flush=True)
            study.fixed_fit(model, inputs, fit, update_seed, UPDATE_EPOCHS, optimizer)
            study.predict(model, inputs, test, directory, cutoffs | {"seed": seed, "split": "historical test subset"})
            forecasts[arm].append(directory / "predictions.parquet")
            if arm == "baseline":
                saved = pd.read_parquet(UPDATES / f"seed_{seed}" / "recent" / TEST_BLOCK / "predictions.parquet")
                rerun = pd.read_parquet(forecasts[arm][-1])
                difference = float(np.abs(rerun.prediction - saved.prediction).mean())
                print(f"  Mean absolute difference from saved physical GAT: {difference:.6f} EUR/MWh", flush=True)
    summarize(forecasts, study, test, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm is unavailable")
    torch.set_num_threads(4)
    rocm = args.device.startswith("cuda") and torch.version.hip is not None
    with torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        run(args.output, args.device)


if __name__ == "__main__":
    main()

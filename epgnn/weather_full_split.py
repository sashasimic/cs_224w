"""Fit and score morning weather and forecast net load on the original static splits."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn import metrics, train, walk_forward as wf
from epgnn.data import samples
from epgnn.models import gat_scope as G, persistence
from epgnn.morning_price_study import FEATURES, align_weather, augment_inputs, pad_projection, put_weather
from epgnn.paths import ROOT
from epgnn.pipeline import tensors
from epgnn.splits import splits
from epgnn.weather_net_load_study import ALL_ZONES, EXTRA_ZONES, NET_LOAD, REGION_ZONES, scores

OUTPUT = ROOT / "runs/weather_full_split"
RESULT = ROOT / "results/weather_full_split.json"
BASE_CONFIG = ROOT / "configs/experiments/families/gat_interconnects_curves.yaml"
ARMS = {"control": (), "weather": tuple(FEATURES), "net_load": (*FEATURES, NET_LOAD)}
SEED = 0


def load_archive(directory, end):
    source = json.loads((directory / "manifest.json").read_text())
    if set(source["zones"]) != set(ALL_ZONES) or source["requested_period"][-1] < end:
        raise ValueError("The morning archive does not cover the full intended zone and date scope")
    months = pd.period_range(source["requested_period"][0], end, freq="M")
    paths = [directory / f"{month}.parquet" for month in months]
    frames = [pd.read_parquet(path) for path in paths]
    panel = pd.concat(frames, ignore_index=True)
    files = {path.name: wf.sha256(path) for path in paths}
    panel = panel.loc[panel.delivery_day <= end]
    return panel, source | {"month_sha256": files}


def capacity_table(directory, first_year, last_year):
    rows, hashes = [], {}
    for year in range(first_year, last_year + 1):
        path = directory / str(year) / "capacity.json"
        saved = json.loads(path.read_text())
        if saved["year"] != year:
            raise ValueError(f"Unexpected capacity year in {path}")
        hashes[str(year)] = wf.sha256(path)
        for zone, record in saved["by_zone"].items():
            capacity = record["capacity_mw"]
            if "solar" in capacity and {"onshore_wind", "offshore_wind", "total_wind"} & capacity.keys():
                wind = capacity.get("total_wind", capacity.get("onshore_wind", 0) + capacity.get("offshore_wind", 0))
                rows.append((zone, year, wind, capacity["solar"]))
    return pd.DataFrame(rows, columns=["zone", "year", "wind_mw", "solar_mw"]), hashes


def net_load(study, weather_data, panel, fit_days, eval_days, capacity_dir):
    end = study.zt.days[fit_days[-1]]
    available, _ = align_weather(study.zt, panel, np.r_[fit_days, eval_days], zones=ALL_ZONES)
    available["year"] = available.delivery_day.str[:4].astype(int)
    capacity, hashes = capacity_table(capacity_dir, int(available.year.min()), int(available.year.max()))
    available = available.merge(capacity, on=["zone", "year"], validate="many_to_one")
    hours = np.searchsorted(study.zt.hours, available.ts_utc.to_numpy(dtype="datetime64[ns]").view(np.int64))
    zones = pd.Index(study.zt.zones).get_indexer(available.zone)
    load_col = G.DAY_SETS[study.cfg["day_inputs"]].index("load_fc")
    load = study.inputs["xday"][hours, zones, load_col]
    available[NET_LOAD] = (load - available.wind_power_proxy * available.wind_mw
                           - available.solar_power_proxy * available.solar_mw)
    finite = available[np.isfinite(available[NET_LOAD])]
    train_only = finite.loc[finite.delivery_day <= end].groupby("zone")[[NET_LOAD]]
    means, scales = train_only.mean(), train_only.std(ddof=0).replace(0, 1)
    if means.empty:
        raise ValueError("No net-load observations for the fitting split")
    finite = finite.loc[finite.zone.isin(means.index)]
    extra = weather_data["xday"].new_zeros((*weather_data["xday"].shape[:2], 1))
    put_weather(study.zt, extra, finite, means, scales, features=(NET_LOAD,))
    data = weather_data | {"xday": torch.cat([weather_data["xday"], extra], dim=-1)}
    stats = {"mean": means[NET_LOAD].to_dict(), "std": scales[NET_LOAD].to_dict()}
    return data, stats, finite, hashes


def prepare(study, output, fit_days, eval_days, arms):
    inputs = {"control": study.base_data}
    stats = {"base": study.base_stats}
    sources = {"base_feature_sha256": wf.sha256(tensors.FEATURES_DIR / "zone_features_hourly.parquet")}
    coverage = {}
    if any(ARMS[arm] for arm in arms):
        panel, archived = load_archive(output / "archive", study.zt.days[eval_days[-1]])
        inputs["weather"], derived = augment_inputs(study, panel, fit_days, eval_days, zones=ALL_ZONES)
        stats["weather"] = {key: derived[key] for key in ("mean", "std", "features")}
        sources["archive"] = archived
        coverage["morning_weather"] = panel
        if "net_load" in arms:
            inputs["net_load"], stats["net_load"], coverage["net_load"], sources["annual_capacity_sha256"] = (
                net_load(study, inputs["weather"], panel, fit_days, eval_days, output / "capacity")
            )
    return inputs, stats, coverage, sources


def make_model(study, arm):
    model = study.model(SEED)
    columns = ARMS[arm]
    if not columns:
        return model
    # Each new arm begins with identical shared weights and zero weights on its added columns.
    rng = torch.get_rng_state()
    history, day = study.dimensions
    extra = G.build_model(study.cfg, study.zt.zones, study.edges, study.pe, history, day + len(columns))
    torch.set_rng_state(rng)
    weights = model.state_dict()
    first = model.gru.hidden_size + study.base_data["xday"].shape[-1]
    weights["inp.weight"] = pad_projection(weights["inp.weight"], first, len(columns))
    extra.load_state_dict(weights)
    return extra.to(study.dev)


def model_info(model):
    return {
        "class": f"{type(model).__module__}.{type(model).__name__}",
        "parameters": sum(p.numel() for p in model.parameters()),
        "repr": str(model),
        "modules": [{"path": name, "type": type(module).__name__, "repr": module.extra_repr(),
                     "own_parameters": sum(p.numel() for p in module.parameters(recurse=False))}
                    for name, module in model.named_modules()],
    }


def config_used(study):
    return {key: item for key, item in study.cfg.items() if key not in ("device", "name")}


def arm_detail(arm, stats, sources):
    if arm == "control":
        return {"base": stats["base"]}, {"base_feature_sha256": sources["base_feature_sha256"]}
    if arm == "weather":
        use_stats = {key: value for key, value in stats.items() if key != "net_load"}
        use_sources = {key: value for key, value in sources.items() if key != "annual_capacity_sha256"}
        return use_stats, use_sources
    return stats, sources


def fit(study, output, fit_days, val_days, arms):
    data, stats, _, sources = prepare(study, output, fit_days, val_days, arms)
    for arm in arms:
        directory = output / arm
        directory.mkdir(exist_ok=True)
        marker = directory / "fit.json"
        arm_stats, arm_sources = arm_detail(arm, stats, sources)
        manifest = {
            "arm": arm, "config": config_used(study), "guard_price_lag24": True,
            "fit_days": len(fit_days), "fit_period": study.zt.days[fit_days[[0, -1]]].tolist(),
            "val_period": study.zt.days[val_days[[0, -1]]].tolist(), "sources": arm_sources,
        }
        if marker.exists():
            saved = json.loads(marker.read_text())
            if manifest != saved["manifest"] or wf.sha256(directory / "model.pt") != saved["checkpoint_sha256"]:
                raise ValueError(f"Archived fit inputs or checkpoint changed for {arm}")
            continue
        print(f"Fitting {arm} on {len(fit_days)} days, validating on {len(val_days)}", flush=True)
        model = make_model(study, arm)
        train_b = study.batches(data[arm], fit_days, SEED)
        val_b = study.batches(data[arm], val_days, SEED, shuffle=False)
        outcome = train.fit(model, train_b, val_b, study.cfg, study.extra)
        if outcome["best_epoch"] < 1:
            raise ValueError(f"No finite validation checkpoint for {arm}")
        path = directory / "model.pt"
        wf.publish_checkpoint(path, model, arm_stats)
        wf.publish_json(marker, {"manifest": manifest, "fit": outcome, "architecture": model_info(model),
                                 "checkpoint_sha256": wf.sha256(path)})


def paired(study, keys, forecast, split):
    for arm, pred in forecast.items():
        keys[arm] = pred
    valid = keys.target_valid & np.isfinite(keys[[*ARMS, "actual"]]).all(axis=1)
    if valid.sum() != keys.target_valid.sum():
        raise ValueError(f"A required price prediction is missing in {split}")
    cohorts = {"all": True, "weather_zones": keys.zone.isin(ALL_ZONES),
               "original_six": keys.zone.isin(REGION_ZONES), "new_four": keys.zone.isin(EXTRA_ZONES),
               **{zone: keys.zone.eq(zone) for zone in ALL_ZONES}}
    outcome = scores(keys, tuple(ARMS), "control", cohorts, valid)
    incremental = scores(keys, ("weather", "net_load"), "weather", cohorts, valid)
    for cohort, value in outcome.items():
        value["paired_vs_weather"] = incremental[cohort]["paired_vs_weather"]
    return outcome


def score(study, output, fit_days, val_days, test_days):
    zt = study.zt
    data, stats, coverage, sources = prepare(study, output, fit_days, np.r_[val_days, test_days], ARMS)
    records = {}
    keyed = {name: {} for name in ("val", "test")}
    split_days = {"val": val_days, "test": test_days}
    baselines = {name: samples.build(name) for name in split_days}
    for arm in ARMS:
        checkpoint = output / arm / "model.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        fit_marker = json.loads((checkpoint.parent / "fit.json").read_text())
        arm_stats, arm_sources = arm_detail(arm, stats, sources)
        before_test = fit_marker["manifest"]["sources"]
        if fit_marker["manifest"]["config"] != config_used(study) or wf.sha256(checkpoint) != fit_marker["checkpoint_sha256"]:
            raise ValueError(f"Saved model differs from the run manifest for {arm}")
        if state["scalers"] != arm_stats or before_test["base_feature_sha256"] != arm_sources["base_feature_sha256"]:
            raise ValueError(f"Feature scaling changed after fitting {arm}")
        if "archive" in before_test:
            if before_test["archive"]["archive_snapshot"] != arm_sources["archive"]["archive_snapshot"]:
                raise ValueError("Forecast archive snapshot changed after fitting")
            for name, digest in before_test["archive"]["month_sha256"].items():
                if arm_sources["archive"]["month_sha256"][name] != digest:
                    raise ValueError(f"Forecast month changed after fitting {arm}")
        if any(arm_sources["annual_capacity_sha256"][year] != digest
               for year, digest in before_test.get("annual_capacity_sha256", {}).items()):
            raise ValueError("Annual capacity inputs changed after fitting")
        model = make_model(study, arm)
        model.load_state_dict(state["model"])
        result = {}
        for split, days in split_days.items():
            pred = G.predict_prices(model, data[arm], zt, days, study.cfg["batch_days"],
                                    study.cfg["history_window"], study.extra, study.cfg["device"])
            flat = pred.reshape(-1, tensors.H).astype(np.float32)
            observed = baselines[split]
            result[split] = metrics.score(observed, flat, persistence.predict(observed))
            mask = (zt.slots[days] >= 0).ravel()
            keyed[split][arm] = pred.reshape(len(zt.zones), -1)[:, mask].T.ravel()
            with (checkpoint.parent / f"pred_{split}.partial").open("wb") as stream:
                np.save(stream, flat)
            (checkpoint.parent / f"pred_{split}.partial").replace(checkpoint.parent / f"pred_{split}.npy")
            print(f"{arm} {split}: {result[split]['all']['mae']:.3f} EUR/MWh MAE, "
                  f"{result[split]['all']['n_hours']:,} price zone-hours", flush=True)
        records[arm] = {"metrics": result, "fit": fit_marker["fit"], "architecture": fit_marker["architecture"],
                        "checkpoint_sha256": fit_marker["checkpoint_sha256"], "features": list(ARMS[arm])}
    comparisons = {name: paired(study, wf.forecast_keys(zt, days), keyed[name], name)
                   for name, days in split_days.items()}
    periods = {"fit": zt.days[fit_days[[0, -1]]].tolist(), **{name: splits()[name] for name in split_days}}
    coverage_counts = {key: {split: frame.loc[frame.delivery_day.between(*dates)].groupby("zone").size().to_dict()
                             for split, dates in periods.items()} for key, frame in coverage.items()}
    result = {
        "version": 1, "completed_at": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "periods": periods, "config": config_used(study), "base_config_path": str(BASE_CONFIG.relative_to(ROOT)),
        "guard_price_lag24": True, "zones": list(ALL_ZONES), "sources": sources,
        "coverage": coverage_counts, "arms": records, "paired_mae": comparisons,
        "price_unit": "EUR/MWh", "cutoff_utc": "10:00 D-1",
    }
    wf.publish_json(output / "summary.json", result)
    if output == OUTPUT:
        wf.publish_json(RESULT, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--fit", action="store_true")
    phase.add_argument("--score", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("A ROCm-capable environment and GPU access are required")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cfg = yaml.safe_load(BASE_CONFIG.read_text()) | {"device": args.device}
    study = wf.Study(cfg, args.output, tensors.FEATURES_DIR, False, eval_split="val")
    fit_days = np.concatenate([study.zt.day_indices(split) for split in cfg["fit_splits"]])
    val_days, test_days = (study.zt.day_indices(split) for split in ("val", "test"))
    if not np.array_equal(fit_days, study.base_fit) or not fit_days[-1] < val_days[0] <= val_days[-1] < test_days[0]:
        raise ValueError("The fitting, validation and held-out test calendars must match the original splits")
    context = torch.backends.cudnn.flags(enabled=False) if torch.version.hip else nullcontext()
    with context:
        if args.fit:
            fit(study, args.output, fit_days, val_days, tuple(dict.fromkeys(args.arms)))
        else:
            score(study, args.output, fit_days, val_days, test_days)


if __name__ == "__main__":
    main()

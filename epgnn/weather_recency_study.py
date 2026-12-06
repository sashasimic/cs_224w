"""Fit through 26 August and replay 90 daily forecasts with post-auction updates."""
import argparse
from contextlib import nullcontext
import copy
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from epgnn import bootstrap, daily_replay, train, walk_forward as wf
from epgnn.models import gat_scope as G
from epgnn.models.gat_scope import scale_inputs
from epgnn.morning_price_study import (
    DEFAULT_OUTPUT as FIRST_WEATHER_ROOT, FEATURES, REGION_ZONES, align_weather, augment_inputs, put_weather,
)
from epgnn.morning_weather_pretrain import REFERENCE, initialize_with_weather
from epgnn.paths import ROOT
from epgnn.pipeline import tensors
from epgnn.walk_forward_report import benchmark_features, fit_benchmark
from scripts.operations.extend_dataset import build

OUTPUT = ROOT / "runs/weather_recency_90"
CACHED_EXTENSION = ROOT / "runs/data_extension/20261205"
START, END = "2026-08-27", "2026-11-24"
SEED = 0


def prepare_snapshot(output):
    snapshot = output / "snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2026-10-01", tz=wf.TZ).tz_convert("UTC")
    end = (pd.Timestamp(END, tz=wf.TZ) + pd.DateOffset(days=1)).tz_convert("UTC")

    def read(name):
        frame = pd.read_parquet(CACHED_EXTENSION / f"{name}.parquet")
        return frame[frame.ts_utc.between(start, end, inclusive="left")]

    inputs = {name: read(name) for name in ("price", "load_fc", "flow")}
    result = build(snapshot, inputs, read("weather_adapter"), None, start, end, include_constraints=False)
    wf.publish_json(snapshot / "complete.json", result | {
        "source": str(CACHED_EXTENSION.relative_to(ROOT)), "status": "complete",
    })


def fit_initial(output, device):
    saved = json.loads((REFERENCE / "manifest.json").read_text())
    cfg = saved["config"] | {"device": device}
    initial = wf.Study(cfg, output, tensors.FEATURES_DIR, False)
    first = int(np.flatnonzero(initial.zt.days == START)[0])
    fit = np.arange(first)
    calendar = wf.fit_dates(initial.zt.days, fit, first)
    feature_path = tensors.FEATURES_DIR / "zone_features_hourly.parquet"
    source = FIRST_WEATHER_ROOT / "weather_inputs.parquet"
    weather = pd.read_parquet(source)
    weather = weather[weather.delivery_day < START].reset_index(drop=True)
    available = np.flatnonzero(np.isin(initial.zt.days, weather.delivery_day))
    initial.base_data, initial.base_stats = scale_inputs(initial.zt, initial.inputs, fit)
    enhanced, weather_stats = augment_inputs(initial, weather, available, np.empty(0, dtype=int))
    epochs = json.loads((REFERENCE / f"seed_{SEED}/selection.json").read_text())["best_epoch"]
    manifest = {
        **calendar, "config": cfg, "seed": SEED, "fit_epochs": epochs, "report_period": [START, END],
        "weather_fit_days": len(available), "weather_fit_zone_hours": len(weather),
        "weather_scalers": weather_stats, "weather_source_sha256": wf.sha256(source),
        "base_features_sha256": wf.sha256(feature_path),
        "protocol": "Initial fit from scratch on all prices through 26 August 2026",
    }
    path = output / "fit_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Initial-fit settings differ from the saved run")
    wf.publish_json(path, manifest)
    checkpoint = output / "initial.pt"
    if checkpoint.exists():
        return
    model = initialize_with_weather(initial, SEED)
    print(f"Initial fit: {len(fit)} days, {len(weather):,} morning weather zone-hours, {epochs} epochs", flush=True)
    initial.fixed_fit(model, enhanced, fit, SEED, epochs, initial.optimizer(model, cfg["lr"]))
    wf.publish_checkpoint(checkpoint, model, {"base": initial.base_stats, "weather": weather_stats})
    print(f"Saved through {calendar['last_fit_delivery_day']}: {checkpoint}", flush=True)


def replay_manifest(output, dataset, start, end, publish):
    fit = json.loads((output / "fit_manifest.json").read_text())
    checkpoint = output / "initial.pt"
    features = dataset / "zone_features_hourly.parquet"
    return {
        "schema_version": 1, "period": [start, end], "publish": publish,
        "checkpoint_sha256": wf.sha256(checkpoint), "feature_sha256": wf.sha256(features),
        "original_weather_sha256": fit["weather_source_sha256"],
        "weather_zones": REGION_ZONES,
        "score_periods": {
            "August–September": [START, "2026-09-30"],
            "October–November": ["2026-10-01", END],
        },
        "protocol": {
            "update_epochs": 1, "window_days": 60, "learning_rate": 0.0001, "seed": SEED,
            "shared_warmup_epochs": 0, "initial_checkpoint_trained_through": fit["last_fit_delivery_day"],
            "initial_fit_epochs": fit["fit_epochs"], "frozen_scalers": True,
        },
        "cohort_note": (
            "Retrospective replay. August and September overlap the original historical test. "
            "October and November use the independent extension. Both GAT arms share the weather-trained starting weights."
        ),
        "timing_note": (
            "Freeze the forecast at 10:00 UTC on the day before delivery. Admit the next day's auction prices "
            "at the assumed 13:00 UTC publication, then fine-tune for one pass over the last 60 delivery days. "
            "Source revision vintages are unverified."
        ),
        "weather_note": (
            "Both GAT arms see the same archived ECMWF morning temperature and wind and solar proxies in six zones. "
            "After September the lagged weather in the original feature channels uses the zone-calibrated Open-Meteo extension."
        ),
        "benchmark_note": (
            "The ridge comparator is our price forecast fitted to the preceding 730 days using "
            "ENTSO-E load forecasts and lagged prices. The published auction price is the outcome."
        ),
    }


def hydrate_weather(study, data, day_index, archive, means, scales):
    """Wait for the dated shard and install it before either model predicts that day."""
    day = study.zt.days[day_index]
    shard = archive / "daily_weather" / f"{day}.parquet"
    marker = archive / "weather_coverage.json"
    deadline = time.monotonic() + 3 * 3600
    notified = False
    while not shard.exists():
        if marker.exists():
            audit = json.loads(marker.read_text())
            if day in audit["failures"]:
                print(f"{day}: archived weather unavailable, using the fitted neutral inputs", flush=True)
                return None
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Weather archive has not reached {day}")
        if not notified:
            print(f"Waiting for the {day} morning weather shard", flush=True)
            notified = True
        time.sleep(10)
    available, missing = align_weather(study.zt, pd.read_parquet(shard), np.array([day_index]))
    if missing:
        raise ValueError(f"Incomplete archived weather shard for {day}")
    put_weather(study.zt, data["xday"][..., -len(FEATURES):], available, means, scales)
    return wf.sha256(shard)


def day_predictions(study, data, models, day_index, benchmark):
    now = np.array([day_index])
    keys = wf.forecast_keys(study.zt, now)
    keys["target_valid"] &= ~keys.zone.isin(["BA", "GB"])
    real = study.zt.slots[day_index] >= 0
    hours = study.zt.slots[day_index][real]
    for name, model in models.items():
        values = G.predict_prices(model, data, study.zt, now, 8, study.cfg["history_window"], study.extra,
                                  study.cfg["device"])
        keys[name] = values[:, 0, real].T.ravel()
    bench_x, bench_y, local_hours = benchmark
    prior = np.arange(max(0, day_index - 730), day_index)
    ridge = fit_benchmark(bench_x, bench_y, prior, now)
    keys["load_benchmark"] = ridge[0, local_hours[hours]].ravel()
    weekly_column = G.DAY_SETS[study.cfg["day_inputs"]].index("price_lag168")
    keys["weekly"] = study.inputs["xday"][hours, :, weekly_column].ravel()
    if not np.isfinite(keys[["frozen", "daily"]]).all().all():
        raise ValueError("A GAT forecast contains non-finite values")
    return keys


def price_interval(frames, zone_scope=None):
    daily, frozen, weights = [], [], []
    for frame in frames:
        mask = daily_replay.matching_hours(frame)
        if zone_scope:
            mask &= frame.zone.isin(zone_scope)
        actual = frame.loc[mask, "actual"].to_numpy()
        daily.append(float(np.abs(frame.loc[mask, "daily"].to_numpy() - actual).sum()))
        frozen.append(float(np.abs(frame.loc[mask, "frozen"].to_numpy() - actual).sum()))
        weights.append(int(mask.sum()))
    return bootstrap.block_bootstrap(np.array(daily), np.array(frozen), np.array(weights))


def replay(output, device, *, smoke):
    replay_output = output / "smoke" if smoke else output
    replay_output.mkdir(parents=True, exist_ok=True)
    start, end = START, "2026-08-28" if smoke else END
    dataset = output / "snapshot/features"
    manifest = replay_manifest(output, dataset, start, end, not smoke)
    marker = replay_output / "manifest.json"
    fit = json.loads((output / "fit_manifest.json").read_text())
    study = wf.Study(fit["config"] | {"device": device}, replay_output, dataset, False)
    zt = study.zt
    days = np.flatnonzero((zt.days >= start) & (zt.days <= end))
    if list(zt.days[days]) != list(pd.date_range(start, end).strftime("%Y-%m-%d")):
        raise ValueError("Missing dates in the price snapshot")
    fit_days = np.flatnonzero(zt.days <= fit["last_fit_delivery_day"])
    if daily_replay.label_time(zt.days[fit_days[-1]]) >= tensors.forecast_origins(zt.days[days[:1]])[0]:
        raise ValueError("Initial fit uses labels unavailable at the first forecast")
    study.base_data, base_stats = scale_inputs(zt, study.inputs, fit_days)
    bundle = torch.load(output / "initial.pt", map_location="cpu", weights_only=True)
    if base_stats != bundle["scalers"]["base"]:
        raise ValueError("Dataset extension changed initial price or weather scaling")
    archived_path = FIRST_WEATHER_ROOT / "weather_inputs.parquet"
    if wf.sha256(archived_path) != manifest["original_weather_sha256"]:
        raise ValueError("The archived morning forecast panel changed after fitting")
    historical = pd.read_parquet(archived_path)
    historical = historical[historical.delivery_day <= end]
    fit_weather_days = np.flatnonzero(np.isin(zt.days, historical.delivery_day[historical.delivery_day < start]))
    data, weather_stats = augment_inputs(study, historical, fit_weather_days, days)
    for key in ("mean", "std", "features"):
        if weather_stats[key] != bundle["scalers"]["weather"][key]:
            raise ValueError("Morning-weather standardization differs from the initial fit")
    means, scales = (pd.DataFrame.from_dict(weather_stats[key], orient="index")[FEATURES]
                     for key in ("mean", "std"))
    history, day_width = study.dimensions
    model = G.build_model(study.cfg, zt.zones, study.edges, study.pe, history, day_width + len(FEATURES)).to(study.dev)
    model.load_state_dict(bundle["model"])
    frozen = copy.deepcopy(model).eval()
    models = {"frozen": frozen, "daily": model}
    optimizer = study.optimizer(model, manifest["protocol"]["learning_rate"])
    local_hours = pd.to_datetime(zt.hours, unit="ns", utc=True).tz_convert("Europe/Brussels").hour.to_numpy()
    load_column = G.DAY_SETS[study.cfg["day_inputs"]].index("load_fc")
    bench_zt = replace(zt, x=study.inputs["xday"][..., load_column:load_column+1])
    benchmark = (*benchmark_features(bench_zt, local_hours), local_hours)
    manifest["model_repr"] = str(model)
    if marker.exists() and json.loads(marker.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Replay inputs differ from the saved manifest")
    wf.publish_json(marker, manifest)

    frames, missing_weather = [], []
    archive = output / "morning_archive"
    daily_replay.report(replay_output, frames, manifest, "replaying", public_name="weather-replay.html")
    for number, di in enumerate(days):
        delivery_day = zt.days[di]
        origin = tensors.forecast_origins(zt.days[[di]])[0]
        if daily_replay.label_time(zt.days[di - 1]) >= origin or daily_replay.label_time(delivery_day) <= origin:
            raise ValueError(f"Invalid auction and forecast ordering for {delivery_day}")
        weather_sha = manifest["original_weather_sha256"]
        if delivery_day >= "2026-10-01":
            weather_sha = hydrate_weather(study, data, di, archive, means, scales)
            if weather_sha is None:
                missing_weather.append(delivery_day)
        folder = replay_output / "days" / delivery_day
        folder.mkdir(parents=True, exist_ok=True)
        forecast_path = folder / "forecast.parquet"
        state_path = folder / "after-auction.pt"
        receipt_path = folder / "update.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["weather_sha256"] != weather_sha or receipt["forecast_sha256"] != wf.sha256(forecast_path):
                raise ValueError(f"The archived inputs differ for completed replay day {delivery_day}")
            state = torch.load(state_path, map_location=study.dev, weights_only=True)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            frames.append(pd.read_parquet(forecast_path))
            continue

        frame = day_predictions(study, data, models, di, benchmark)
        if number == 0:
            np.testing.assert_array_equal(frame.daily, frame.frozen)
        if forecast_path.exists():
            pd.testing.assert_frame_equal(frame, pd.read_parquet(forecast_path))
        else:
            temporary = forecast_path.with_suffix(".partial")
            frame.to_parquet(temporary, index=False)
            temporary.replace(forecast_path)

        # This step runs only after the immutable forecast has been saved.
        latest = daily_replay.update_days(zt.days, delivery_day, after_auction=True)
        torch.manual_seed(SEED + number + 1)
        batches = G.GatherBatches(data, latest, 8, study.cfg["history_window"], shuffle=True, seed=SEED + number + 1)
        loss = float(train._epoch(model, batches, study.dev, study.extra, study.cfg, optimizer))
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite update loss after {delivery_day}")
        wf.publish_checkpoint(state_path, model, {}, optimizer)
        wf.publish_json(receipt_path, {
            "delivery_day": delivery_day, "forecast_origin_utc": origin.isoformat(),
            "assumed_auction_publication_utc": daily_replay.label_time(delivery_day).isoformat(),
            "first_update_day": zt.days[latest[0]], "last_update_day": zt.days[latest[-1]],
            "update_days": len(latest), "update_loss": loss, "forecast_sha256": wf.sha256(forecast_path),
            "weather_sha256": weather_sha,
        })
        frames.append(frame)
        print(f"{number + 1}/{len(days)} {delivery_day}: forecast saved, then updated through the auction, loss {loss:.4f}", flush=True)
        if number == 0 or len(frames) % 7 == 0:
            daily_replay.report(replay_output, frames, manifest, "replaying", public_name="weather-replay.html")

    final = manifest | {"missing_morning_weather_days": missing_weather}
    if len(frames) >= 7:
        final["paired_price_mae"] = price_interval(frames)
        final["paired_price_mae_weather_zones"] = price_interval(frames, REGION_ZONES)
    daily_replay.report(replay_output, frames, final, "complete", public_name="weather-replay.html")
    wf.publish_json(replay_output / "complete.json", {"period": [start,end], "days": len(frames)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--fit-only", action="store_true")
    stage.add_argument("--replay", action="store_true")
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--prepare-snapshot", action="store_true")
    args = parser.parse_args()
    if args.prepare_snapshot:
        prepare_snapshot(args.output)
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm unavailable")
    torch.set_num_threads(4)
    rocm = args.device.startswith("cuda") and torch.version.hip is not None
    args.output.mkdir(parents=True, exist_ok=True)
    task = "fit" if args.fit_only else "smoke" if args.smoke else "replay"
    with (args.output / f".{task}.lock").open("a") as lock, torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.fit_only:
            fit_initial(args.output, args.device)
        else:
            replay(args.output, args.device, smoke=args.smoke)


if __name__ == "__main__":
    main()

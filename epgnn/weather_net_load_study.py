"""Test lagged weather, broader morning coverage and net load on common price forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epgnn import bootstrap, daily_replay, train, walk_forward as wf
from epgnn.live_forecast.features import replace_weather
from epgnn.models import gat_scope as G
from epgnn.morning_price_study import FEATURES, REGION_ZONES, align_weather, augment_inputs, pad_projection, put_weather
from epgnn.paths import ROOT
from epgnn.pipeline.tensors import forecast_origins
from epgnn.pipeline.zone_features import WEATHER
from epgnn.weather_recency_study import END, FIRST_WEATHER_ROOT, OUTPUT as REPLAY, SEED, START

OUTPUT = ROOT / "runs/weather_net_load"
REPLAY_WEATHER = REPLAY / "morning_archive/weather_inputs.parquet"
EXTRA_ZONES = ("EE", "LV", "LT", "IE_SEM")
ALL_ZONES = REGION_ZONES + EXTRA_ZONES
NET_LOAD = "forecast_net_load_mw"
OVERLAP_END = "2026-09-30"
ARMS = ("six_zones", "ten_zones", "ten_zones_net_load")
WARMUP_EPOCHS = 4
LEARNING_RATE = 0.0001


def open_replay(device):
    fit = json.loads((REPLAY / "fit_manifest.json").read_text())
    snapshot = REPLAY / "snapshot/features"
    study = wf.Study(fit["config"] | {"device": device}, REPLAY, snapshot, False)
    bundle = torch.load(REPLAY / "initial.pt", map_location="cpu", weights_only=True)
    fit_days = np.flatnonzero(study.zt.days <= fit["last_fit_delivery_day"])
    study.base_data, study.base_stats = G.scale_inputs(study.zt, study.inputs, fit_days)
    if study.base_stats != bundle["scalers"]["base"]:
        raise ValueError("The replay snapshot does not reproduce the checkpoint scalers")
    source = FIRST_WEATHER_ROOT / "weather_inputs.parquet"
    if wf.sha256(source) != fit["weather_source_sha256"]:
        raise ValueError("Original weather source does not match the shared checkpoint")
    morning = pd.read_parquet(source)
    return study, bundle, morning, snapshot / "zone_features_hourly.parquet"


def reference_weather(study, bundle, panel, days):
    fit_days = np.flatnonzero(np.isin(study.zt.days, panel.loc[panel.delivery_day < START, "delivery_day"]))
    data, stats = augment_inputs(study, panel, fit_days, days)
    for key in ("features", "mean", "std"):
        if stats[key] != bundle["scalers"]["weather"][key]:
            raise ValueError("The six-zone weather differs from the original fit")
    return data, fit_days


def model_from_replay(study, bundle, *, net_load=False):
    extra = len(FEATURES) + int(net_load)
    history, day = study.dimensions
    model = G.build_model(study.cfg, study.zt.zones, study.edges, study.pe, history, day + extra)
    state = bundle["model"].copy()
    if net_load:
        position = model.gru.hidden_size + study.base_data["xday"].shape[-1] + len(FEATURES)
        state["inp.weight"] = pad_projection(state["inp.weight"], position, 1)
    model.load_state_dict(state)
    return model.to(study.dev)


def prediction(study, model, data, days):
    values = G.predict_prices(model, data, study.zt, days, 8, study.cfg["history_window"],
                              study.extra, study.cfg["device"])
    real = (study.zt.slots[days] >= 0).ravel()
    return values.reshape(len(study.zt.zones), -1)[:, real].T.ravel()


def scores(rows, arms, anchor, cohorts, selected):
    result = {}
    for name, cohort in cohorts.items():
        frame = rows.loc[selected & cohort].copy()
        errors = frame[list(arms)].sub(frame.actual, axis=0).abs()
        grouped = errors.groupby(frame.delivery_date)
        daily, counts = grouped.sum(), grouped.size()
        result[name] = {
            "matched_zone_hours": len(frame),
            "mae": {arm: float(errors[arm].mean()) if len(frame) else None for arm in arms},
            "paired_vs_" + anchor: {
                arm: bootstrap.block_bootstrap(daily[arm].to_numpy(), daily[anchor].to_numpy(), counts.to_numpy())
                for arm in arms if arm != anchor and len(daily) >= 7
            },
        }
    return result


def completed_reference(days):
    return pd.concat([pd.read_parquet(REPLAY / "days" / day / "forecast.parquet") for day in days],
                     ignore_index=True)


def swap_lagged_weather(study, data, feature_path, adapter_path):
    adapter = pd.read_parquet(adapter_path)
    filters = [("ts_utc", ">=", adapter.ts_utc.min()), ("ts_utc", "<=", adapter.ts_utc.max())]
    original = pd.read_parquet(feature_path, columns=["ts_utc", "zone", "delivery_date", *WEATHER], filters=filters)
    adapted = replace_weather(original, adapter).sort_values(["ts_utc", "zone"])
    stamps = adapted.ts_utc.drop_duplicates().to_numpy(dtype="datetime64[ns]").view(np.int64)
    hours = np.searchsorted(study.zt.hours, stamps)
    expected_zones = np.tile(study.zt.zones, len(hours))
    if not np.array_equal(study.zt.hours[hours], stamps) or not np.array_equal(adapted.zone, expected_zones):
        raise ValueError("Lagged weather replacement must cover the same hourly grid")
    result = data | {name: data[name].clone() for name in ("hist", "xday")}
    for name, columns, weather_cols in (
        ("hist", G.HISTORY_SETS[study.cfg["history"]], WEATHER),
        ("xday", G.DAY_SETS[study.cfg["day_inputs"]], [f"{col}_asof" for col in WEATHER]),
    ):
        stats = study.base_stats[name]
        for column in weather_cols:
            i = columns.index(column)
            values = adapted[column].to_numpy(np.float32).reshape(len(hours), len(study.zt.zones))
            scaled = (values - np.float32(stats["mean"][i])) / np.float32(stats["std"][i])
            result[name][hours, :, i] = torch.as_tensor(np.nan_to_num(scaled, nan=0.0))
    return result, stamps


def overlap(output, device):
    study, bundle, panel, feature_path = open_replay(device)
    zt = study.zt
    days = np.flatnonzero((zt.days >= START) & (zt.days <= OVERLAP_END))
    panel = panel[panel.delivery_day <= OVERLAP_END]
    data, _ = reference_weather(study, bundle, panel, days)
    geography = json.loads((ROOT / "configs/live_weather_geography.json").read_text())["fingerprint"][:16]
    adapter = ROOT / "runs/live_forecast/zone-weather-validation" / geography / "zone_weighted-weather.parquet"
    alternate, stamps = swap_lagged_weather(study, data, feature_path, adapter)
    if zt.hours[zt.cutoff[days[0]] - study.cfg["history_window"]] < stamps[0]:
        raise ValueError("Overlap is missing adapted GRU history")
    if zt.hours[zt.hours_of(days).max()] > stamps[-1]:
        raise ValueError("Overlap is missing adapted delivery days")
    model = model_from_replay(study, bundle).eval()
    rows = completed_reference(zt.days[days])
    original = prediction(study, model, data, days)
    np.testing.assert_allclose(original, rows.frozen, rtol=5e-5, atol=1e-3)
    rows["original_lagged_weather"] = original
    rows["adapted_lagged_weather"] = prediction(study, model, alternate, days)
    selected = daily_replay.matching_hours(rows)
    cohorts = {"all": True, "six_weather_zones": rows.zone.isin(REGION_ZONES),
               "four_high_error_zones": rows.zone.isin(EXTRA_ZONES),
               "september": rows.delivery_date >= "2026-09-01"}
    arms = ("original_lagged_weather", "adapted_lagged_weather")
    result = {
        "period": [START, OVERLAP_END], "unit": "EUR/MWh", "split": "historical replay overlap",
        "checkpoint_sha256": wf.sha256(REPLAY / "initial.pt"), "adapter_sha256": wf.sha256(adapter),
        "scores": scores(rows, arms, arms[0], cohorts, selected),
    }
    rows.to_parquet(output / "overlap_forecasts.parquet", index=False)
    wf.publish_json(output / "overlap.json", result)
    print(json.dumps(result["scores"]["all"], indent=2), flush=True)


def full_panel(morning, end):
    newer = pd.read_parquet(REPLAY_WEATHER)
    panel = pd.concat([morning, newer], ignore_index=True)
    return panel.loc[panel.delivery_day <= end]


def add_net_load(study, broader, weather, fit_days, test_days, feature_path, capacity_path):
    capacities = json.loads(capacity_path.read_text())["by_zone"]
    by_zone = {zone: row["capacity_mw"] for zone, row in capacities.items() if row["capacity_mw"]}
    capacity_zones = [zone for zone in ALL_ZONES if zone in by_zone and "solar" in by_zone[zone]
                      and {"total_wind", "offshore_wind", "onshore_wind"} & by_zone[zone].keys()]
    if not capacity_zones:
        raise ValueError("No bidding-zone wind and solar capacities")
    wind = {z: c.get("total_wind", c.get("offshore_wind", 0) + c.get("onshore_wind", 0))
            for z, c in by_zone.items()}
    solar = {z: by_zone[z]["solar"] for z in capacity_zones}
    selected = weather.loc[weather.zone.isin(capacity_zones)]
    selected, _ = align_weather(study.zt, selected, np.r_[fit_days, test_days], zones=capacity_zones)
    load = pd.read_parquet(feature_path, columns=["ts_utc", "zone", "load_fc"], filters=[
        ("ts_utc", ">=", selected.ts_utc.min()), ("ts_utc", "<=", selected.ts_utc.max()),
        ("zone", "in", capacity_zones),
    ])
    selected = selected.merge(load, on=["ts_utc", "zone"], validate="one_to_one")
    selected[NET_LOAD] = (selected.load_fc - selected.wind_power_proxy * selected.zone.map(wind)
                          - selected.solar_power_proxy * selected.zone.map(solar))
    selected = selected[np.isfinite(selected[NET_LOAD])]
    fit = selected.loc[selected.delivery_date < START].groupby("zone")[[NET_LOAD]]
    means, scales = fit.mean(), fit.std(ddof=0).replace(0, 1)
    if means.empty:
        raise ValueError("Net load has no finite fit data")
    eligible = selected.loc[selected.zone.isin(means.index)]
    channel = broader["xday"].new_zeros((*broader["xday"].shape[:2], 1))
    put_weather(study.zt, channel, eligible, means, scales, features=(NET_LOAD,))
    data = broader | {"xday": torch.cat((broader["xday"], channel), dim=-1)}
    metadata = {"zones": list(means.index), "missing_capacity": sorted(set(ALL_ZONES) - set(capacity_zones)),
                "missing_fit_load": sorted(set(capacity_zones) - set(means.index)),
                "fit_means": means[NET_LOAD].to_dict(), "fit_scales": scales[NET_LOAD].to_dict(),
                "fit_hours": eligible.loc[eligible.delivery_date < START].groupby("zone").size().to_dict(),
                "test_hours": eligible.loc[eligible.delivery_date >= START].groupby("zone").size().to_dict(),
                "load_note": "Same ENTSO-E day-ahead load as every arm. Historical revision vintages are unverified."}
    return data, metadata


def replay_scores(rows):
    valid = daily_replay.matching_hours(rows) & np.isfinite(rows[list(ARMS)]).all(axis=1)
    cohorts = {
        "all": True, "original_six": rows.zone.isin(REGION_ZONES), "new_four": rows.zone.isin(EXTRA_ZONES),
        "october_november": rows.delivery_date >= "2026-10-01",
        "new_four_october_november": rows.zone.isin(EXTRA_ZONES) & (rows.delivery_date >= "2026-10-01"),
        "prices_at_least_300": rows.actual >= 300,
        **{zone: rows.zone.eq(zone) for zone in ALL_ZONES},
    }
    relative_to_six = scores(rows, ARMS, ARMS[0], cohorts, valid)
    relative_to_ten = scores(rows, ARMS[1:], ARMS[1], cohorts, valid)
    for label, result in relative_to_six.items():
        result["paired_vs_ten_zones"] = relative_to_ten[label]["paired_vs_ten_zones"]
    return relative_to_six


def replay(output, device, broader_path, capacity_path, *, smoke):
    study, bundle, original, feature_path = open_replay(device)
    zt = study.zt
    end = "2026-08-28" if smoke else END
    days = np.flatnonzero((zt.days >= START) & (zt.days <= end))
    calendar = pd.date_range(START, end).strftime("%Y-%m-%d")
    if not np.array_equal(zt.days[days], calendar):
        raise ValueError("The replay dates must match the previous study")
    original = full_panel(original, end)
    control, fit_days = reference_weather(study, bundle, original, days)
    added = pd.read_parquet(broader_path)
    added = added[added.delivery_day <= end]
    for morning_weather, zones in ((original, REGION_ZONES), (added, EXTRA_ZONES)):
        _, missing = align_weather(zt, morning_weather, np.r_[fit_days, days], zones=zones)
        if missing:
            raise ValueError(f"Morning archive for {', '.join(zones)} is missing {missing:,} zone-hours")
    expanded = pd.concat([original, added], ignore_index=True)
    broader, _ = augment_inputs(study, expanded, fit_days, days, zones=ALL_ZONES)
    net, info = add_net_load(study, broader, expanded, fit_days, days, feature_path, capacity_path)
    data = dict(zip(ARMS, (control, broader, net), strict=True))

    warmup = daily_replay.update_days(zt.days, START)
    if daily_replay.label_time(zt.days[warmup[-1]]) >= forecast_origins(zt.days[days[:1]])[0]:
        raise ValueError("Weather warm-up uses a label after the first forecast")
    epochs = 1 if smoke else WARMUP_EPOCHS
    manifest = {
        "seed": SEED, "period": [START, end], "split": "retrospective auction-price replay",
        "unit": "EUR/MWh", "warmup_epochs": epochs, "daily_epochs": 1, "window_days": len(warmup),
        "warmup_period": [zt.days[warmup[0]], zt.days[warmup[-1]]], "learning_rate": LEARNING_RATE,
        "checkpoint_sha256": wf.sha256(REPLAY / "initial.pt"), "feature_sha256": wf.sha256(feature_path),
        "extra_weather_sha256": wf.sha256(broader_path), "capacity_sha256": wf.sha256(capacity_path),
        "original_weather_sha256": wf.sha256(FIRST_WEATHER_ROOT / "weather_inputs.parquet"),
        "original_weather_extension_sha256": wf.sha256(REPLAY_WEATHER),
        "new_weather_sources": sorted(added.source.unique()) if "source" in added else ["ECMWF IFS"],
        "original_weather_zones": list(REGION_ZONES), "added_weather_zones": list(EXTRA_ZONES), "net_load": info,
    }
    marker = output / "manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest:
        raise ValueError("Replay inputs differ from the saved weather study manifest")
    wf.publish_json(marker, manifest)
    models = {arm: model_from_replay(study, bundle, net_load=arm == ARMS[-1]) for arm in ARMS}
    optimizers = {arm: study.optimizer(model, LEARNING_RATE) for arm, model in models.items()}
    for arm, model in models.items():
        path = output / f"{arm}-warmup.pt"
        if path.exists():
            restore(path, model, optimizers[arm], study.dev)
            continue
        print(f"Warm-up {arm} through {zt.days[warmup[-1]]}", flush=True)
        torch.manual_seed(SEED)
        study.fixed_fit(model, data[arm], warmup, SEED, epochs, optimizers[arm])
        wf.publish_checkpoint(path, model, {}, optimizers[arm])

    forecasts = []
    for number, di in enumerate(days, 1):
        day = zt.days[di]
        now = np.array([di])
        folder = output / "days" / day
        folder.mkdir(parents=True, exist_ok=True)
        forecast_path = folder / "forecast.parquet"
        receipt_path = folder / "update.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["forecast_sha256"] != wf.sha256(forecast_path):
                raise ValueError(f"Saved forecast differs from its update receipt for {day}")
            for arm, model in models.items():
                restore(folder / f"{arm}.pt", model, optimizers[arm], study.dev)
            forecasts.append(pd.read_parquet(forecast_path))
            continue

        row = completed_reference([day])
        origin = row.forecast_origin_utc.iloc[0]
        auction = daily_replay.label_time(day)
        if not daily_replay.label_time(zt.days[di - 1]) < origin < auction:
            raise ValueError(f"Invalid order of forecast and auction for {day}")
        keys = ["ts_utc", "zone", "delivery_date", "forecast_origin_utc", "actual"]
        pd.testing.assert_frame_equal(row[keys], wf.forecast_keys(zt, now)[keys])
        for arm, model in models.items():
            row[arm] = prediction(study, model, data[arm], now)
        if not np.isfinite(row[list(ARMS)]).all().all():
            raise ValueError(f"Non-finite forecast on {day}")
        if forecast_path.exists():
            pd.testing.assert_frame_equal(pd.read_parquet(forecast_path), row)
        else:
            part = forecast_path.with_suffix(".partial")
            row.to_parquet(part, index=False)
            part.replace(forecast_path)
        forecasts.append(row)

        latest = daily_replay.update_days(zt.days, day, after_auction=True)
        losses = {}
        for arm, model in models.items():
            torch.manual_seed(SEED + number)
            batches = G.GatherBatches(data[arm], latest, 8, study.cfg["history_window"], shuffle=True, seed=SEED + number)
            losses[arm] = float(train._epoch(model, batches, study.dev, study.extra, study.cfg, optimizers[arm]))
            if not np.isfinite(losses[arm]):
                raise ValueError(f"Non-finite update loss for {arm} on {day}")
            wf.publish_checkpoint(folder / f"{arm}.pt", model, {}, optimizers[arm])
        wf.publish_json(receipt_path, {
            "delivery_day": day, "forecast_origin_utc": origin.isoformat(),
            "assumed_auction_publication_utc": auction.isoformat(),
            "first_update_day": zt.days[latest[0]], "last_update_day": zt.days[latest[-1]],
            "forecast_sha256": wf.sha256(forecast_path), "update_loss": losses,
        })
        print(f"{number}/{len(days)} {day}: saved the three forecasts and applied the auction update", flush=True)
        if number == 1 or number % 7 == 0:
            wf.publish_json(output / "progress.json", {"days": number, "latest_delivery_day": day})
    rows = pd.concat(forecasts, ignore_index=True)
    results = replay_scores(rows)
    wf.publish_json(output / "summary.json", manifest | {"scores": results, "completed_days": len(days)})
    print(json.dumps({key: results[key]["mae"] for key in ("all", "new_four", "october_november")}, indent=2), flush=True)


def restore(path, model, optimizer, device):
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--broader-panel", type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--overlap", action="store_true")
    stage.add_argument("--replay", action="store_true")
    stage.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Run with the ROCm virtual environment and GPU access")
    torch.set_num_threads(4)
    output = args.output / "smoke" if args.smoke else args.output
    output.mkdir(parents=True, exist_ok=True)
    if args.overlap:
        overlap(output, args.device)
    else:
        replay(output, args.device, args.broader_panel or args.output / "gfs/weather_inputs.parquet",
               args.output / "capacity/capacity.json", smoke=args.smoke)


if __name__ == "__main__":
    main()

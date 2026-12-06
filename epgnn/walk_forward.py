"""Compare frozen, expanding and recent fits of the interconnector GAT."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn import bootstrap, train
from epgnn.data import scaling
from epgnn.models import gat_scope
from epgnn.paths import ROOT, dataset_path
from epgnn.pipeline import graphs, tensors
from epgnn.splits import CONFIG as SPLITS, splits

CONFIG = ROOT / "configs/experiments/c3s_gat_interconnects_curves_rolling.yaml"
STRATEGIES = ("frozen", "expanding", "recent")
CORE_ZONES = ("AT", "BE", "CZ", "DE_LU", "FR", "HR", "HU", "NL", "PL", "RO", "SI", "SK")
TZ = "Europe/Brussels"


def study_blocks(days, split="test"):
    first, last = splits()[split]
    starts = pd.date_range(first, last, freq="2MS")
    ends = starts + pd.DateOffset(months=2)
    blocks = {
        start.strftime("%Y-%m"): np.flatnonzero(
            (days >= start.strftime("%Y-%m-%d")) & (days < end.strftime("%Y-%m-%d")) & (days <= last)
        )
        for start, end in zip(starts, ends)
    }
    expected = pd.date_range(first, last).strftime("%Y-%m-%d")
    if any(len(block) == 0 for block in blocks.values()) or not np.array_equal(
        days[np.concatenate(list(blocks.values()))], expected
    ):
        raise ValueError(f"Features must cover every delivery day in the configured {split} period")
    return blocks


def fit_dates(days, fit, first_forecast):
    origin = tensors.forecast_origins(days[[first_forecast]])[0]
    # A delivery day's auction clears on the preceding day. Midnight UTC at the
    # start of the delivery date is a conservative bound under that convention.
    assumed_available = pd.Timestamp(days[fit[-1]], tz="UTC")
    if fit[-1] >= first_forecast or assumed_available >= origin:
        raise ValueError("The refit includes labels unavailable at the first forecast origin")
    return {
        "first_fit_delivery_day": days[fit[0]],
        "last_fit_delivery_day": days[fit[-1]],
        "fit_days": len(fit),
        "latest_assumed_label_available_utc": assumed_available.isoformat(),
        "first_forecast_origin_utc": origin.isoformat(),
    }


def forecast_keys(zt, days):
    slots = zt.slots[days]
    day_position, slot = np.nonzero(slots >= 0)
    hour = slots[day_position, slot]
    ts = pd.to_datetime(zt.hours[hour], unit="ns", utc=True)
    delivery_days = zt.days[days[day_position]]
    if not ts.is_unique or not np.array_equal(ts.tz_convert(TZ).strftime("%Y-%m-%d"), delivery_days):
        raise ValueError("Prediction slots do not match the Brussels delivery-day calendar")
    boundaries = pd.to_datetime(zt.days[days])
    local_starts = boundaries.tz_localize(TZ)
    local_ends = (boundaries + pd.Timedelta(days=1)).tz_localize(TZ)
    counts = (local_ends - local_starts).total_seconds() / 3600
    if not np.array_equal(np.bincount(day_position, minlength=len(days)), counts):
        raise ValueError("Prediction slots omit or duplicate delivery hours")
    zones = zt.zones
    return pd.DataFrame({
        "ts_utc": ts.repeat(len(zones)),
        "zone": np.tile(zones, len(hour)),
        "delivery_date": np.repeat(delivery_days, len(zones)),
        "forecast_origin_utc": tensors.forecast_origins(delivery_days).repeat(len(zones)),
        "actual": zt.price[hour].ravel(),
        "target_valid": zt.has_price[hour].ravel(),
    })


def publish_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def publish_checkpoint(path, model, stats, optimizer=None):
    bundle = {"model": model.state_dict(), "scalers": stats}
    if optimizer is not None:
        bundle["optimizer"] = optimizer.state_dict()
    temporary = path.with_suffix(".partial")
    torch.save(bundle, temporary)
    os.replace(temporary, path)


def train_fixed(model, batches, cfg, epochs, extra, dev, optimizer):
    model.to(dev)
    for epoch in range(1, epochs + 1):
        started = time.monotonic()
        loss = train._epoch(model, batches, dev, extra, cfg, optimizer)
        if not np.isfinite(loss):
            raise ValueError("Non-finite training loss")
        print(f"  epoch {epoch}/{epochs}  train {loss:.4f}  ({time.monotonic() - started:.1f}s)", flush=True)


class Study:
    strategies = STRATEGIES
    initial_fit_epochs = None

    def __init__(self, cfg, output, features_dir, smoke, *, eval_split="test"):
        self.cfg, self.output, self.smoke = cfg, output, smoke
        self.zt, self.inputs, hist_cols, day_cols = gat_scope.load_inputs(
            cfg, features_dir, guard_price_lag24=True
        )
        self.dimensions = len(hist_cols), len(day_cols)
        self.blocks = study_blocks(self.zt.days, eval_split)
        # Check the full calendar, including DST transitions, even in smoke mode.
        for days in self.blocks.values():
            forecast_keys(self.zt, days)
        if smoke:
            self.blocks = {name: days[:8] for name, days in list(self.blocks.items())[:2]}
        self.first_eval = next(iter(self.blocks.values()))[0]
        self.base_fit = self.fit_subset(np.arange(self.first_eval))
        self.dev = train.device(cfg["device"])
        self.edges = graphs.edges_for(cfg["graph"], self.zt.zones)
        self.pe = graphs.laplacian_pe(self.zt.zones, cfg.get("pe_k", 8))
        self.pairs = graphs.spread_pairs(self.zt.zones)
        self.extra = {"spread_pairs": torch.as_tensor(self.pairs, device=self.dev)}
        self.base_data, self.base_stats = gat_scope.scale_inputs(self.zt, self.inputs, self.base_fit)

    def fit_subset(self, days):
        return days[-2:] if self.smoke else days

    def model(self, seed):
        torch.manual_seed(seed)
        return gat_scope.build_model(self.cfg, self.zt.zones, self.edges, self.pe, *self.dimensions).to(self.dev)

    def batches(self, data, days, seed, shuffle=True):
        return gat_scope.GatherBatches(
            data, days, self.cfg["batch_days"], self.cfg["history_window"], shuffle, seed
        )

    def fixed_fit(self, model, data, fit, seed, epochs, optimizer):
        train_fixed(model, self.batches(data, fit, seed), self.cfg, epochs, self.extra, self.dev, optimizer)

    def optimizer(self, model, lr):
        return torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=self.cfg.get("weight_decay", 0.0)
        )

    def select_epochs(self, seed, directory):
        marker = directory / "selection.json"
        if marker.exists():
            return json.loads(marker.read_text())["best_epoch"]
        fit = self.fit_subset(np.concatenate([self.zt.day_indices(sp) for sp in self.cfg["fit_splits"]]))
        calibration = self.fit_subset(self.zt.day_indices("val"))
        training_dates = fit_dates(self.zt.days, fit, calibration[0])
        validation_dates = fit_dates(self.zt.days, calibration, self.first_eval)
        print(f"Seed {seed} epoch selection", flush=True)
        data, _ = gat_scope.scale_inputs(self.zt, self.inputs, fit)
        model = self.model(seed)
        cfg = self.cfg | {"epochs": 1} if self.smoke else self.cfg
        info = train.fit(
            model, self.batches(data, fit, seed), self.batches(data, calibration, seed, False),
            cfg, self.extra,
        )
        if info["best_epoch"] < 1:
            raise ValueError("No finite calibration loss")
        publish_json(marker, info | {"fit": training_dates, "calibration": validation_dates})
        return info["best_epoch"]

    def predict(self, model, data, days, directory, info):
        frame = forecast_keys(self.zt, days)
        values = gat_scope.predict_prices(
            model, data, self.zt, days, self.cfg["batch_days"], self.cfg["history_window"],
            self.extra, self.cfg["device"],
        )
        frame["prediction"] = values.transpose(1, 2, 0)[self.zt.slots[days] >= 0].ravel()
        if not np.isfinite(frame["prediction"]).all():
            raise ValueError("Missing or non-finite predictions on real delivery hours")
        temporary = directory / "predictions.partial"
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, directory / "predictions.parquet")
        publish_json(directory / "result.json", info)

    def run_seed(self, seed):
        directory = self.output / f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        base_path = directory / "base.pt"
        base_exists = base_path.is_file()
        if not base_exists or "expanding" in self.strategies:
            epochs = self.initial_fit_epochs if self.initial_fit_epochs is not None else self.select_epochs(seed, directory)
        frozen = self.model(seed)
        if base_exists:
            frozen.load_state_dict(torch.load(base_path, map_location=self.dev, weights_only=True)["model"])
        else:
            dates = fit_dates(self.zt.days, self.base_fit, self.first_eval)
            print(f"Seed {seed} common checkpoint through {dates['last_fit_delivery_day']}", flush=True)
            started = time.monotonic()
            self.fixed_fit(frozen, self.base_data, self.base_fit, seed, epochs, self.optimizer(frozen, self.cfg["lr"]))
            publish_json(directory / "base.json", dates | {"fit_epochs": epochs, "fit_seconds": time.monotonic() - started})
            publish_checkpoint(base_path, frozen, self.base_stats)

        recent_path = base_path
        previous_start = self.first_eval
        for number, (name, days) in enumerate(self.blocks.items()):
            for strategy in self.strategies:
                part = directory / strategy / name
                part.mkdir(parents=True, exist_ok=True)
                checkpoint = base_path if strategy == "frozen" or number == 0 else part / "model.pt"
                if (part / "result.json").exists():
                    if not checkpoint.is_file() or not (part / "predictions.parquet").is_file():
                        raise ValueError(f"Incomplete published block at {part}")
                else:
                    print(f"Seed {seed} {strategy} {name}", flush=True)
                    model, data, fit, seconds = frozen, self.base_data, self.base_fit, 0.0
                    if checkpoint != base_path:
                        started = time.monotonic()
                        model = self.model(seed)
                        if strategy == "expanding":
                            fit = self.fit_subset(np.arange(days[0]))
                            fit_dates(self.zt.days, fit, days[0])
                            data, stats = gat_scope.scale_inputs(self.zt, self.inputs, fit)
                            optimizer = self.optimizer(model, self.cfg["lr"])
                            self.fixed_fit(model, data, fit, seed, epochs, optimizer)
                            publish_checkpoint(checkpoint, model, stats)
                        else:
                            fit = self.fit_subset(np.arange(previous_start, days[0]))
                            fit_dates(self.zt.days, fit, days[0])
                            previous = torch.load(recent_path, map_location=self.dev, weights_only=True)
                            model.load_state_dict(previous["model"])
                            rolling = self.cfg["rolling"]
                            optimizer = self.optimizer(model, rolling["lr"])
                            if "optimizer" in previous:
                                optimizer.load_state_dict(previous["optimizer"])
                            update_seed = seed * 1000 + number
                            torch.manual_seed(update_seed)
                            self.fixed_fit(model, data, fit, update_seed, rolling["epochs"], optimizer)
                            publish_checkpoint(checkpoint, model, self.base_stats, optimizer)
                        seconds = time.monotonic() - started
                    info = fit_dates(self.zt.days, fit, days[0]) | {
                        "strategy": strategy,
                        "seed": seed,
                        "block": name,
                        "first_delivery_day": self.zt.days[days[0]],
                        "last_delivery_day": self.zt.days[days[-1]],
                        "checkpoint": str(checkpoint.relative_to(directory)),
                        "update_seconds": seconds,
                    }
                    self.predict(model, data, days, part, info)
                    del model, data
                if strategy == "recent":
                    recent_path = checkpoint
            previous_start = days[0]


def errors(frame, pairs, zones):
    valid = frame.target_valid.to_numpy().reshape(-1, len(zones))
    prediction = frame.prediction.to_numpy().reshape(valid.shape)
    actual = frame.actual.to_numpy().reshape(valid.shape)
    if not np.isfinite(prediction).all() or not np.isfinite(actual[valid]).all():
        raise ValueError("Invalid prices in the scored prediction grid")
    error = np.where(valid, np.abs(prediction.astype(float) - actual), 0)
    core = np.isin(zones, CORE_ZONES)
    idx_a, idx_b = pairs[:, core[pairs].all(axis=0)]
    spread_mask = valid[:, idx_a] & valid[:, idx_b]
    spread = (prediction[:, idx_a] - prediction[:, idx_b]) - (actual[:, idx_a] - actual[:, idx_b])
    totals = np.array([
        (error.sum(), valid.sum()),
        (error[:, core].sum(), valid[:, core].sum()),
        (np.abs(spread[spread_mask]).sum(dtype=float), spread_mask.sum()),
    ])
    return totals, error.ravel()


def scores(totals):
    return {metric: float(total / count) if count else None
            for metric, (total, count) in zip(("mae", "core_mae", "core_spread_mae"), totals)}


def report(study, seeds):
    rows, full, series, daily_counts = [], defaultdict(list), defaultdict(list), []
    for number, (name, days) in enumerate(study.blocks.items()):
        expected = forecast_keys(study.zt, days)
        day_index = pd.Categorical(expected.delivery_date, categories=study.zt.days[days]).codes
        if number:
            daily_counts.extend(np.bincount(day_index, expected.target_valid, minlength=len(days)).tolist())
        for strategy in study.strategies:
            totals, daily, durations = [], [], []
            for seed in seeds:
                directory = study.output / f"seed_{seed}" / strategy / name
                frame = pd.read_parquet(directory / "predictions.parquet")
                pd.testing.assert_frame_equal(frame.drop(columns="prediction"), expected)
                stats, error = errors(frame, study.pairs, study.zt.zones)
                totals.append(stats)
                daily.append(np.bincount(day_index, error, minlength=len(days)))
                durations.append(json.loads((directory / "result.json").read_text())["update_seconds"])
            mean = np.mean(totals, axis=0)
            full[strategy].append(mean)
            rows.append({"block": name, "strategy": strategy, **scores(mean),
                         "target_count": int(mean[0, 1]), "mean_update_seconds": float(np.mean(durations))})
            if number:
                series[strategy].extend(np.mean(daily, axis=0).tolist())

    frame = pd.DataFrame(rows)
    temporary = study.output / "per_block.partial"
    frame.to_csv(temporary, index=False)
    os.replace(temporary, study.output / "per_block.csv")
    comparisons = {
        f"{a}_minus_{b}": bootstrap.block_bootstrap(
            np.asarray(series[a]), np.asarray(series[b]), np.asarray(daily_counts)
        )
        for a, b in itertools.combinations((name for name in ("recent", "expanding", "frozen")
                                           if name in study.strategies), 2)
    }
    publish_json(study.output / "summary.json", {
        "seeds": seeds,
        "pooled": {name: scores(np.sum(values, axis=0)) for name, values in full.items()},
        "after_first_block": {name: scores(np.sum(values[1:], axis=0)) for name, values in full.items()},
        "mean_setup_fit_seconds": float(np.mean([
            json.loads((study.output / f"seed_{seed}" / "base.json").read_text())["fit_seconds"]
            for seed in seeds
        ])),
        "paired_comparisons_after_first_block": comparisons,
    })


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/skl_two_month_walk_forward")
    parser.add_argument("--device", default="cuda", help="Use --device cpu on machines without a GPU")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, help="Run a single seed")
    parser.add_argument("--max-epochs", type=int, help="Maximum epochs during validation-based epoch selection")
    parser.add_argument("--patience", type=int, help="Stop selection after this many epochs without validation loss improvement")
    parser.add_argument("--refit-epochs", type=int, help="Reuse a chosen epoch count and skip validation-based epoch selection")
    parser.add_argument("--recent-only", action="store_true", help="Evaluate only the recent-window strategy")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--smoke", action="store_true", help="One seed with small slices of the first two blocks")
    scope.add_argument("--pilot", action="store_true", help="One seed and one expanding-fit epoch over the full calendar")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.max_epochs, args.patience, args.refit_epochs)):
        parser.error("Epoch limits and patience must be positive")
    if args.refit_epochs is not None and (args.max_epochs is not None or args.patience is not None or args.pilot):
        parser.error("--refit-epochs cannot be combined with epoch selection options or --pilot")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm is unavailable. Use a GPU-enabled session or pass --device cpu.")
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load(CONFIG.read_text()) | {"device": args.device}
    if args.max_epochs is not None:
        cfg["epochs"] = args.max_epochs
    if args.patience is not None:
        cfg["patience"] = args.patience
    if args.smoke:
        cfg["batch_days"] = 2
    if args.pilot:
        cfg["epochs"] = 1
    seeds = [args.seed] if args.seed is not None else [0] if args.smoke or args.pilot else [0, 1, 2]
    mode = "smoke" if args.smoke else "pilot" if args.pilot else "full"
    output = args.output / mode
    features_dir = args.features_dir.resolve()
    edge_file = dataset_path("zone_edges_hourly", "zone_edges_hourly.parquet")
    files = [CONFIG, SPLITS, features_dir / "zone_features_hourly.parquet", edge_file]
    files.extend(Path(module.__file__) for module in (gat_scope, tensors, graphs, train, scaling, bootstrap))
    files.append(Path(__file__))
    native_rocm = args.device.startswith("cuda") and torch.version.hip is not None
    manifest = {"config": cfg, "hashes": {path.name: sha256(path) for path in files},
                "mode": mode, "seeds": seeds, "torch": str(torch.__version__), "threads": args.threads,
                "native_rocm": native_rocm,
                "price_label_timing": "Day-ahead auction on the preceding day. Historical vintages unverified.",
                "guard_price_lag24": True}
    if args.recent_only:
        manifest["strategies"] = ["recent"]
    if args.refit_epochs is not None:
        manifest["refit_epochs"] = args.refit_epochs
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        marker = output / "manifest.json"
        if marker.exists() and json.loads(marker.read_text()) != manifest:
            parser.error("This output directory belongs to a different run. Use a new --output path.")
        publish_json(marker, manifest)
        study = Study(cfg, output, features_dir, args.smoke)
        if args.recent_only:
            study.strategies = ("recent",)
        study.initial_fit_epochs = args.refit_epochs
        # The fused MIOpen GRU failed CPU parity checks on shuffled day batches.
        with torch.backends.cudnn.flags(enabled=False) if native_rocm else nullcontext():
            for seed in seeds:
                study.run_seed(seed)
        report(study, seeds)
    print(f"Results written to {output}", flush=True)


if __name__ == "__main__":
    main()

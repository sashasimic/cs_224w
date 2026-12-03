"""Compare real-only and simulated-price GATs with fixed and two-month fits."""

import argparse
import fcntl
import json
import math
import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn import bootstrap, synthetic_prices, train, walk_forward as wf
from epgnn.data.scaling import ZScaler, residual_target, to_asinh
from epgnn.models import gat_scope
from epgnn.paths import ROOT, dataset_path
from epgnn.pipeline import graphs, tensors
from epgnn.splits import splits

OUTPUT = ROOT / "runs/augmentation_study"
RATIO = 0.10
CASES = ("real_fixed", "sim_fixed", "real_rolling", "sim_rolling")
CALENDAR = ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos")
PATH_DAYS = 14


def model_config(device):
    return yaml.safe_load(wf.CONFIG.read_text()) | {
        "device": device, "history": ["price"], "day_inputs": ["price_lag24", "price_lag168", *CALENDAR],
    }


def simulation_count(n_real, ratio, mode):
    """The ratio is the share of synthetic windows in the final mixture."""
    return round(n_real * ratio / (1 - ratio)) if mode == "add" else round(n_real * ratio)


def shift_days(paths, lag):
    lagged = np.full_like(paths, np.nan)
    lagged[:, lag:] = paths[:, :-lag]
    return lagged


def scaled(values, stats):
    scaler = ZScaler()
    scaler.mean = np.asarray(stats["mean"], dtype=np.float32)
    scaler.std = np.asarray(stats["std"], dtype=np.float32)
    return torch.from_numpy(scaler.transform(values))


def scenario_inputs(paths, calendar, cutoff_offset, window, stats):
    n_paths, n_days, hours, n_zones = paths.shape
    lag24, lag168 = shift_days(paths, 1), shift_days(paths, 7)
    curves = np.concatenate([to_asinh(shift_days(paths, lag)) for lag in gat_scope.CURVE_LAGS], axis=2)
    curves = curves.transpose(0, 1, 3, 2).reshape(n_paths * n_days, n_zones, -1)
    slots = np.full((n_paths * n_days, tensors.H), -1, dtype=np.int64)
    slots[:, :hours] = np.arange(paths.size // n_zones).reshape(-1, hours)
    cutoff = slots[:, 0] + cutoff_offset.ravel()
    first_hour = np.repeat(slots[::n_days, 0], n_days)
    inside_path = cutoff - window + 1 >= first_hour
    target = residual_target(paths, lag168)
    mask = np.isfinite(target).reshape(-1, n_zones)
    data = {
        "slots": slots,
        "cutoff": cutoff,
        "hist": scaled(paths.reshape(-1, n_zones, 1), stats["hist"]),
        "xday": scaled(
            np.concatenate((lag24[..., None], lag168[..., None], calendar), axis=-1).reshape(
                -1, n_zones, 2 + len(CALENDAR)
            ),
            stats["xday"],
        ),
        "curves": scaled(curves, stats["curves"]),
        "target": torch.from_numpy(np.nan_to_num(target.reshape(-1, n_zones))),
        "mask": torch.from_numpy(mask),
    }
    valid_days = inside_path & (np.arange(n_paths * n_days) % n_days >= max(gat_scope.CURVE_LAGS))
    return data, np.flatnonzero(valid_days)


class MixedWindows:
    """Replace a fixed share of whole days each epoch at the same update budget."""

    def __init__(self, real, simulated, seed, ratio=RATIO, mode="replace"):
        self.real = real
        self.simulated = simulated
        self.rng = np.random.default_rng(seed)
        self.sample_rng = np.random.default_rng(seed + 1)
        self.simulated_count = simulation_count(len(real.days), ratio, mode)
        if len(simulated.days) < self.simulated_count or self.simulated_count < 1:
            raise ValueError("Insufficient training windows for the requested augmentation")

    def __iter__(self):
        replace_at = np.sort(self.rng.choice(len(self.real.days), self.simulated_count, replace=False))
        days = self.sample_rng.permutation(self.simulated.days)[:self.simulated_count]
        offset, current = 0, 0
        for batch in self.real:
            stop = offset + len(batch["hist"])
            next_position = int(np.searchsorted(replace_at, stop))
            if current < next_position:
                rows = replace_at[current:next_position] - offset
                replacements = self.simulated.batch(days[current:next_position])
                for key in batch:
                    batch[key][rows] = replacements[key]
            current, offset = next_position, stop
            yield batch


class AddedWindows(MixedWindows):
    """Keep each real day and interleave extra whole simulated days."""

    def __init__(self, real, simulated, seed, ratio=RATIO):
        super().__init__(real, simulated, seed, ratio, mode="add")

    def __iter__(self):
        n_real = len(self.real.days)
        real_days = self.real.rng.permutation(self.real.days)
        simulated_days = self.sample_rng.permutation(self.simulated.days)[:self.simulated_count]
        order = self.rng.permutation(n_real + self.simulated_count)
        for start in range(0, len(order), self.real.b):
            chunk = order[start:start + self.real.b]
            real_rows = np.flatnonzero(chunk < n_real)
            simulated_rows = np.flatnonzero(chunk >= n_real)
            batches, rows = [], []
            if len(real_rows):
                batches.append(self.real.batch(real_days[chunk[real_rows]]))
                rows.append(real_rows)
            if len(simulated_rows):
                batches.append(self.simulated.batch(simulated_days[chunk[simulated_rows] - n_real]))
                rows.append(simulated_rows)
            if len(batches) == 1:
                yield batches[0]
            else:
                restore = np.argsort(np.concatenate(rows))
                yield {key: torch.cat([batch[key] for batch in batches])[restore] for key in batches[0]}


class Study(wf.Study):
    def __init__(self, cfg, output, features_dir, smoke, *, ratio=RATIO, mode="replace", first_split="test"):
        super().__init__(cfg, output, features_dir, smoke)
        self.ratio, self.mode = ratio, mode
        if first_split == "val":
            self.first_eval = self.zt.day_indices("val")[0]
            self.base_fit = self.fit_subset(np.arange(self.first_eval))
        self.dates, self.regular, prices = synthetic_prices.calendar(self.zt)
        roster_end = pd.Timestamp(splits()["train"][1])
        span = self.regular & (self.dates <= roster_end) & (self.dates > roster_end - pd.DateOffset(years=2))
        roster = np.isfinite(prices[span]).mean(axis=(0, 1)) >= synthetic_prices.ROSTER_COVERAGE
        if roster.sum() < 2:
            raise ValueError("The training partition has fewer than two well-observed zones")
        self.prices = prices[:, :, roster]
        zones = [zone for zone, keep in zip(self.zt.zones, roster, strict=True) if keep]
        self.zt = replace(self.zt, zones=zones, price=self.zt.price[:, roster], base=self.zt.base[:, roster],
                          has_price=self.zt.has_price[:, roster])
        for name in ("hist", "xday", "target", "mask", "curves"):
            self.inputs[name] = self.inputs[name][:, roster]
        self.edges = graphs.edges_for(cfg["graph"], zones)
        self.pe = graphs.laplacian_pe(zones, cfg.get("pe_k", 8))
        self.pairs = graphs.spread_pairs(zones)
        self.extra = {"spread_pairs": torch.as_tensor(self.pairs, device=self.dev)}
        self.base_data, self.base_stats = gat_scope.scale_inputs(self.zt, self.inputs, self.base_fit)

    def fit_subset(self, days):
        return days[-20:] if self.smoke else days

    def simulate(self, fit, seed, required_windows, *, source="mean_reverting", stress=False):
        end = self.dates[fit[-1]]
        begin = (pd.Timestamp(synthetic_prices.TRAIN_START) if stress
                 else end - pd.DateOffset(years=2) + pd.Timedelta(days=1))
        prior = (self.dates >= begin) & (self.dates <= end)
        model = synthetic_prices.Simulator(self.prices[prior], self.dates[prior], PATH_DAYS)
        fit_calendar = self.regular & (self.dates >= self.dates[fit[0]]) & (self.dates <= end)
        starts = synthetic_prices.window_starts(fit_calendar, PATH_DAYS)
        if not len(starts):
            raise ValueError("The fit window has no regular fourteen-day scenario calendars")
        rng = np.random.default_rng(seed + 100_000)
        path_count = max(8, math.ceil(required_windows / 6))
        at = rng.choice(starts, size=path_count, replace=True)
        day_grid = at[:, None] + np.arange(PATH_DAYS)
        method = synthetic_prices.METHODS.index(source)
        paths = np.stack([model.sample(rng, self.dates[days], stress=stress)[0][method] for days in day_grid])
        slots = self.zt.slots[day_grid, :24]
        cyc = self.inputs["xday"][slots, :, 2:]
        offsets = self.zt.cutoff[day_grid] - slots[..., 0]
        data, days = scenario_inputs(paths, cyc, offsets, self.cfg["history_window"], self.base_stats)
        return self.batches(data, days, seed, False), {
            "first_donor_day": model.dates[0].date().isoformat(),
            "last_donor_day": model.dates[-1].date().isoformat(),
            "scenario_paths": path_count,
            "eligible_simulated_windows": len(days),
        }

    def fit_stage(self, model, fit, first, seed, epochs, optimizer, augmented, checkpoint, simulation=None):
        info = wf.fit_dates(self.zt.days, fit, first)
        batches = self.batches(self.base_data, fit, seed)
        mix_count = simulation_count(len(fit), self.ratio, self.mode) if augmented else 0
        if mix_count:
            simulated, provenance = simulation if simulation is not None else self.simulate(fit, seed, mix_count)
            mixer = AddedWindows if self.mode == "add" else MixedWindows
            batches = mixer(batches, simulated, seed + 200_000, self.ratio)
            info |= provenance
        real_count = len(fit) if self.mode == "add" else len(fit) - mix_count
        windows = real_count + mix_count
        info |= {"epochs": epochs, "training_windows_per_epoch": windows,
                 "real_windows_per_epoch": real_count, "simulated_windows_per_epoch": mix_count,
                 "training_steps_per_epoch": math.ceil(windows / self.cfg["batch_days"])}
        if info.get("sample_source") == "real_replay":
            info |= {"real_windows_per_epoch": windows, "simulated_windows_per_epoch": 0,
                     "replayed_windows_per_epoch": mix_count}
        wf.train_fixed(model, batches, self.cfg, epochs, self.extra, self.dev, optimizer)
        wf.publish_json(checkpoint.with_suffix(".json"), info)
        wf.publish_checkpoint(checkpoint, model, self.base_stats, optimizer)

    def run_seed(self, seed):
        directory = self.output / f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        epochs = self.select_epochs(seed, directory)
        for kind in ("real", "sim"):
            augmented = kind == "sim"
            checkpoint = directory / f"{kind}_base.pt"
            fixed = self.model(seed)
            if checkpoint.exists():
                fixed.load_state_dict(torch.load(checkpoint, map_location=self.dev, weights_only=True)["model"])
            else:
                print(f"Seed {seed} {kind} initial fit", flush=True)
                self.fit_stage(fixed, self.base_fit, self.first_eval, seed, epochs,
                               self.optimizer(fixed, self.cfg["lr"]), augmented, checkpoint)
            rolling_path = checkpoint
            previous_start = self.first_eval
            for i, (block, days) in enumerate(self.blocks.items()):
                fixed_folder = directory / f"{kind}_fixed" / block
                rolling_folder = directory / f"{kind}_rolling" / block
                for folder in (fixed_folder, rolling_folder):
                    folder.mkdir(parents=True, exist_ok=True)
                if not (fixed_folder / "result.json").exists():
                    self.predict(fixed, self.base_data, days, fixed_folder,
                                 {"checkpoint": str(checkpoint.relative_to(directory))})
                if i:
                    fit = self.fit_subset(np.arange(previous_start, days[0]))
                    updated = rolling_folder / "model.pt"
                    rolling = self.model(seed)
                    if not updated.exists():
                        print(f"Seed {seed} {kind} update for {block}", flush=True)
                        source = torch.load(rolling_path, map_location=self.dev, weights_only=True)
                        rolling.load_state_dict(source["model"])
                        recipe = self.cfg["rolling"]
                        optimizer = self.optimizer(rolling, recipe["lr"])
                        if i > 1:
                            optimizer.load_state_dict(source["optimizer"])
                        update_seed = seed * 1000 + i
                        torch.manual_seed(update_seed)
                        self.fit_stage(rolling, fit, days[0], update_seed, recipe["epochs"],
                                       optimizer, augmented, updated)
                    elif not (rolling_folder / "result.json").exists():
                        rolling.load_state_dict(torch.load(updated, map_location=self.dev, weights_only=True)["model"])
                    rolling_path = updated
                else:
                    rolling = fixed
                if not (rolling_folder / "result.json").exists():
                    self.predict(rolling, self.base_data, days, rolling_folder,
                                 {"checkpoint": str(rolling_path.relative_to(directory))})
                previous_start = days[0]


def report(study, seeds):
    pooled = {name: np.zeros((3, 2)) for name in CASES}
    updated = {name: [] for name in CASES}
    counts, rows = [], []
    for i, (block, days) in enumerate(study.blocks.items()):
        expected = wf.forecast_keys(study.zt, days)
        day = pd.Categorical(expected.delivery_date, categories=study.zt.days[days]).codes
        if i:
            counts.extend(np.bincount(day, expected.target_valid, minlength=len(days)))
        for case in CASES:
            totals, by_day = [], []
            for seed in seeds:
                file = study.output / f"seed_{seed}" / case / block / "predictions.parquet"
                prediction = pd.read_parquet(file)
                pd.testing.assert_frame_equal(prediction.drop(columns="prediction"), expected)
                errors, hourly = wf.errors(prediction, study.pairs, study.zt.zones)
                totals.append(errors)
                by_day.append(np.bincount(day, hourly, minlength=len(days)))
            total = np.mean(totals, axis=0)
            pooled[case] += total
            if i:
                updated[case].extend(np.mean(by_day, axis=0))
            rows.append({"block": block, "case": case, **wf.scores(total),
                         "target_count": int(total[0, 1])})
    updated = {case: np.asarray(values) for case, values in updated.items()}
    paired = (("sim_fixed", "real_fixed"), ("sim_rolling", "real_rolling"),
              ("real_rolling", "real_fixed"), ("sim_rolling", "sim_fixed"), ("sim_rolling", "real_fixed"))
    counts = np.asarray(counts)
    contrasts = {
        f"{a}_minus_{b}": bootstrap.block_bootstrap(updated[a], updated[b], counts) for a, b in paired
    }
    interaction = bootstrap.block_bootstrap(
        updated["sim_rolling"] + updated["real_fixed"],
        updated["real_rolling"] + updated["sim_fixed"], counts,
    )
    summary = {
        "seeds": seeds, "zones": study.zt.zones, "simulation_window_ratio": study.ratio,
        "augmentation_mode": study.mode,
        "target_count": int(pooled["real_fixed"][0, 1]),
        "pooled": {name: wf.scores(total) for name, total in pooled.items()},
        "comparisons_after_first_update": contrasts,
        "interaction_after_first_update": {"delta": interaction["delta"], "ci95": interaction["ci95"]},
    }
    temporary = study.output / "per_block.partial"
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, study.output / "per_block.csv")
    wf.publish_json(study.output / "summary.json", summary)
    print(json.dumps(summary["pooled"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--simulation-share", type=float, default=RATIO)
    parser.add_argument("--augmentation-mode", choices=("replace", "add"), default="replace")
    parser.add_argument("--selection-file", type=Path, help="Use the winning mix from a validation grid")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm unavailable")
    cfg = model_config(args.device)
    ratio, mixing = args.simulation_share, args.augmentation_mode
    if args.selection_file:
        grid = json.loads(args.selection_file.read_text())
        if not args.smoke and grid["validation_period"] != list(splits()["val"]):
            parser.error("Selection must use the full real validation year")
        selection = grid["selected_augmentation"]
        ratio, mixing = selection["simulation_share"], selection["mode"]
    if not 0 < ratio < 1 or mixing not in ("replace", "add"):
        parser.error("The augmentation mix must use add or replace with a share between zero and one")
    if args.pilot or args.smoke:
        cfg["epochs"] = 1
    seeds = [0] if args.smoke or args.pilot else [0, 1, 2]
    output = args.output / ("smoke" if args.smoke else "pilot" if args.pilot else "full")
    output.mkdir(parents=True, exist_ok=True)
    edge_file = dataset_path("zone_edges_hourly", "zone_edges_hourly.parquet")
    sources = [wf.CONFIG, wf.SPLITS, args.features_dir / "zone_features_hourly.parquet", edge_file, Path(__file__)]
    if args.selection_file:
        sources.append(args.selection_file)
    sources.extend(Path(mod.__file__) for mod in (gat_scope, tensors, wf, train, synthetic_prices))
    native_rocm = args.device.startswith("cuda") and torch.version.hip is not None
    manifest = {"settings": cfg, "seeds": seeds, "ratio": ratio, "augmentation_mode": mixing, "threads": args.threads,
                "native_rocm": native_rocm, "torch": str(torch.__version__),
                "source_sha256": {p.name: wf.sha256(p) for p in sources}}
    torch.set_num_threads(args.threads)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = output / "manifest.json"
        if marker.exists() and json.loads(marker.read_text()) != manifest:
            parser.error("Output belongs to another run. Choose a new --output directory.")
        wf.publish_json(marker, manifest)
        study = Study(cfg, output, args.features_dir, args.smoke, ratio=ratio, mode=mixing)
        with torch.backends.cudnn.flags(enabled=False) if native_rocm else nullcontext():
            for seed in seeds:
                study.run_seed(seed)
        report(study, seeds)
    print(f"Saved to {output}", flush=True)


if __name__ == "__main__":
    main()

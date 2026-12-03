"""Compare JAO representations and bootstrap augmentation with full GAT inputs."""

import argparse
import fcntl
import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn import augmentation_study as aug, synthetic_prices as synth, walk_forward as wf
from epgnn.data.scaling import residual_target, to_asinh
from epgnn.experiment_scores import score
from epgnn.models import gat_constraints, gat_scope
from epgnn.paths import ROOT
from epgnn.pipeline import tensors
from epgnn.splits import splits


OUTPUT = ROOT / "runs/rich_input_ablation"
REFERENCE = ROOT / "runs/skl_two_month_walk_forward_gpu/full"
CONSTRAINTS_CONFIG = ROOT / "configs/experiments/c4s_gat_interconnects_constraints_rolling.yaml"
SUMMARIES_CONFIG = ROOT / "configs/experiments/c4s_gat_interconnects_jao_rolling.yaml"
VARIANTS = {
    "constraints": (True, None),
    "bootstrap": (False, "bootstrap"),
    "bootstrap_constraints": (True, "bootstrap"),
}
COMPARISONS = (
    ("constraints", "baseline"), ("bootstrap", "baseline"),
    ("bootstrap_constraints", "bootstrap"), ("bootstrap_constraints", "constraints"),
    ("bootstrap_constraints", "baseline"),
)
FOLLOWUP_COMPARISONS = (
    ("jao_summaries", "baseline"), ("jao_summaries", "constraints"),
    ("real_replay", "baseline"), ("bootstrap", "real_replay"),
)
SHARE = 0.20


class Study(wf.Study):
    strategies = ("recent",)

    def __init__(self, cfg, output, features_dir, smoke, reference, constraints_file, auxiliary):
        super().__init__(cfg, output, features_dir, smoke)
        self.reference = reference
        self.auxiliary = auxiliary
        self.ext = None
        if "constraints" in cfg:
            self.ext = gat_constraints.Extension(cfg)
            self.inputs["constraint_rows"] = self.ext.load(self.zt, constraints_file)
            self.base_data["constraint_rows"] = self.inputs["constraint_rows"]
        if auxiliary == "bootstrap":
            self.dates, self.regular, self.prices = synth.calendar(self.zt)
            end = pd.Timestamp(splits()["train"][1])
            span = self.regular & (self.dates <= end) & (self.dates > end - pd.DateOffset(years=2))
            self.roster = np.isfinite(self.prices[span]).mean(axis=(0, 1)) >= synth.ROSTER_COVERAGE
            self.calendar_columns = [gat_scope.DAY_SETS[cfg["day_inputs"]].index(c) for c in aug.CALENDAR]
            print(f"  bootstrap price targets: {self.roster.sum()} of {len(self.roster)} zones", flush=True)

    def fit_subset(self, days):
        return days[-28:] if self.smoke else days

    def model(self, seed):
        torch.manual_seed(seed)
        n_hist, n_day = self.dimensions
        return gat_scope.build_model(
            self.cfg, self.zt.zones, self.edges, self.pe, n_hist,
            n_day + int(self.ext is not None), self.ext,
        ).to(self.dev)

    def select_epochs(self, seed, directory):
        if self.smoke:
            return super().select_epochs(seed, directory)
        selection = json.loads((self.reference / f"seed_{seed}/selection.json").read_text())
        wf.publish_json(directory / "selection.json", selection)
        return selection["best_epoch"]

    def simulated_batches(self, fit, seed, count):
        end = self.dates[fit[-1]]
        prior = (self.dates > end - pd.DateOffset(years=2)) & (self.dates <= end)
        prior_days = np.flatnonzero(prior)
        simulator = synth.Simulator(self.prices[prior][:, :, self.roster], self.dates[prior], aug.PATH_DAYS)
        starts = synth.window_starts(self.regular & np.isin(np.arange(len(self.dates)), fit), aug.PATH_DAYS)
        if not len(starts):
            raise ValueError("No regular fourteen-day scenario calendars in the fit window")
        rng = np.random.default_rng(seed + 100_000)
        # The 168-hour history and forecast cutoff leave six usable days in a fourteen-day path.
        sample_days = rng.choice(starts, size=max(8, math.ceil(count / 6)), replace=True)
        scenario = sample_days[:, None] + np.arange(aug.PATH_DAYS)
        samples = [simulator.sample_block(rng, self.dates[days]) for days in scenario]
        donor_starts = prior_days[[start for _, start in samples]]
        donors = donor_starts[:, None] + np.arange(aug.PATH_DAYS)
        if donors.max() > fit[-1]:
            raise ValueError("Bootstrap donor extends beyond the fit window")
        prices = self.prices[donors].copy()
        simulated = np.stack([path for path, _ in samples])
        is_copy = np.isclose(simulated, prices[..., self.roster], atol=1e-4, rtol=1e-6).all(axis=(2, 3))
        prices[..., self.roster] = simulated

        donor_slots = self.zt.slots[donors, :24]
        scenario_slots = self.zt.slots[scenario, :24]
        slots = np.full((donors.size, tensors.H), -1, dtype=np.int64)
        slots[:, :24] = np.arange(donor_slots.size).reshape(-1, 24)
        cutoff = slots[:, 0] + (self.zt.cutoff[donors] - donor_slots[..., 0]).ravel()
        first_hour = np.repeat(slots[::aug.PATH_DAYS, 0], aug.PATH_DAYS)
        warm_history = cutoff - self.cfg["history_window"] + 1 >= first_hour
        warm_curves = np.arange(donors.size) % aug.PATH_DAYS >= max(gat_scope.CURVE_LAGS)
        valid_days = np.flatnonzero(warm_history & warm_curves)

        lag24, lag168 = aug.shift_days(prices, 1), aug.shift_days(prices, 7)
        target = residual_target(prices, lag168)
        hist = self.inputs["hist"][donor_slots]
        xday = self.inputs["xday"][donor_slots]
        hist[..., 0], hist[..., 1] = lag24, lag168
        xday[..., 0], xday[..., 1] = lag24, lag168
        xday[..., self.calendar_columns] = self.inputs["xday"][scenario_slots][..., self.calendar_columns]
        curves = np.concatenate([to_asinh(aug.shift_days(prices, lag)) for lag in gat_scope.CURVE_LAGS], axis=2)
        zones = len(self.zt.zones)
        data = {
            "slots": slots,
            "cutoff": cutoff,
            "hist": aug.scaled(hist.reshape(-1, zones, hist.shape[-1]), self.base_stats["hist"]),
            "xday": aug.scaled(xday.reshape(-1, zones, xday.shape[-1]), self.base_stats["xday"]),
            "curves": aug.scaled(curves.transpose(0, 1, 3, 2).reshape(donors.size, zones, -1), self.base_stats["curves"]),
            "target": torch.from_numpy(np.nan_to_num(target.reshape(-1, zones))),
            "mask": torch.from_numpy(np.isfinite(target.reshape(-1, zones)) & self.roster),
        }
        if self.ext is not None:
            data["constraint_rows"] = self.base_data["constraint_rows"][donor_slots.ravel()]
        copies = is_copy.ravel()[valid_days].mean()
        print(f"  bootstrap pool {len(valid_days)} days through {self.zt.days[donors.max()]}; "
              f"{copies:.1%} have unchanged donor prices", flush=True)
        return self.batches(data, valid_days, seed, False)

    def fixed_fit(self, model, data, fit, seed, epochs, optimizer):
        batches = self.batches(data, fit, seed)
        extra_days = aug.simulation_count(len(fit), SHARE, "add") if self.auxiliary else 0
        if extra_days:
            if self.auxiliary == "real_replay":
                auxiliary = self.batches(data, fit, seed, False)
                steps = math.ceil((len(fit) + extra_days) / self.cfg["batch_days"])
                print(f"  real replay: {len(fit)} original + {extra_days} extra windows, {steps} steps per epoch",
                      flush=True)
            else:
                auxiliary = self.simulated_batches(fit, seed, extra_days)
            batches = aug.AddedWindows(batches, auxiliary, seed + 200_000, SHARE)
        wf.train_fixed(model, batches, self.cfg, epochs, self.extra, self.dev, optimizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--constraints-file", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--follow-up", action="store_true", help="Run zone-level JAO summaries and compute-matched real replay")
    parser.add_argument("--ablation-reference", type=Path, default=OUTPUT / "full")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm is unavailable")
    torch.set_num_threads(args.threads)
    features = args.features_dir
    cfg = yaml.safe_load(wf.CONFIG.read_text()) | {"device": args.device}
    constraint_file = None
    if args.follow_up:
        summary_inputs = yaml.safe_load(SUMMARIES_CONFIG.read_text())["day_inputs"]
        settings = {"jao_summaries": (cfg | {"day_inputs": summary_inputs}, None), "real_replay": (cfg, "real_replay")}
        prior = args.ablation_reference
        prior_manifest = json.loads((prior / "manifest.json").read_text())
        if (prior_manifest["auxiliary_share"] != SHARE
                or Path(prior_manifest["reference"]) != args.reference.resolve()
                or prior_manifest["settings"] | {"device": args.device} != cfg):
            parser.error("The prior ablation must use the same reference, training settings and augmentation share")
        controls = {name: prior / name for name in ("constraints", "bootstrap")}
        if not all((root / "complete.json").is_file() for root in controls.values()):
            parser.error("The prior constraint-node and bootstrap runs must be complete")
        details = {"ablation_reference": str(prior.resolve()), "summary_inputs": summary_inputs}
    else:
        constraint_file = args.constraints_file or (features / "zone_features_hourly.parquet").resolve().with_name(
            "constraints_hourly.parquet"
        )
        if not constraint_file.is_file():
            parser.error(f"Constraint data missing at {constraint_file}. Pass --constraints-file.")
        constraint_cfg = yaml.safe_load(CONSTRAINTS_CONFIG.read_text())["constraints"]
        settings = {
            name: (cfg | {"constraints": constraint_cfg} if constrained else cfg, auxiliary)
            for name, (constrained, auxiliary) in VARIANTS.items()
        }
        controls = {}
        details = {"constraints": constraint_cfg, "constraints_file": str(constraint_file.resolve())}
    seeds = [0] if args.smoke else [0, 1, 2]
    if args.smoke and args.device == "cpu":
        cfg["batch_days"] = 2
    if not args.smoke:
        reference = json.loads((args.reference / "manifest.json").read_text())
        if cfg | {"device": reference["config"]["device"]} != reference["config"] or reference["seeds"] != seeds:
            parser.error("Reference fit must have the same GAT settings and seeds")
        if wf.sha256(features / "zone_features_hourly.parquet") != reference["hashes"]["zone_features_hourly.parquet"]:
            parser.error("Reference fit used different feature data")
    default_output = OUTPUT / "controlled_followup" if args.follow_up else OUTPUT
    output = (args.output or default_output) / ("smoke" if args.smoke else "full")
    output.mkdir(parents=True, exist_ok=True)
    rocm = args.device.startswith("cuda") and torch.version.hip is not None
    with (output / ".lock").open("a") as lock, torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {"settings": cfg, **details, "reference": str(args.reference.resolve()),
                    "auxiliary_share": SHARE, "seeds": seeds}
        marker = output / "manifest.json"
        if marker.exists() and json.loads(marker.read_text()) != manifest:
            parser.error(f"Existing run uses different settings in {output}")
        wf.publish_json(marker, manifest)
        for name, (config, auxiliary) in settings.items():
            part = output / name
            part.mkdir(exist_ok=True)
            if (part / "complete.json").is_file():
                continue
            print(f"Starting {name}", flush=True)
            study_config = config | {"batch_days": cfg["batch_days"]}
            study = Study(study_config, part, features, args.smoke, args.reference, constraint_file, auxiliary)
            for seed in seeds:
                study.run_seed(seed)
            wf.publish_json(part / "complete.json", study.ext.info() if study.ext else {})
            del study
        roots = {"baseline": args.reference, **controls, **{name: output / name for name in settings}}
        score(output, roots, FOLLOWUP_COMPARISONS if args.follow_up else COMPARISONS, seeds, args.smoke)


if __name__ == "__main__":
    main()

"""Run overnight controls and sensitivity checks after the selected augmentation study."""

import argparse
import json
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epgnn import augmentation_grid as grid
from epgnn import augmentation_study as aug
from epgnn import bootstrap, walk_forward as wf
from epgnn.pipeline import tensors

SYNTHETIC_CASES = ("sim_fixed", "sim_rolling")


class Followup(aug.Study):
    def __init__(self, *args, source, draw, **kwargs):
        self.source, self.draw = source, draw
        super().__init__(*args, **kwargs)

    def simulate(self, fit, seed, required_windows):
        if self.source == "real_replay":
            # The additional draws are real day windows from the same fit.
            replay = self.batches(self.base_data, fit, seed, False)
            return replay, {
                "first_donor_day": self.zt.days[fit[0]], "last_donor_day": self.zt.days[fit[-1]],
                "scenario_paths": 0, "eligible_simulated_windows": len(fit), "sample_source": self.source,
            }
        method = "block_bootstrap" if self.source == "block_bootstrap" else "mean_reverting"
        simulated, lineage = super().simulate(fit, seed + self.draw * 1_000_000, required_windows,
                                              source=method, stress=self.source == "historical_stress")
        return simulated, lineage | {"sample_source": self.source, "simulation_draw": self.draw}


def experiments(mode, share):
    alternatives = [(mix, p) for _, mix, p in grid.TRIALS if p and (mix, p) != (mode, share)]
    return [
        ("real_replay", mode, share, 0),
        ("block_bootstrap", mode, share, 0),
        ("historical_stress", "add", 0.05, 0),
        *(("mean_reverting", mix, p, 0) for mix, p in alternatives),
        *(("block_bootstrap", mix, p, 0) for mix, p in alternatives),
        *(("real_replay", mix, p, 0) for mix, p in alternatives),
        ("historical_stress", "add", 0.10, 0),
        ("mean_reverting", mode, share, 1),
        ("block_bootstrap", mode, share, 1),
        ("mean_reverting", mode, share, 2),
    ]


def reuse_real(reference, output, seeds):
    shared = ("selection.json", "real_base.pt", "real_base.json", "real_fixed", "real_rolling")
    for seed in seeds:
        source, target = (root / f"seed_{seed}" for root in (reference, output))
        target.mkdir(exist_ok=True)
        for name in shared:
            path, link = source / name, target / name
            if not path.exists():
                raise FileNotFoundError(path)
            if link.is_symlink() and link.resolve() == path.resolve():
                continue
            link.symlink_to(path.resolve(), target_is_directory=path.is_dir())


def paired_scores(study, reference, seeds):
    result = {}
    for case in SYNTHETIC_CASES:
        totals, controls, counts = [], [], []
        for block, days in study.blocks.items():
            expected = wf.forecast_keys(study.zt, days)
            day_index = pd.Categorical(expected.delivery_date, categories=study.zt.days[days]).codes
            daily = []
            for root in (study.output, reference):
                errors = []
                for seed in seeds:
                    frame = pd.read_parquet(root / f"seed_{seed}" / case / block / "predictions.parquet")
                    pd.testing.assert_frame_equal(frame.drop(columns="prediction"), expected)
                    _, loss = wf.errors(frame, study.pairs, study.zt.zones)
                    errors.append(np.bincount(day_index, loss, minlength=len(days)))
                daily.append(np.mean(errors, axis=0))
            totals.extend(daily[0])
            controls.extend(daily[1])
            counts.extend(np.bincount(day_index, expected.target_valid, minlength=len(days)))
        result[case] = bootstrap.block_bootstrap(np.asarray(totals), np.asarray(controls), np.asarray(counts))
    return result


def write_index(output):
    rows = []
    for path in output.glob("*/comparison.json"):
        row = json.loads(path.read_text())
        rows.append({
            "order": row["order"], "variant": path.parent.name,
            "seeds": len(row["seeds"]), "source": row["source"], "mode": row["mode"],
            "auxiliary_share": row["share"], "draw": row["draw"],
            **{f"{case}_{field}": row["vs_selected"][case][field]
               for case in SYNTHETIC_CASES for field in ("mae_a", "mae_b", "delta")},
        })
    if rows:
        pd.DataFrame(rows).sort_values("order").to_csv(output / "comparison.csv", index=False)


def run(reference, output, deadline, features_dir, smoke):
    ref = json.loads((reference / "manifest.json").read_text())
    seeds = ref["seeds"]
    cfg = ref["settings"]
    fit_source = features_dir / "zone_features_hourly.parquet"
    if wf.sha256(fit_source) != ref["source_sha256"][fit_source.name]:
        raise ValueError("The current feature table differs from the reference run")
    if cfg["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("ROCm or CUDA is unavailable")
    torch.set_num_threads(ref["threads"])
    ratio, mode = ref["ratio"], ref.get("augmentation_mode", "replace")
    study = Followup(cfg, output, features_dir, smoke, source="real_replay", draw=0)
    selection = {
        seed: json.loads((reference / f"seed_{seed}" / "selection.json").read_text())["best_epoch"]
        for seed in seeds
    }
    agenda = experiments(mode, ratio)
    if smoke:
        agenda = agenda[:2]
    print("Starting follow-ups with matching real-only fits and validation-selected training budgets", flush=True)
    for order, (source, mixing, share, draw) in enumerate(agenda, start=1):
        name = f"{source}_{mixing}_{round(100 * share):02d}_draw{draw}"
        part = output / name
        if (part / "comparison.json").is_file():
            continue
        remaining = deadline - time.time()
        multiplier = 1 / (1 - share) if mixing == "add" else 1
        budget = (45 + 10.8 * sum(selection.values()) * multiplier) if cfg["device"] != "cpu" else 500
        trial_seeds = seeds if remaining >= budget or smoke else seeds[:1]
        if remaining < budget and not smoke and remaining < budget * 0.40:
            print("Reached the overnight time budget for starting another fit.", flush=True)
            break
        part.mkdir(exist_ok=True)
        info = {"order": order, "source": source, "mode": mixing, "share": share, "draw": draw,
                "seeds": trial_seeds, "reference": str(reference.resolve())}
        manifest = part / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != info:
            raise ValueError(f"Follow-up settings differ for {part}")
        wf.publish_json(manifest, info)
        reuse_real(reference, part, trial_seeds)
        print(f"Trial {order}: {name}, seeds {trial_seeds}", flush=True)
        study.output, study.source, study.draw, study.ratio, study.mode = part, source, draw, share, mixing
        for seed in trial_seeds:
            study.run_seed(seed)
        aug.report(study, trial_seeds)
        wf.publish_json(part / "comparison.json", info | {"vs_selected": paired_scores(study, reference, trial_seeds)})
        write_index(output)
    print("Overnight follow-ups completed within the requested time window.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline", required=True, help="ISO deadline with its explicit UTC offset")
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stop = datetime.fromisoformat(args.deadline)
    if stop.tzinfo is None:
        parser.error("Include the timezone offset in --deadline")
    args.output.mkdir(parents=True, exist_ok=True)
    ref = json.loads((args.reference / "manifest.json").read_text())
    rocm = ref["settings"]["device"].startswith("cuda") and torch.version.hip is not None
    with torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        run(args.reference, args.output, stop.timestamp(), args.features_dir, args.smoke)


if __name__ == "__main__":
    main()

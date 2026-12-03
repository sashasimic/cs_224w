"""Compare additional real training and bootstrap data during two-month GAT updates."""

import argparse
import fcntl
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from epgnn import rich_input_ablation as rich, walk_forward as wf
from epgnn.experiment_scores import score
from epgnn.paths import ROOT
from epgnn.pipeline import tensors

REFERENCE = ROOT / "runs/gat_loss_early_stop/full"
OUTPUT = ROOT / "runs/gat_update_ablation"
VARIANTS = {
    "real_4_epochs": (4, None),
    "real_8_epochs": (8, None),
    "real_replay": (2, "real_replay"),
    "bootstrap": (2, "bootstrap"),
}
COMPARISONS = (
    ("real_4_epochs", "baseline"),
    ("real_8_epochs", "baseline"),
    ("real_8_epochs", "real_4_epochs"),
    ("real_replay", "baseline"),
    ("bootstrap", "baseline"),
    ("bootstrap", "real_replay"),
)


def run(reference, output, features_dir, device, seed, threads):
    original = json.loads((reference / "manifest.json").read_text())
    cfg = original["config"] | {"device": device}
    if cfg["rolling"]["epochs"] != 2 or seed not in original["seeds"]:
        raise ValueError("The reference must have a two-epoch update run for the selected seed")
    parquet = features_dir / "zone_features_hourly.parquet"
    if wf.sha256(parquet) != original["hashes"][parquet.name]:
        raise ValueError("The feature archive differs from the reference run")
    source = reference / f"seed_{seed}" / "base.pt"
    base = torch.load(source, map_location="cpu", weights_only=True)
    manifest = {
        "reference": str(reference.resolve()),
        "initial_checkpoint_sha256": wf.sha256(source),
        "config": cfg,
        "seed": seed,
        "variants": {name: {"update_epochs": epochs, "auxiliary": source_name}
                     for name, (epochs, source_name) in VARIANTS.items()},
        "auxiliary_share": rich.SHARE,
        "threads": threads,
        "evaluation": "After the first two-month update",
    }
    output.mkdir(parents=True, exist_ok=True)
    native_rocm = device.startswith("cuda") and torch.version.hip is not None
    with (output / ".lock").open("a") as lock, torch.backends.cudnn.flags(enabled=False) if native_rocm else nullcontext():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = output / "manifest.json"
        if marker.exists() and json.loads(marker.read_text()) != manifest:
            raise ValueError(f"The run settings differ from those already saved in {output}")
        wf.publish_json(marker, manifest)
        for name, (epochs, auxiliary) in VARIANTS.items():
            part = output / name
            if (part / "complete.json").exists():
                continue
            print(f"Starting {name} with {epochs} epochs per update", flush=True)
            directory = part / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory / "base.pt"
            if not checkpoint.is_symlink():
                checkpoint.symlink_to(source.resolve())
            if checkpoint.resolve() != source.resolve():
                raise ValueError(f"Unexpected starting checkpoint at {checkpoint}")
            settings = cfg | {"rolling": cfg["rolling"] | {"epochs": epochs}}
            study = rich.Study(settings, part, features_dir, False, reference, None, auxiliary)
            if study.base_stats != base["scalers"]:
                raise ValueError("Training input scaling differs from the reference checkpoint")
            study.run_seed(seed)
            wf.publish_json(part / "complete.json", {"update_epochs": epochs, "auxiliary": auxiliary})
            del study
        roots = {"baseline": reference} | {name: output / name for name in VARIANTS}
        score(output, roots, COMPARISONS, [seed], False, after_first_block=True)


def run_seeds(reference, output, features_dir, device, seeds, threads, initial_epochs):
    """Fit a separate initial model per seed, then evaluate every update budget."""
    original = json.loads((reference / "manifest.json").read_text())
    cfg = original["config"] | {"device": device}
    if cfg["rolling"]["epochs"] != 2:
        raise ValueError("The reference must use two-epoch updates")
    parquet = features_dir / "zone_features_hourly.parquet"
    if wf.sha256(parquet) != original["hashes"][parquet.name]:
        raise ValueError("The feature archive differs from the reference run")
    combined = output / "combined"
    combined.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": cfg, "seeds": seeds, "initial_fit_epochs": initial_epochs,
        "reference": str(reference.resolve()), "hashes": original["hashes"],
    }
    marker = output / "manifest.json"
    if marker.exists() and json.loads(marker.read_text()) != manifest:
        raise ValueError(f"Different seed replication settings already exist in {output}")
    wf.publish_json(marker, manifest)
    for seed in seeds:
        seed_reference = output / f"seed_{seed}_reference"
        seed_reference.mkdir(exist_ok=True)
        seed_manifest = original | {"config": cfg, "seeds": [seed], "refit_epochs": initial_epochs}
        wf.publish_json(seed_reference / "manifest.json", seed_manifest)
        study = wf.Study(cfg, seed_reference, features_dir, False)
        study.strategies = ("recent",)
        study.initial_fit_epochs = initial_epochs
        native_rocm = device.startswith("cuda") and torch.version.hip is not None
        with torch.backends.cudnn.flags(enabled=False) if native_rocm else nullcontext():
            study.run_seed(seed)
        wf.report(study, [seed])
        del study
        run(seed_reference, output / f"seed_{seed}", features_dir, device, seed, threads)
        for variant in ("baseline", *VARIANTS):
            source = seed_reference if variant == "baseline" else output / f"seed_{seed}" / variant
            source = source / f"seed_{seed}"
            root = combined / variant
            root.mkdir(exist_ok=True)
            link = root / f"seed_{seed}"
            if not link.is_symlink():
                link.symlink_to(source.resolve(), target_is_directory=True)
            if link.resolve() != source.resolve():
                raise ValueError(f"Unexpected source run for {link}")
    roots = {variant: combined / variant for variant in ("baseline", *VARIANTS)}
    score(combined, roots, COMPARISONS, seeds, False, after_first_block=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--device", default="cuda")
    seed_scope = parser.add_mutually_exclusive_group()
    seed_scope.add_argument("--seed", type=int, default=0)
    seed_scope.add_argument("--seeds", type=int, nargs="+", help="Fit fresh initial checkpoints and compare updates for these seeds")
    parser.add_argument("--initial-epochs", type=int, default=54, help="Initial refit budget for --seeds")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm is unavailable")
    selected_seeds = args.seeds if args.seeds is not None else [args.seed]
    if len(selected_seeds) != len(set(selected_seeds)) or min(selected_seeds) < 0 or args.initial_epochs < 1:
        parser.error("Use distinct nonnegative seeds and a positive initial epoch count")
    torch.set_num_threads(args.threads)
    if args.seeds is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / ".replication.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_seeds(args.reference, args.output, args.features_dir, args.device,
                      args.seeds, args.threads, args.initial_epochs)
    else:
        run(args.reference, args.output, args.features_dir, args.device, args.seed, args.threads)


if __name__ == "__main__":
    main()

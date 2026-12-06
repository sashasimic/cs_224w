"""Score an equal blend of frozen and recent-update GAT forecasts per seed."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epgnn import walk_forward as wf
from epgnn.experiment_scores import score
from epgnn.paths import ROOT
from epgnn.pipeline import tensors

UPDATES = ROOT / "runs/gat_update_ablation/multi_seed/combined"
REFERENCE = ROOT / "runs/gat_loss_early_stop/full"


def run(output, device):
    original = json.loads((REFERENCE / "manifest.json").read_text())
    feature_file = tensors.FEATURES_DIR / "zone_features_hourly.parquet"
    feature_sha = wf.sha256(feature_file)
    if feature_sha != original["hashes"][feature_file.name]:
        raise ValueError("Frozen checkpoint and feature archive differ")
    cfg = original["config"] | {"device": device}
    study = wf.Study(cfg, output, tensors.FEATURES_DIR, False)
    seeds = [0, 1, 2]
    hashes = {}
    recent_root = UPDATES / "real_4_epochs"
    for seed in seeds:
        source = recent_root / f"seed_{seed}"
        checkpoint = source / "base.pt"
        hashes[str(seed)] = wf.sha256(checkpoint)
        control_checkpoint = UPDATES / "baseline" / f"seed_{seed}" / "base.pt"
        if hashes[str(seed)] != wf.sha256(control_checkpoint):
            raise ValueError(f"Seed {seed} update arms have different starting checkpoints")
        bundle = torch.load(checkpoint, map_location=study.dev, weights_only=True)
        if bundle["scalers"] != study.base_stats:
            raise ValueError(f"Seed {seed} scalers differ from the saved model")
        model = study.model(seed)
        model.load_state_dict(bundle["model"])
        for index, (block, days) in enumerate(study.blocks.items()):
            frozen_dir = output / "frozen" / f"seed_{seed}" / "recent" / block
            frozen_dir.mkdir(parents=True, exist_ok=True)
            path = frozen_dir / "predictions.parquet"
            if not path.exists():
                study.predict(model, study.base_data, days, frozen_dir, {"checkpoint_sha256": hashes[str(seed)]})
            frozen = pd.read_parquet(path)
            adapted = pd.read_parquet(source / "recent" / block / "predictions.parquet")
            pd.testing.assert_frame_equal(frozen.drop(columns="prediction"), adapted.drop(columns="prediction"))
            if index == 0:
                np.testing.assert_allclose(frozen.prediction, adapted.prediction, rtol=1e-5, atol=1e-3)
            frame = frozen.assign(prediction=(frozen.prediction + adapted.prediction) / 2.0)
            destination = output / "blend" / f"seed_{seed}" / "recent" / block
            destination.mkdir(parents=True, exist_ok=True)
            temporary = destination / "predictions.partial"
            frame.to_parquet(temporary, index=False)
            temporary.replace(destination / "predictions.parquet")
        print(f"Prepared frozen and blended predictions for seed {seed}", flush=True)
    score(output, {"baseline": output / "frozen", "recent": recent_root, "blend": output / "blend"},
          [("blend", "baseline"), ("blend", "recent"), ("recent", "baseline")],
          seeds, False, after_first_block=True)
    path = output / "summary.json"
    summary = json.loads(path.read_text())
    blocks = list(study.blocks.values())
    wf.publish_json(path, summary | {
        "split": "historical test",
        "delivery_period": study.zt.days[[blocks[1][0], blocks[-1][-1]]].tolist(),
        "units": "EUR/MWh", "baseline": "Frozen GAT refit through 2025-03-31",
        "blend_weights": {"frozen": 0.5, "recent": 0.5},
        "feature_sha256": feature_sha, "initial_checkpoint_sha256": hashes,
        "aggregation": "Form the blend within each seed, then average individual seed errors",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/forecast_inputs_study/blend")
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

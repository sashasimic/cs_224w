"""Export compact experiment results without checkpoints or hourly data.

The JSON snapshot rebuilds the review website using the Python standard library.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class Archive:
    def __init__(self, runs):
        self.runs = runs
        self.sources = {}

    def read(self, relative):
        path = self.runs / relative
        content = path.read_bytes()
        self.sources[relative] = hashlib.sha256(content).hexdigest()
        if path.suffix == ".csv":
            return list(csv.DictReader(content.decode().splitlines()))
        return json.loads(content)

    def study(self, folder, cohort, **metadata):
        return {
            "cohort": cohort, **metadata,
            "summary": self.read(f"{folder}/summary.json"),
            "blocks": self.read(f"{folder}/per_block.csv"),
        }


def collect(runs, output):
    archive = Archive(runs)
    studies = {
        "walk_forward": archive.study(
            "skl_two_month_walk_forward_gpu/full", "full", inputs="full", initial_epochs=[33, 39, 45],
        ),
        "price_only": archive.study("augmentation_selected_gpu/full", "price_only", inputs="price_only"),
        "constraints": archive.study("rich_input_ablation/full", "full", inputs="full", initial_epochs=[33, 39, 45]),
        "replay": archive.study(
            "rich_input_ablation/controlled_followup/full", "full", inputs="full", initial_epochs=[33, 39, 45],
        ),
        "early_stop": archive.study("gat_loss_early_stop", "full", inputs="full", initial_epochs=[54]),
        "updates": archive.study(
            "gat_update_ablation/multi_seed/combined", "after_update", inputs="full", initial_epochs=[54, 54, 54],
        ),
    }
    seed_folders = (
        "gat_update_ablation",
        "gat_update_ablation/multi_seed/seed_1",
        "gat_update_ablation/multi_seed/seed_2",
    )
    studies["updates"]["per_seed"] = [archive.read(f"{folder}/summary.json") for folder in seed_folders]
    studies["updates"]["seed_blocks"] = [archive.read(f"{folder}/per_block.csv") for folder in seed_folders]
    studies["early_stop"]["selection"] = archive.read("gat_loss_early_stop/full/seed_0/selection.json")
    studies["early_stop"]["original_selection"] = archive.read("skl_two_month_walk_forward_gpu/full/seed_0/selection.json")
    studies["validation"] = archive.read("augmentation_grid_gpu/validation/selected.json")
    studies["overnight"] = archive.read("augmentation_overnight_gpu/results/comparison.csv")
    countries = archive.read("country_benchmark/entsoe_comparison_by_country.csv")
    config = archive.read("skl_two_month_walk_forward_gpu/full/manifest.json")
    data = {
        "schema_version": 1,
        "cohorts": {
            "full": {"period": ["2025-04-01", "2026-09-30"], "zone_hours": 565320, "graph_zones": 45,
                     "description": "Full-input studies on matched observed prices"},
            "price_only": {"period": ["2025-04-01", "2026-09-30"], "zone_hours": 539016, "graph_zones": 41,
                           "description": "Price-only simulation studies on their reduced zone roster"},
            "after_update": {"period": ["2025-06-01", "2026-09-30"], "zone_hours": 502368, "graph_zones": 45,
                             "description": "Update comparisons after the first shared forecast block"},
        },
        "config": config["config"],
        "data_hashes": {name: value for name, value in config["hashes"].items() if name.endswith(".parquet")},
        "studies": studies,
        "countries": countries,
        "sources": archive.sources,
    }
    for name in ("constraints", "replay", "early_stop", "updates"):
        count = studies[name]["summary"].get("target_count")
        expected = data["cohorts"][studies[name]["cohort"]]["zone_hours"]
        if count is not None and count != expected:
            raise ValueError(f"Unexpected scoring cohort in {name}: {count}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Exported {len(archive.sources)} result files to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/gat_experiments.json")
    args = parser.parse_args()
    collect(args.runs, args.output)

"""Resolve dataset file paths from the manifest, so code never hardcodes a version.

    from epgnn.data.paths import dataset_path
    prices = pd.read_parquet(dataset_path("entsoe_prices", "entsoe_prices.parquet"))
    # -> datasets/entsoe_prices_v1.1.parquet

Filenames in the manifest are version-free; on disk the version is appended to the stem.
"""
import json
from functools import lru_cache
from pathlib import Path

# the repository folder, and the two places this module reads from
ROOT = Path(__file__).resolve().parents[2]          # the repo folder (this file is epgnn/data/paths.py)
MANIFEST = ROOT / "configs" / "datasets.json"
DATASETS = ROOT / "datasets"


@lru_cache(maxsize=1)                                   # read once per process
def manifest() -> dict:
    """configs/datasets.json: the pinned version and file checksums of every dataset."""
    return json.loads(MANIFEST.read_text())


def dataset_path(name: str, filename: str) -> Path:
    """Local path of one file of a dataset, at the manifest's version."""
    dataset = manifest()["datasets"][name]
    if filename not in dataset["files"]:
        raise KeyError(f"{filename!r} is not a file of dataset {name!r} {dataset['version']}; "
                       f"known: {sorted(dataset['files'])}")

    # on disk the version is added to the file name, e.g. zone_edges_hourly_v1.0.parquet
    file = Path(filename)
    path = DATASETS / f"{file.stem}_{dataset['version']}{file.suffix}"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/datasets.py pull {name}")
    return path

"""Score saved GAT forecasts on identical zone-hours and compare daily errors.

The mean absolute error is averaged over seeds before paired seven-day blocks
are resampled. It measures individual model error rather than ensemble error.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from epgnn import bootstrap, walk_forward as wf
from epgnn.pipeline import graphs


def score(output, roots, comparisons, seeds, smoke, *, after_first_block=False):
    """Verify keyed forecasts, then write mean seed scores and paired intervals.

    Every root contains seed_N/recent/BLOCK/predictions.parquet. Smoke runs
    borrow their shortened calendars from a candidate directly under output.
    """
    output = Path(output)
    roots = {name: Path(root) for name, root in roots.items()}
    reference = roots["baseline"]
    block_source = reference / f"seed_{seeds[0]}/recent"
    if smoke:
        candidate = next(root for root in roots.values() if root.parent == output)
        block_source = candidate / f"seed_{seeds[0]}/recent"
    blocks = sorted(path.parent.name for path in block_source.glob("*/predictions.parquet"))
    if after_first_block:
        blocks = blocks[1:]
    if not blocks:
        raise ValueError("No completed forecast blocks to score")
    zones = pd.read_parquet(block_source / blocks[0] / "predictions.parquet", columns=["zone"]).zone.unique()
    pairs = graphs.spread_pairs(zones.tolist())
    smoke_days = {
        block: pd.read_parquet(block_source / block / "predictions.parquet", columns=["delivery_date"]).delivery_date.unique()
        for block in blocks
    } if smoke else {}
    totals, daily, by_block, counts = {}, {}, [], []
    for label, root in roots.items():
        stages, daily[label] = [], []
        for block in blocks:
            seed_scores, seed_days = [], []
            for seed in seeds:
                path = Path(f"seed_{seed}/recent/{block}/predictions.parquet")
                frame = pd.read_parquet(root / path)
                actual = pd.read_parquet(reference / path, columns=frame.columns.drop("prediction").tolist())
                if smoke:
                    frame = frame[frame.delivery_date.isin(smoke_days[block])].reset_index(drop=True)
                    actual = actual[actual.delivery_date.isin(smoke_days[block])].reset_index(drop=True)
                pd.testing.assert_frame_equal(frame.drop(columns="prediction"), actual)
                if frame.duplicated(["ts_utc", "zone"]).any():
                    raise ValueError(f"Duplicate zone-hour keys in {root / path}")
                sums, errors = wf.errors(frame, pairs, zones)
                days = pd.Categorical(frame.delivery_date, ordered=True).codes
                seed_scores.append(sums)
                seed_days.append(np.bincount(days, errors))
            result = np.mean(seed_scores, axis=0)
            stages.append(result)
            daily[label].extend(np.mean(seed_days, axis=0))
            by_block.append({"variant": label, "block": block, **wf.scores(result)})
            if label == "baseline":
                counts.extend(np.bincount(days, frame.target_valid))
        totals[label] = wf.scores(np.sum(stages, axis=0))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(by_block).to_csv(output / "per_block.csv", index=False)
    paired = {
        f"{a}_minus_{b}": bootstrap.block_bootstrap(np.asarray(daily[a]), np.asarray(daily[b]), np.asarray(counts))
        for a, b in comparisons
    }
    wf.publish_json(output / "summary.json", {"seeds": seeds, "target_count": int(sum(counts)),
                                            "scores": totals, "paired_comparisons": paired})
    print(json.dumps(totals, indent=2), flush=True)

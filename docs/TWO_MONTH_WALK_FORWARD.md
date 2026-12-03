# Two-month walk-forward evaluation

The [GAT experiment review](GAT_EXPERIMENTS.md) summarizes the completed adaptation, augmentation, JAO and seed studies. This document describes the original three-strategy experiment.

The experiment uses the interconnector GAT with the D−1, D−2 and D−7 price curves and the branch's D−1 10:00 UTC forecast origin. It evaluates nine two-month periods from April 2025 through September 2026.

The initial fit selects an epoch count per seed using the April 2024–March 2025 validation period. A refit through March 2025 creates the starting checkpoint for all three strategies. The frozen strategy uses that checkpoint throughout. Starting in June 2025, the expanding strategy refits from scratch on all available history. The recent strategy continues its previous checkpoint and fine-tunes for two epochs at a learning rate of 0.0001 on the preceding two months. It uses the starting checkpoint's feature scaling. Expanding refits estimate scaling from their own training rows.

Training uses earlier day-ahead auction outcomes under the preceding-day auction convention. The historical source vintages are unverified. The loader masks the 24-hour price lag where a long autumn delivery day would otherwise expose a price from the target day. Forecast rows use UTC keys, preserving all 23 or 25 delivery hours at DST transitions.

## Run

From this worktree, use the model Python environment with the zone-edge dataset and built `features/v1/zone_features_hourly.parquet` in place. Pass `--features-dir` to read a different prepared feature directory.

```bash
python -m epgnn.walk_forward --smoke --device cpu
python -m epgnn.walk_forward --device cuda
```

The smoke run uses small slices of two blocks and seed 0 to verify training and prediction across the first boundary. The full run uses seeds 0, 1 and 2. On ROCm the experiment uses native GPU GRU operations.

The output under `runs/skl_two_month_walk_forward/` includes a source and config manifest, per-seed fit records and checkpoints, per-block Parquet predictions, `per_block.csv`, and `summary.json`. Repeating the same command reuses completed blocks. Use `--output` to start a separate run. Overall price MAE is scored on identical valid zone-hours. CORE price and border spread MAE are diagnostics. Paired seven-day bootstrap comparisons start in June 2025, after the block with identical starting predictions.

## Interactive report

```bash
python -m epgnn.walk_forward_report --run runs/skl_two_month_walk_forward/full
```

Open `report.html` in the run directory. Select a block, zone or CORE cohort, then click a point on the daily MAE chart to open hourly prices. The report embeds its data and works offline.

The ENTSO-E load benchmark refits one ridge model per bidding zone and Brussels clock hour at each boundary using the preceding 730 days. It uses weekday, the D−1, D−2, D−3 and D−7 price curves, and the D and D−7 day-ahead load forecast curves. Inputs are prepared with training-only statistics. The prepared archive does not verify the publication time of each load forecast vintage. ENTSO-E's cleared auction prices provide the observed targets. The scorecards use matched zone-hours and the run directory contains the benchmark's keyed predictions.

Run `python -m epgnn.walk_forward --pilot --device cpu` for all nine blocks with one seed and one calibration/expanding-fit epoch. Pass the resulting `pilot` directory to the report builder.

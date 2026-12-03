"""Render a standalone walk-forward report with an ENTSO-E load benchmark."""

import argparse
import base64
import gzip
import itertools
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from epgnn import bootstrap
from epgnn.data import scaling
from epgnn.models.gat_scope import price_curves
from epgnn.paths import ROOT
from epgnn.pipeline import tensors
from epgnn.walk_forward import CORE_ZONES, STRATEGIES, TZ, fit_dates, forecast_keys, sha256

RUNS = ROOT / "runs/skl_two_month_walk_forward"
TEMPLATE = ROOT / "scripts/reports/two_month_walk_forward.html"
BENCHMARK = "entsoe"
SERIES = (*STRATEGIES, BENCHMARK)
RIDGE_ALPHA = 10.0
LOOKBACK = 730


def benchmark_features(zt, local_hours):
    prices, _ = price_curves(zt, [1, 2, 3, 7])
    rows, slots = np.nonzero(zt.slots >= 0)
    indices = zt.slots[rows, slots]
    shape = (len(zt.days), 24, len(zt.zones))
    loads = np.full(shape, np.nan, dtype=np.float32)
    loads[rows, local_hours[indices]] = zt.x[indices, :, 0]
    weekly = np.full_like(loads, np.nan)
    weekly[7:] = loads[:-7]

    actual = np.full(shape, np.nan, dtype=np.float32)
    actual[rows, local_hours[indices]] = np.where(
        zt.has_price[indices], zt.price[indices], np.nan
    )
    weekday = np.eye(7, dtype=np.float32)[pd.to_datetime(zt.days).day_of_week]
    calendar = np.broadcast_to(weekday[:, None], (len(zt.days), len(zt.zones), 7))
    features = np.concatenate((prices, loads.transpose(0, 2, 1),
                               weekly.transpose(0, 2, 1), calendar), axis=2)
    return features, scaling.to_asinh(actual)


def fit_benchmark(features, actual, train, predict):
    """Separate ridge fits by zone and Brussels clock hour."""
    forecast = np.full((len(predict), 24, features.shape[1]), np.nan, dtype=np.float32)
    for zone in range(features.shape[1]):
        x = features[train, zone].astype(float)
        new = features[predict, zone].astype(float)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            median = np.nanmedian(x, axis=0)
        median = np.nan_to_num(median, nan=0)
        x = np.where(np.isfinite(x), x, median)
        new = np.where(np.isfinite(new), new, median)
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale < 1e-6] = 1
        x, new = (x - center) / scale, (new - center) / scale

        y = actual[train, :, zone].astype(float)
        observed = np.isfinite(y)
        # Hours that share a target mask can be solved with the same design matrix.
        masks, first = np.unique(observed.T, axis=0, return_inverse=True)
        for group, valid in enumerate(masks):
            if valid.sum() < 2:
                continue
            hours = np.flatnonzero(first == group)
            xx = x[valid]
            yy = y[np.ix_(valid, hours)]
            xm, ym = xx.mean(axis=0), yy.mean(axis=0)
            centered = xx - xm
            system = centered.T @ centered
            system.flat[::len(system) + 1] += RIDGE_ALPHA
            weights = np.linalg.solve(system, centered.T @ (yy - ym))
            forecast[:, hours, zone] = scaling.from_asinh((new - xm) @ weights + ym)
    return forecast


def blocks_in_run(run):
    manifest = json.loads((run / "manifest.json").read_text())
    seeds = manifest["seeds"]
    root = run / f"seed_{seeds[0]}" / "frozen"
    blocks = [p.parent.name for p in sorted(root.glob("*/result.json"))]
    if not blocks or not (run / "summary.json").is_file():
        raise ValueError(f"Run must have a completed walk-forward summary: {run}")
    return manifest, blocks


def pack_block(zt, run, seeds, name, local_hours, features, actual):
    seed_path = run / f"seed_{seeds[0]}" / "frozen" / name
    info = json.loads((seed_path / "result.json").read_text())
    days = np.flatnonzero((zt.days >= info["first_delivery_day"]) & (zt.days <= info["last_delivery_day"]))
    keys = forecast_keys(zt, days)
    train = np.arange(max(0, days[0] - LOOKBACK), days[0])
    benchmark_fit = fit_dates(zt.days, train, days[0])
    ref = fit_benchmark(features, actual, train, days)
    print(f"  ENTSO-E load benchmark for {name} ({len(train)} fit days)", flush=True)
    day_index, slot = np.nonzero(zt.slots[days] >= 0)
    hours = zt.slots[days][day_index, slot]
    reference = ref[day_index, local_hours[hours]].ravel()
    matched = keys.target_valid.to_numpy() & np.isfinite(reference)
    truth = keys.actual.to_numpy()
    models, errors = [], []
    for strategy in STRATEGIES:
        aligned = []
        for seed in seeds:
            folder = run / f"seed_{seed}" / strategy / name
            frame = pd.read_parquet(folder / "predictions.parquet")
            pd.testing.assert_frame_equal(frame.drop(columns="prediction"), keys)
            forecast = frame.prediction.to_numpy()
            if not np.isfinite(forecast).all():
                raise ValueError(f"Non-finite GAT prediction in {folder}")
            aligned.append(forecast)
        values = np.asarray(aligned)
        models.append(values.mean(axis=0))
        errors.append(np.abs(values.astype(float) - truth).mean(axis=0))
    errors.append(np.abs(reference.astype(float) - truth))
    columns = [np.where(keys.target_valid, truth, np.nan), *models, reference]
    n_zones = len(zt.zones)
    daily_starts = np.r_[0, np.cumsum(np.bincount(day_index, minlength=len(days)))]
    errors = np.column_stack((matched, *[np.where(matched, error, 0) for error in errors]))
    daily = np.add.reduceat(errors.reshape(len(hours), n_zones, -1), daily_starts[:-1], axis=0)
    price_data = pd.DataFrame(dict(enumerate(columns))).to_json(orient="values", double_precision=2)
    block = {
        "name": name,
        "dates": zt.days[days].tolist(),
        "offsets": daily_starts.tolist(),
        "first_utc": int(zt.hours[hours[0]] // 1_000_000),
        "daily": daily.round(4).tolist(),
        "prices": json.loads(price_data),
        "benchmark_fit": benchmark_fit,
    }
    return block, daily, keys.assign(prediction=reference, load_forecast_mw=zt.x[hours, :, 0].ravel())


def build(run, features_dir, output):
    manifest, names = blocks_in_run(run)
    feature_file = features_dir / "zone_features_hourly.parquet"
    if sha256(feature_file) != manifest["hashes"][feature_file.name]:
        raise ValueError("Report features differ from the walk-forward run's input")
    zt = tensors.load(["load_fc"], features_dir, guard_price_lag24=True)
    hours = pd.to_datetime(zt.hours, unit="ns", utc=True).tz_convert(TZ).hour.to_numpy()
    features, actual = benchmark_features(zt, hours)
    blocks, sums, benchmark = [], [], []
    for name in names:
        block, daily, baseline = pack_block(zt, run, manifest["seeds"], name, hours, features, actual)
        blocks.append(block)
        sums.append(daily)
        benchmark.append(baseline)
    baseline_output = run / "entsoe_load_predictions.parquet"
    partial = baseline_output.with_suffix(".partial")
    pd.concat(benchmark, ignore_index=True).to_parquet(partial, index=False)
    os.replace(partial, baseline_output)

    totals = np.concatenate(sums, axis=0).sum(axis=1)
    benchmark_comparisons = {
        name: bootstrap.block_bootstrap(totals[:, index], totals[:, -1], totals[:, 0])
        for index, name in enumerate(STRATEGIES, start=1)
    }
    updated = totals[len(sums[0]):]
    contrasts = {
        f"{a}_minus_{b}": bootstrap.block_bootstrap(
            updated[:, SERIES.index(a) + 1], updated[:, SERIES.index(b) + 1], updated[:, 0]
        )
        for a, b in itertools.combinations(("recent", "expanding", "frozen"), 2)
    }
    manifest_mode = manifest.get("mode", run.name)
    payload = {
        "mode": manifest_mode,
        "seeds": manifest["seeds"],
        "epochs": manifest["config"]["epochs"],
        "zones": zt.zones,
        "core": list(CORE_ZONES),
        "series": SERIES,
        "blocks": blocks,
        "benchmark_comparisons": benchmark_comparisons,
        "gat_comparisons": contrasts,
    }
    compact = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    bundle = base64.b64encode(gzip.compress(compact, mtime=0)).decode()
    html = TEMPLATE.read_text().replace("__WALK_FORWARD_PAYLOAD__", bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_html = output.with_suffix(".partial")
    temp_html.write_text(html)
    os.replace(temp_html, output)
    print(f"Report written to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUNS / "full")
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.run, args.features_dir, args.output or args.run / "report.html")


if __name__ == "__main__":
    main()

"""Generate joint electricity-price scenarios with block resampling and mean reversion."""

import argparse
import base64
import gzip
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from epgnn.data.scaling import from_asinh, to_asinh
from epgnn.paths import ROOT
from epgnn.pipeline import graphs, tensors
from epgnn.splits import splits

TZ = "Europe/Brussels"
OUTPUT = ROOT / "runs/synthetic_prices"
REPORT_TEMPLATE = ROOT / "scripts/reports/synthetic_prices.html"
TRAIN_START = "2019-01-01"
ROSTER_COVERAGE = 0.98
STRESS_QUANTILE = 0.90
METHODS = ("block_bootstrap", "mean_reverting")
REGIMES = ("historical_mix", "recent_history", "stress")


def calendar(zt):
    dates = pd.DatetimeIndex(zt.days)
    if not (np.diff(dates) == np.timedelta64(1, "D")).all():
        raise ValueError("The archive must have consecutive Brussels delivery dates")
    regular = (zt.slots >= 0).sum(axis=1) == 24
    day, hour = np.nonzero(zt.slots >= 0)
    position = zt.slots[day, hour]
    clock = pd.to_datetime(zt.hours[position], unit="ns", utc=True).tz_convert(TZ).hour
    prices = np.full((len(dates), 24, len(zt.zones)), np.nan, dtype=np.float32)
    prices[day, clock] = np.where(zt.has_price[position], zt.price[position], np.nan)
    prices[~regular] = np.nan
    return dates, regular, prices


def window_starts(eligible, days):
    if len(eligible) < days:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(np.convolve(eligible.astype(int), np.ones(days, dtype=int), "valid") == days)


def season_index(dates):
    return 2 * (dates.month.to_numpy() - 1) + (dates.day_of_week.to_numpy() >= 5)


def ar1(values):
    """Fit stationary AR(1) coefficients using consecutive, jointly observed pairs."""
    previous, following = values[:-1], values[1:]
    valid = np.isfinite(previous) & np.isfinite(following)
    count = valid.sum(axis=0)
    if np.any(count < 2):
        raise ValueError("Insufficient consecutive observations for mean reversion")
    prev_mean = np.where(valid, previous, 0).sum(axis=0) / count
    next_mean = np.where(valid, following, 0).sum(axis=0) / count
    x = np.where(valid, previous - prev_mean, 0)
    y = np.where(valid, following - next_mean, 0)
    variance = (x * x).sum(axis=0)
    coefficient = np.divide((x * y).sum(axis=0), variance, out=np.zeros_like(variance), where=variance > 0)
    # Keep a stationary, non-oscillatory continuous-time interpretation.
    coefficient = np.clip(coefficient, 0, 0.995)
    intercept = next_mean - coefficient * prev_mean
    innovations = following - intercept - coefficient * previous
    return coefficient, intercept, innovations


def pick(rng, dates, candidates, when, *, weekday, prefer_season):
    """Share one historical draw across all zones. Match the calendar when available."""
    if weekday:
        aligned = dates[candidates].day_of_week == when.day_of_week
    else:
        aligned = (dates[candidates].day_of_week >= 5) == (when.day_of_week >= 5)
    if aligned.any():
        candidates = candidates[aligned]
    if prefer_season:
        distance = np.abs(dates[candidates].month - when.month)
        distance = np.minimum(distance, 12 - distance)
        candidates = candidates[distance == distance.min()]
    return int(rng.choice(candidates))


class Simulator:
    def __init__(self, prices, dates, days):
        self.dates = dates
        self.days = days
        self.starts = window_starts(np.isfinite(prices).all(axis=(1, 2)), days)
        if len(self.starts) == 0:
            raise ValueError("No complete historical price windows for the selected zones")

        transformed = to_asinh(prices)
        groups = season_index(dates)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            self.season = np.stack([np.nanmedian(transformed[groups == group], axis=0) for group in range(24)])
            self.residual = transformed - self.season[groups]
            self.regional = np.nanmedian(self.residual, axis=(1, 2))
        if not np.isfinite(self.season).all():
            raise ValueError("Missing a fitted seasonal price profile")
        n_days, _, n_zones = self.residual.shape
        self.local = self.residual - self.regional[:, None, None]
        self.daily_phi, self.daily_intercept, daily = ar1(self.regional)
        self.hourly_phi, self.hourly_intercept, hourly = ar1(self.local.reshape(-1, n_zones))
        self.daily_shocks = np.r_[np.nan, daily]
        self.hourly_shocks = np.vstack((np.full((1, n_zones), np.nan), hourly)).reshape(n_days, 24, n_zones)
        complete = np.isfinite(self.hourly_shocks).all(axis=(1, 2)) & np.isfinite(self.daily_shocks)
        self.donors = np.flatnonzero(complete)

        span = self.starts[:, None] + np.arange(days)
        level = self.daily_price_level(prices)[span].mean(axis=1)
        self.stress_threshold = float(np.quantile(level, STRESS_QUANTILE))
        selected = level >= self.stress_threshold
        self.stress_starts = self.starts[selected]
        stress_days = np.unique(span[selected].ravel())
        self.stress_donors = np.intersect1d(self.donors, stress_days)
        if self.donors.size == 0 or self.stress_donors.size == 0:
            raise ValueError("The history has no complete joint innovation days")

    @staticmethod
    def daily_price_level(prices):
        """Regional daily price level in EUR/MWh."""
        finite = np.isfinite(prices).any(axis=(1, 2))
        level = np.full(len(prices), np.nan, dtype=np.float32)
        level[finite] = np.nanmedian(prices[finite], axis=(1, 2))
        return level

    def sample(self, rng, dates, stress):
        donors = self.stress_donors if stress else self.donors
        profile = self.season[season_index(dates)]
        bootstrap, source = self.sample_block(rng, dates, stress)

        start = pick(rng, self.dates, donors, dates[0], weekday=False, prefer_season=not stress)
        regional = self.regional[start - 1]
        local = self.local[start - 1, -1].astype(float)
        simulated = np.empty_like(profile)
        shocks = []
        for day, date in enumerate(dates):
            donor = pick(rng, self.dates, donors, date, weekday=False, prefer_season=not stress)
            shocks.append(donor)
            regional = self.daily_intercept + self.daily_phi * regional + self.daily_shocks[donor]
            for hour in range(24):
                local = self.hourly_intercept + self.hourly_phi * local + self.hourly_shocks[donor, hour]
                simulated[day, hour] = profile[day, hour] + regional + local

        paths = np.stack((bootstrap, from_asinh(simulated)))
        if not np.isfinite(paths).all():
            raise ValueError("Non-finite simulated price")
        lineage = {
            "block_start": self.dates[source].date().isoformat(),
            "initial_state_day": self.dates[start - 1].date().isoformat(),
            "innovation_days": self.dates[shocks].strftime("%Y-%m-%d").tolist(),
        }
        return paths, lineage

    def sample_block(self, rng, dates, stress=False):
        starts = self.stress_starts if stress else self.starts
        source = pick(rng, self.dates, starts, dates[0], weekday=True, prefer_season=not stress)
        profile = self.season[season_index(dates)]
        return from_asinh(profile + self.residual[source:source + self.days]), source


def diagnostics(paths, pairs, threshold):
    by_hour = paths.reshape(len(paths), -1, paths.shape[-1])
    a, b = pairs
    spread = by_hour[:, :, a] - by_hour[:, :, b]
    move = np.diff(by_hour, axis=1)
    # A path's regional level uses the same statistic as the stress donor selection.
    regional = np.nanmedian(paths, axis=(2, 3)).mean(axis=1)
    flat_move = move.reshape(-1, move.shape[-1])
    complete = np.isfinite(flat_move).all(axis=1)
    matrix = np.corrcoef(flat_move[complete], rowvar=False)
    correlations = matrix[np.triu_indices(len(matrix), 1)]
    daily = np.nanmedian(paths, axis=(2, 3))
    persistence = np.corrcoef(daily[:, :-1].ravel(), daily[:, 1:].ravel())[0, 1]
    scores = {
        "paths": len(paths),
        "price_p50": float(np.nanmedian(paths)),
        "price_p99": float(np.nanpercentile(paths, 99)),
        "negative_pct": float(100 * (paths < 0).sum() / np.isfinite(paths).sum()),
        "hourly_move_p99": float(np.nanpercentile(np.abs(move), 99)),
        "border_spread_p95": float(np.nanpercentile(np.abs(spread), 95)),
        "mean_move_correlation": float(np.nanmean(correlations)),
        "connected_move_correlation": float(np.nanmean(matrix[a, b])),
        "daily_regional_autocorrelation": float(persistence),
        "regional_level_p50": float(np.nanmedian(regional)),
        "stress_threshold_exceeded_pct": float(100 * (regional >= threshold).mean()),
    }
    return scores, np.round(matrix, 4).tolist()


def write_parquet(output, episodes, samples, dates, zones):
    columns = ("method", "scenario_id", "regime", "delivery_hour_utc", "zone", "price_eur_mwh")
    by_method = []
    for i, method in enumerate(METHODS):
        frames = []
        for path, episode, calendar_start in zip(samples[:, i], episodes, dates, strict=True):
            timestamps = pd.date_range(calendar_start.tz_localize(TZ).tz_convert("UTC"),
                                       periods=path.shape[0] * 24, freq="h")
            frame = pd.DataFrame(dict(zip(columns, (
                method, episode["id"], episode["regime"], timestamps.repeat(len(zones)),
                np.tile(zones, len(timestamps)), path.ravel(),
            ), strict=True)))
            frames.append(frame)
        by_method.append(pd.concat(frames, ignore_index=True))
    temporary = output / "scenarios.partial"
    pd.concat(by_method, ignore_index=True).to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(output / "scenarios.parquet")


def run(args):
    zt = tensors.load([], args.features_dir)
    dates, regular, prices = calendar(zt)
    split = splits()
    fit_end = pd.Timestamp(split["val"][1])
    recent_start = fit_end - pd.DateOffset(years=2) + pd.Timedelta(days=1)
    fit = (dates >= TRAIN_START) & (dates <= fit_end)
    recent_fit = fit & (dates >= recent_start)
    roster_window = recent_fit & regular
    coverage = np.isfinite(prices[roster_window]).mean(axis=(0, 1))
    roster = coverage >= ROSTER_COVERAGE
    zones = np.asarray(zt.zones)[roster].tolist()
    if len(zones) < 2:
        raise ValueError("At least two well-observed bidding zones are required")
    prices = prices[:, :, roster]
    historical = Simulator(prices[fit], dates[fit], args.days)
    recent = Simulator(prices[recent_fit], dates[recent_fit], args.days)

    future = (dates >= split["test"][0]) & (dates <= split["test"][1])
    starts = window_starts(future & regular, args.days)
    if starts.size == 0:
        raise ValueError("No eligible scenario calendars in the test period")
    rng = np.random.default_rng(args.seed)
    normal_starts = rng.choice(starts, size=args.paths, replace=True)
    stress_starts = rng.choice(starts, size=args.stress_paths, replace=True)
    calendars = (normal_starts, normal_starts, stress_starts)
    episodes, samples = [], []
    for regime, simulator, scenario_starts in zip(REGIMES, (historical, recent, historical), calendars, strict=True):
        for idx in scenario_starts:
            path, lineage = simulator.sample(rng, dates[idx:idx + args.days], regime == "stress")
            samples.append(path)
            episodes.append({"id": len(episodes), "regime": regime, "start": dates[idx].date().isoformat(), **lineage})
    samples = np.stack(samples)
    observed = prices[normal_starts[:, None] + np.arange(args.days)]
    pairs = graphs.spread_pairs(zones)
    if pairs.size == 0:
        raise ValueError("No physical interconnectors in the selected roster")
    threshold = historical.stress_threshold
    regimes = np.array([episode["regime"] for episode in episodes])
    measured, observed_correlation = diagnostics(observed, pairs, threshold)
    diagnostics_table = {"observed_test": measured}
    correlation_table = {"observed_test": observed_correlation}
    for i, method in enumerate(METHODS):
        diagnostics_table[method], correlation_table[method] = {}, {}
        for regime in REGIMES:
            measured, correlations = diagnostics(samples[regimes == regime, i], pairs, threshold)
            diagnostics_table[method][regime] = measured
            correlation_table[method][regime] = correlations
    summary = {
        "seed": args.seed,
        "days_per_scenario": args.days,
        "fit_start": TRAIN_START,
        "recent_fit_start": str(recent_start.date()),
        "fit_end": str(fit_end.date()),
        "test_period": list(split["test"]),
        "zones": zones,
        "excluded_zones": np.asarray(zt.zones)[~roster].tolist(),
        "historical_windows": len(historical.starts),
        "joint_innovation_days": len(historical.donors),
        "stress_windows": len(historical.stress_starts),
        "stress_threshold_eur_mwh": threshold,
        "regional_daily_phi": {
            "historical_mix": float(historical.daily_phi),
            "recent_history": float(recent.daily_phi),
        },
        "metrics": diagnostics_table,
        "hourly_change_correlations": correlation_table,
        "episodes": episodes,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_parquet(args.output, episodes, samples, dates[np.concatenate(calendars)], zones)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    # Embed scenario data once in the standalone report. Parquet retains full precision.
    report = summary | {"prices": np.rint(samples * 100).astype(np.int64).tolist()}
    compact = json.dumps(report, separators=(",", ":"), allow_nan=False).encode()
    payload = base64.b64encode(gzip.compress(compact, mtime=0)).decode()
    page = REPORT_TEMPLATE.read_text().replace("__SCENARIO_DATA__", payload)
    temporary = args.output / "report.partial"
    temporary.write_text(page)
    temporary.replace(args.output / "report.html")
    print(f"{len(episodes)} calendars × {len(METHODS)} methods × {args.days} days × {len(zones)} zones", flush=True)
    print(json.dumps(summary["metrics"], indent=2))
    print(f"Saved scenario prices and report to {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=tensors.FEATURES_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--paths", type=int, default=48, help="Paths per method for each ordinary calibration window")
    parser.add_argument("--stress-paths", type=int, default=24, help="High-price stress paths per method")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=224)
    args = parser.parse_args()
    if args.days < 2 or min(args.paths, args.stress_paths) < 2:
        parser.error("Use at least two days per path and two paths per regime")
    run(args)


if __name__ == "__main__":
    main()

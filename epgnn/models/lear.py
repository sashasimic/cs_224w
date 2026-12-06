"""Local LEAR family: 45×24 AIC-selected LASSO fits on daily price/load curves.

New implementation of the documented family; not a reconstruction of the archived
scratchpad. Calendar days/hours are Brussels local time. Continuous inputs and
targets use train-only median/MAD followed by asinh. Missing input curves fall
back to the similar-day rule. The test split is never involved in fitting.
"""
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC

from epgnn.data import samples as S, tables
from epgnn.models.naive import predict as naive
from epgnn.paths import ROOT
from epgnn.splits import splits


def daily_design(nodes, zones):
    """Return daily designs (days,zones,151) and local-clock-hour prices."""
    days = np.array(sorted(nodes.delivery_date.unique()))
    index = pd.MultiIndex.from_product([zones, days], names=["zone", "delivery_date"])
    def curve(column):
        table = nodes.pivot_table(index=["zone", "delivery_date"], columns="hour_local", values=column, aggfunc="mean")
        return table.reindex(index=index, columns=range(24)).to_numpy(float).reshape(len(zones), len(days), 24).transpose(1, 0, 2)
    prices, load = curve("price"), curve("load_fc")
    def lag(values, offset):
        result = np.full_like(values, np.nan)
        result[offset:] = values[:-offset]
        return result
    weekday = np.broadcast_to(np.eye(7)[pd.to_datetime(days).day_of_week][:, None, :], (len(days), len(zones), 7))
    features = np.concatenate([*(lag(prices, offset) for offset in (1, 2, 3, 7)), load, lag(load, 7), weekday], axis=2)
    return days, features, prices


def robust(values):
    center = np.median(values, axis=0)
    scale = np.median(np.abs(values - center), axis=0)
    scale = np.where(scale > 1e-6, scale, 1.)
    return center, scale


def run(cfg, fit_splits, eval_splits):
    nodes = tables.nodes()
    zones = cfg.get("zones") or tables.zones()
    days, features, actual = daily_design(nodes, zones)
    fit = np.zeros(len(days), dtype=bool)
    for split in fit_splits:
        a, b = splits()[split]
        fit |= (days >= a) & (days <= b)
    predictions = {}
    for sp in eval_splits:
        sample = S.build(sp, zones)
        fallback = naive(sample, "similar")
        for rule in ("weekly", "daily"):
            fallback = np.where(np.isfinite(fallback), fallback, naive(sample, rule))
        for zi, zone in enumerate(zones):
            observed = actual[fit, zi]
            median = float(np.nanmedian(observed)) if np.isfinite(observed).any() else 0.
            rows = sample.zone == zone
            fallback[rows] = np.where(np.isfinite(fallback[rows]), fallback[rows], median)
        predictions[sp] = fallback
    day_index = {d: i for i, d in enumerate(days)}
    fitted, details = {}, []
    for zi, zone in enumerate(zones):
        x = features[:, zi]
        complete = np.isfinite(x).all(axis=1)
        for hour in range(24):
            ok = fit & complete & np.isfinite(actual[:, zi, hour])
            if ok.sum() <= x.shape[1] + 2:
                continue
            center, scale = robust(x[ok, :144])
            design = np.concatenate([np.arcsinh((x[ok, :144] - center) / scale), x[ok, 144:]], axis=1)
            y = actual[ok, zi, hour]
            yc, ys = robust(y)
            estimator = LassoLarsIC(criterion="aic", max_iter=1000)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                estimator.fit(design, np.arcsinh((y - yc) / ys))
            fitted[zone, hour] = (estimator, center, scale, yc, ys)
            details.append({"zone": zone, "hour_local": hour, "fit_days": int(ok.sum()), "alpha": float(estimator.alpha_), "nonzero_coefficients": int(np.count_nonzero(estimator.coef_))})
        print(f"LEAR: fitted {zone}", flush=True)
    for split in eval_splits:
        samples = S.build(split, zones)
        for row, (zone, day) in enumerate(zip(samples.zone, samples.day)):
            zi, di = zones.index(zone), day_index[day]
            x = features[di, zi]
            if not np.isfinite(x).all():
                continue
            for slot in np.flatnonzero(samples.hours[row] >= 0):
                hour = pd.Timestamp(samples.hours[row, slot], unit="ns", tz="UTC").tz_convert("Europe/Brussels").hour
                bundle = fitted.get((zone, hour))
                if bundle is None:
                    continue
                estimator, center, scale, yc, ys = bundle
                transformed = np.r_[np.arcsinh((x[:144] - center) / scale), x[144:]][None]
                predictions[split][row, slot] = yc + ys * np.sinh(estimator.predict(transformed)[0])
    directory = ROOT / "runs" / cfg["name"]
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted, directory / "models.joblib")
    run.info = {"implementation": "Local LEAR family; new implementation, not the original scratchpad", "models_fitted": len(fitted), "features": 151,
                "fallback": "Similar-day price, then weekly, daily, then training-only zone median",
                "regularization": "AIC-selected LASSO", "normalization": "Train-only median/MAD then asinh on 144 continuous inputs and the target; weekday dummies unchanged", "fits": details}
    return predictions

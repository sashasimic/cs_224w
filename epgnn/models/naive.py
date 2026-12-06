"""Six executable historical-price rules; no fitted parameters."""
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from epgnn import metrics
from epgnn.data import samples as S, tables
from epgnn.paths import ROOT, manifest

RULES = {
    "weekly": "D-7 same hour (weekly persistence)", "daily": "D-1 same hour",
    "mean": "Mean of D-1 and D-7", "similar": "Similar day (Mon/Sat/Sun D-7; else D-1)",
    "weekday_median": "Median of last 4 same weekdays", "flat": "D-1 daily mean (flat)",
}


def predict(s, rule):
    n = tables.nodes()
    lookup = n.set_index(["zone", "ts_utc"]).price
    valid = s.hours >= 0
    zone = np.repeat(s.zone, S.H)[valid.ravel()]

    def lag(hours):
        out = np.full(s.y.shape, np.nan, dtype=np.float32)
        keys = pd.MultiIndex.from_arrays([zone, pd.to_datetime(s.hours[valid] - hours * 3_600_000_000_000, utc=True)])
        out[valid] = lookup.reindex(keys).to_numpy(float)
        return out

    weekly = lag(168)
    if rule == "weekly":
        return weekly
    daily = lag(24)
    if rule == "daily":
        return daily
    if rule == "mean":
        return (daily + weekly) / 2
    if rule == "similar":
        return np.where(np.isin(pd.to_datetime(s.day).day_of_week, [0, 5, 6])[:, None], weekly, daily)
    if rule == "weekday_median":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmedian(np.stack([weekly, lag(336), lag(504), lag(672)]), axis=0)
    if rule == "flat":
        means = n.groupby(["zone", "delivery_date"]).price.mean()
        days = (pd.to_datetime(s.day) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        return np.broadcast_to(means.reindex(pd.MultiIndex.from_arrays([s.zone, days])).to_numpy(float)[:, None], s.y.shape).copy()
    raise ValueError(rule)


def run_suite(cfg):
    records = []
    samples = {sp: S.build(sp, cfg.get("zones")) for sp in cfg["eval_splits"]}
    for rule, title in RULES.items():
        name = cfg["name"] + "_" + rule
        directory = ROOT / "runs" / name
        directory.mkdir(parents=True, exist_ok=True)
        scores = {}
        for split, s in samples.items():
            p = predict(s, rule)
            # Every rule is scored only where its required historical prices exist.
            safe = S.Samples(s.zone, s.day, s.y, s.mask & np.isfinite(p), s.hours)
            scores[split] = metrics.score(safe, p, predict(s, "weekly"))
            np.save(directory / f"pred_{split}.npy", p)
        record = {"name": name, "config": {**cfg, "rule": rule}, "metrics": scores,
                  "info": {"parameters": 0, "rule": title}, "datasets": {k: v["version"] for k, v in manifest()["datasets"].items()}}
        records.append(record)
        print(f"{title}: Test MAE {scores['test']['all']['mae']:.3f}", flush=True)
    return records

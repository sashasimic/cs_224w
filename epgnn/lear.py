"""Naive baselines and LEAR, scored on the same val/test hours as every other model.

    PYTHONPATH=. python -m epgnn.lear                    # naive ladder + LEAR fit once on train (~10 min)
    PYTHONPATH=. python -m epgnn.lear --rolling          # + LEAR refit monthly on the trailing 730 days (~75 min)
    PYTHONPATH=. python -m epgnn.lear --weather actual   # + LEAR with day-D weather (perfect forecast; an upper bound)

LEAR follows Lago et al. (2021), "Forecasting day-ahead electricity prices: a review of state-of-the-art
algorithms, best practices and an open-access benchmark". One LASSO per (zone, delivery hour), with the
regularisation chosen by AIC (LassoLarsIC). The target and the price inputs are put through asinh after
median/MAD scaling, using statistics of the fit window. Inputs for day D, all known at the D-1 10:00 UTC
cutoff:
  - the full 24-hour price curves of D-1, D-2, D-3 and D-7 (asinh-scaled), 96 columns;
  - the day-D and D-7 load-forecast curves (standardised), 48 columns, for zones with >= 90 % coverage;
  - a day-of-week one-hot, 7 columns.
Hours are the Brussels local hour 0..23 of zone_features_hourly (a 25-hour day's repeated hour is averaged).

Scoring matches the original baseline table (PIPELINE_REVIEW.md): every hourly row of the split with
has_price. Where a model has no prediction (a zone-hour with < 100 fit days, or a missing input), it falls
back to the similar-day baseline, then to price_lag168.

Writes
  results/lear_<variant>.json                MAE, RMSE and coverage on val and test, and the config
  results/baselines_naive.json               the naive ladder
  runs/lear_<variant>/pred_{val,test}.npy    (n_samples, 25) predictions in the epgnn.data.samples layout,
                                             fallback applied, so `python -m epgnn.bootstrap` can compare
                                             LEAR with the GAT runs on identical cells
Reads features/v1/zone_features_hourly.parquet (pull it with scripts/datasets/datasets.py; see
docs/ATTENTION_SCOPE.md) and configs/splits.json.

This is the scratch script behind the 26-27 Nov 2026 baseline table, moved into the repo with the model
code unchanged. It reproduces the naive ladder and static LEAR (19.18 val / 20.67 test) exactly, and the
monthly refit scored 18.25 / 18.43. LEAR with day-D weather gives 18.39 / 20.23; the 26 Nov run gave
18.38 val because its separate script scaled the D-7 load curve by its own statistics, not day D's.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC

from epgnn.pipeline.tensors import FEATURES_DIR

ROOT = Path(__file__).resolve().parent.parent
WEATHER = ["temp_pw", "wind_cf", "solar_cf"]
WEATHER_LAG = {"none": None, "lag48": 2, "lag24": 1, "actual": 0}   # days; lag24 is NOT cutoff-safe for every hour


# ---------------------------------------------------------------- data on a (zone, day, hour) grid

class Grid:
    """Hourly columns of zone_features_hourly as (Z, D, 24) arrays over every delivery day."""

    def __init__(self, extra: list[str] = ()):
        cols = ["zone", "delivery_date", "hour_local", "price", "has_price", "price_lag168", "load_fc", *extra]
        df = pd.read_parquet(FEATURES_DIR / "zone_features_hourly.parquet", columns=list(dict.fromkeys(cols)))
        df["d"] = pd.to_datetime(df.delivery_date)
        self.days = pd.DatetimeIndex(sorted(df.d.unique()))
        self.di = {d: i for i, d in enumerate(self.days)}
        self.zones = sorted(df.zone.unique())
        self.zi = {z: i for i, z in enumerate(self.zones)}
        df["di"] = df.d.map(self.di).astype(int)
        df["zi"] = df.zone.map(self.zi).astype(int)
        self.df = df
        self.Z, self.D = len(self.zones), len(self.days)
        self.dow = np.array([d.dayofweek for d in self.days])
        split_cfg = json.load(open(ROOT / "configs" / "splits.json"))["splits"]
        self.split = {k: (self.di[pd.Timestamp(a)], self.di[pd.Timestamp(b)]) for k, (a, b) in split_cfg.items()}

    def daily(self, col: str) -> np.ndarray:
        a = np.full((self.Z, self.D, 24), np.nan, np.float64)
        g = self.df.groupby(["zi", "di", "hour_local"])[col].mean()
        i = g.index.to_frame().to_numpy()
        a[i[:, 0], i[:, 1], i[:, 2]] = g.to_numpy()
        return a


def shift(a: np.ndarray, k: int) -> np.ndarray:
    """Shift along the day axis: shift(P, 1)[z, d] = P[z, d-1]."""
    o = np.full_like(a, np.nan)
    o[:, k:] = a[:, :-k]
    return o


def naive(P: np.ndarray, dow: np.ndarray) -> dict[str, np.ndarray]:
    P1, P7 = shift(P, 1), shift(P, 7)
    return {
        "D-1 same hour": P1,
        "D-7 same hour (weekly persistence)": P7,
        "similar day (Mon/Sat/Sun: D-7, else D-1)": np.where(np.isin(dow, [0, 5, 6])[None, :, None], P7, P1),
        "mean(D-1, D-7)": (P1 + P7) / 2,
        "D-1 daily mean (flat)": np.repeat(np.nanmean(P1, 2, keepdims=True), 24, 2),
        "median of last 4 same weekdays": np.nanmedian(np.stack([shift(P, 7 * k) for k in (1, 2, 3, 4)]), 0),
    }


# ---------------------------------------------------------------- LEAR

def lear(P: np.ndarray, L: np.ndarray, dow: np.ndarray, fit: tuple[int, int], pred: tuple[int, int],
         weather: list[np.ndarray] = ()) -> np.ndarray:
    """Fit on days fit[0]..fit[1], predict days pred[0]..pred[1] (inclusive). Returns (Z, D, 24), NaN elsewhere."""
    Z, D, _ = P.shape
    fit_lo, fit_hi = fit
    P1, P2, P3, P7, L7 = shift(P, 1), shift(P, 2), shift(P, 3), shift(P, 7), shift(L, 7)
    fr = slice(fit_lo, fit_hi + 1)
    out = np.full((Z, D, 24), np.nan)
    for z in range(Z):
        med = np.nanmedian(P[z, fr])
        mad = np.nanmedian(np.abs(P[z, fr] - med)) * 1.4826 + 1e-3
        tp = lambda x: np.arcsinh((x - med) / mad)                              # noqa: E731
        std = lambda a: (a - np.nanmean(a[fr])) / (np.nanstd(a[fr]) + 1e-6)     # noqa: E731
        blocks = [tp(P1[z]), tp(P2[z]), tp(P3[z]), tp(P7[z])]
        if np.isfinite(L[z, fr]).mean() > 0.9:
            lm, ls = np.nanmean(L[z, fr]), np.nanstd(L[z, fr]) + 1e-6           # D-7 load uses day-D load's scale
            blocks += [(L[z] - lm) / ls, (L7[z] - lm) / ls]
        for W in weather:
            a = W[z]
            if np.isfinite(a[fr]).mean() > 0.9 and np.nanstd(a[fr]) > 1e-4:
                blocks.append(std(a))
        X = np.concatenate(blocks + [np.eye(7)[dow]], 1)                       # (D, 96 [+48] [+72] + 7)
        ok = np.isfinite(X).all(1)
        pr = np.zeros(D, bool)
        pr[pred[0]:pred[1] + 1] = True
        pr &= ok
        for h in range(24):
            y = tp(P[z, :, h])
            fm = ok & np.isfinite(y)
            fm[:fit_lo] = False
            fm[fit_hi + 1:] = False
            if fm.sum() < 100:
                continue
            m = LassoLarsIC(criterion="aic", max_iter=500).fit(X[fm], y[fm])
            out[z, pr, h] = np.sinh(m.predict(X[pr])) * mad + med
    return out


def lear_rolling(P, L, dow, days, pred: tuple[int, int], window: int = 730, weather=(), log=print) -> np.ndarray:
    """Refit at the first day of every calendar month on the `window` days before it; predict that month."""
    out = np.full(P.shape, np.nan)
    di = {d: i for i, d in enumerate(days)}
    for mo in pd.period_range(days[pred[0]], days[pred[1]], freq="M"):
        a = di[max(mo.start_time.normalize(), days[pred[0]])]
        b = di[min(mo.end_time.normalize(), days[pred[1]])]
        out[:, a:b + 1] = lear(P, L, dow, (a - window, a - 1), (a, b), weather)[:, a:b + 1]
        log(f"  rolling {mo}")
    return out


# ---------------------------------------------------------------- scoring and saving

def score(g: Grid, A: np.ndarray, fallback: np.ndarray) -> dict:
    """MAE/RMSE on every val/test row with has_price; NaN predictions fall back to `fallback`, then price_lag168."""
    out = {}
    for sp in ("val", "test"):
        a, b = g.split[sp]
        h = g.df[(g.df.di >= a) & (g.df.di <= b) & g.df.has_price]
        y = h.price.to_numpy()
        zz, dd, hh = h.zi.to_numpy(), h.di.to_numpy(), h.hour_local.to_numpy()
        p = A[zz, dd, hh]
        cov = float(np.isfinite(p).mean())
        p = np.where(np.isfinite(p), p, fallback[zz, dd, hh])
        p = np.where(np.isfinite(p), p, h.price_lag168.to_numpy())
        ok = np.isfinite(p)
        e = y[ok] - p[ok]
        out[sp] = {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                   "coverage": cov, "n": int(ok.sum())}
    return out


def save_samples(g: Grid, A: np.ndarray, fallback: np.ndarray, run: str) -> None:
    """Write runs/<run>/pred_{val,test}.npy in the epgnn.data.samples layout (n_samples, 25)."""
    from epgnn.data import samples as S
    full = np.where(np.isfinite(A), A, fallback)
    rdir = ROOT / "runs" / run
    rdir.mkdir(parents=True, exist_ok=True)
    for sp in ("val", "test"):
        s = S.build(sp)
        yhat = np.full(s.hours.shape, np.nan, np.float32)
        valid = s.hours >= 0
        ts = pd.to_datetime(s.hours[valid], utc=True).tz_convert("Europe/Brussels")
        hr = ts.hour.to_numpy()
        zi = np.vectorize(g.zi.get)(np.broadcast_to(s.zone[:, None], s.hours.shape)[valid])
        di = np.vectorize(lambda d: g.di[pd.Timestamp(d)])(np.broadcast_to(s.day[:, None], s.hours.shape)[valid])
        yhat[valid] = full[zi, di, hr]
        np.save(rdir / f"pred_{sp}.npy", yhat)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rolling", action="store_true", help="also refit monthly on the trailing --window days")
    ap.add_argument("--window", type=int, default=730)
    ap.add_argument("--weather", choices=list(WEATHER_LAG), default="none",
                    help="also fit a static LEAR with temp/wind/solar curves at this lag (actual = day D)")
    ap.add_argument("--no-save", action="store_true", help="skip runs/<name>/pred_*.npy")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)   # noqa: E731

    g = Grid(extra=WEATHER if args.weather != "none" else [])
    P, L = g.daily("price"), g.daily("load_fc")
    base = naive(P, g.dow)
    sim = base["similar day (Mon/Sat/Sun: D-7, else D-1)"]
    (RES := ROOT / "results").mkdir(exist_ok=True)

    naive_res = {k: score(g, A, sim) for k, A in base.items()}
    json.dump(naive_res, open(RES / "baselines_naive.json", "w"), indent=2)
    for k, r in naive_res.items():
        log(f"{k:45s} val {r['val']['mae']:6.2f}  test {r['test']['mae']:6.2f}")

    tr, v, te = g.split["train"], g.split["val"], g.split["test"]
    variants = {"static": lambda: lear(P, L, g.dow, tr, (v[0], te[1]))}
    if args.rolling:
        variants["rolling"] = lambda: lear_rolling(P, L, g.dow, g.days, (v[0], te[1]), args.window, log=log)
    if args.weather != "none":
        k = WEATHER_LAG[args.weather]
        W = [shift(g.daily(c), k) if k else g.daily(c) for c in WEATHER]
        variants[f"weather_{args.weather}"] = lambda: lear(P, L, g.dow, tr, (v[0], te[1]), W)

    for name, fn in variants.items():
        A = fn()
        res = score(g, A, sim)
        run = f"lear_{name}"
        cfg = {"model": "lear", "variant": name, "fit": "train split" if name != "rolling" else f"trailing {args.window} days, monthly",
               "weather": args.weather if name.startswith("weather") else "none", "fallback": "similar day, then price_lag168"}
        json.dump({"run": run, "config": cfg, "metrics": res}, open(RES / f"{run}.json", "w"), indent=2)
        if not args.no_save:
            save_samples(g, A, sim, run)
        log(f"{run:45s} val {res['val']['mae']:6.2f}  test {res['test']['mae']:6.2f}  "
            f"(coverage {res['test']['coverage']:.3f})")


if __name__ == "__main__":
    main()

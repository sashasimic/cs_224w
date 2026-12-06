"""Use AQI-36 to compare temporal and graph models at a 14–37 hour lead."""
import argparse
import subprocess
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np
import pandas as pd
import torch

from epgnn import bootstrap, train, walk_forward as wf
from epgnn.models.gat_scope import ScopeGAT
from epgnn.paths import ROOT

HISTORY = 168
HORIZON = 24
LEAD = 14
SEED = 0


def read_aqi(path):
    """Read the fixed-format TSL HDF5 subset using the system HDF5 reader."""
    with TemporaryDirectory() as directory:
        def array(field, dtype):
            export = Path(directory) / "values.bin"
            subprocess.run(["h5dump", "-d", field, "-b", "LE", "-o", str(export), str(path)],
                           stdout=subprocess.DEVNULL, check=True)
            return np.fromfile(export, dtype=dtype)

        stamps = pd.to_datetime(array("/pm25/axis1", "<i8"), unit="ns")
        ids = array("/pm25/axis0", "<i8")
        values = array("/pm25/block0_values", "<f4").reshape(len(stamps), len(ids))
        station_ids = array("/stations/axis1", "<i8")
        coords = array("/stations/block0_values", "<f4").reshape(len(station_ids), 2)
    if not stamps.is_unique or not stamps.is_monotonic_increasing or len(ids) != 36:
        raise ValueError("Unexpected AQI-36 time or station grid")
    reindex = pd.Index(station_ids).get_indexer(ids)
    if (reindex < 0).any():
        raise ValueError("Missing AQI station locations")
    frame = pd.DataFrame(values, index=stamps, columns=ids).asfreq("h")
    return frame, coords[reindex]


def edges_for(coords):
    radians = np.deg2rad(coords)
    lat, lon = radians.T
    distances = (np.sin((lat[:, None] - lat) / 2)**2
                 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2)**2)
    np.fill_diagonal(distances, np.inf)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(coords)))
    graph.add_edges_from((i, int(j)) for i, nearest in enumerate(np.argsort(distances, axis=1)[:, :4])
                         for j in nearest)
    rewired = graph.copy()
    nx.double_edge_swap(rewired, nswap=10 * graph.number_of_edges(), max_tries=10000, seed=SEED)
    if dict(graph.degree()) != dict(rewired.degree()) or set(graph.edges()) == set(rewired.edges()):
        raise ValueError("AQI graph rewiring did not produce the intended degree-matched control")
    return {"self": np.empty((2, 0), dtype=np.int64),
            "distance_graph": np.asarray(list(graph.to_directed().edges()), dtype=np.int64).T,
            "rewired_graph": np.asarray(list(rewired.to_directed().edges()), dtype=np.int64).T}


def prepare(frame):
    starts = np.flatnonzero(frame.index.hour == 0)
    starts = starts[(starts >= HISTORY + LEAD - 1) & (starts + HORIZON <= len(frame))]
    fit, val, test = np.split(np.arange(len(starts)), [int(0.7 * len(starts)), int(0.85 * len(starts))])
    end_fit = starts[fit[-1]] + HORIZON
    raw = frame.to_numpy(dtype=np.float32)
    mean, scale = float(np.nanmean(raw[:end_fit])), float(np.nanstd(raw[:end_fit]))
    if scale <= 0:
        raise ValueError("AQI-36 training variation is missing")
    offsets = np.arange(-HISTORY + 1, 1) - LEAD
    history = raw[starts[:, None] + offsets].transpose(0, 2, 1)
    slots = starts[:, None] + np.arange(HORIZON)
    target = raw[slots].transpose(0, 2, 1)
    recent_idx = np.argmax(np.isfinite(history[..., ::-1]), axis=-1)
    last = np.take_along_axis(history, (HISTORY - 1 - recent_idx)[..., None], axis=-1)
    last = np.where(np.isfinite(last), last, mean)
    persistence = np.broadcast_to(last, target.shape)
    weekly = raw[slots - 168].transpose(0, 2, 1)
    weekly = np.where(np.isfinite(weekly), weekly, persistence)
    day_hour = frame.index.hour.to_numpy()[slots]
    weekday = frame.index.dayofweek.to_numpy()[slots]
    calendar = np.stack([np.sin(day_hour * np.pi / 12), np.cos(day_hour * np.pi / 12),
                         np.sin(weekday * 2 * np.pi / 7), np.cos(weekday * 2 * np.pi / 7)], axis=-1)
    zone_calendar = np.repeat(calendar[:, None], frame.shape[1], axis=1)
    data = {
        "hist": torch.from_numpy(np.stack([np.nan_to_num((history - mean) / scale),
                                         np.isfinite(history)], axis=-1).astype(np.float32)),
        "xday": torch.from_numpy(zone_calendar.astype(np.float32)),
        "target": torch.from_numpy(np.nan_to_num((target - mean) / scale)),
        "mask": torch.from_numpy(np.isfinite(target)),
    }
    return starts, (fit, val, test), data, target, (persistence, weekly), (mean, scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/forecast_inputs_study/aqi36")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA/ROCm is unavailable")
    torch.set_num_threads(4)
    frame, coords = read_aqi(args.output / "small36.h5")
    starts, (fit, val, test), data, target, (recent, weekly), (mean, scale) = prepare(frame)
    configs = edges_for(coords)
    forecasts = {"last_observed": recent[test], "weekly": weekly[test]}
    shapes = {}

    def batches(days, shuffle=False):
        return train.DayBatches({name: values[days] for name, values in data.items()}, 16, shuffle, SEED)

    rocm = args.device.startswith("cuda") and torch.version.hip is not None
    with torch.backends.cudnn.flags(enabled=False) if rocm else nullcontext():
        for name, edges in configs.items():
            print(f"AQI-36 {name}: {edges.shape[1]} directed non-self edges", flush=True)
            torch.manual_seed(SEED)
            model = ScopeGAT(2, 4, edges, len(coords), None)
            config = {"device": args.device, "epochs": 20, "patience": 6, "lr": 0.001}
            info = train.fit(model, batches(fit, True), batches(val), config, {}, args.output / name)
            n_params = sum(p.numel() for p in model.parameters())
            shapes[name] = {"directed_edges": int(edges.shape[1]), "parameters": n_params,
                            "best_epoch": info["best_epoch"], "epochs": info["epochs"]}
            forecasts[name] = train.predict(model, batches(test), {}, args.device) * scale + mean

    actual = target[test]
    observed = np.isfinite(actual)
    daily_counts = observed.sum(axis=(1, 2))
    results, sums = {}, {}
    for name, predicted in forecasts.items():
        if predicted.shape != actual.shape or not np.isfinite(predicted[observed]).all():
            raise ValueError(f"Invalid predictions for {name}")
        err = np.where(observed, np.abs(predicted - actual), 0)
        sums[name] = err.sum(axis=(1, 2), dtype=np.float64)
        results[name] = {"mae": float(err[observed].mean()),
                         "mae_by_lead": (err.sum(axis=(0, 1)) / observed.sum(axis=(0, 1))).tolist()}
    periods = {name: [str(frame.index[starts[part[0]]].date()), str(frame.index[starts[part[-1]]].date())]
               for name, part in (("train", fit), ("validation", val), ("test", test))}
    report = {
        "dataset": "Torch Spatiotemporal AQI-36, Beijing PM2.5, observed readings",
        "source_sha256": wf.sha256(args.output / "small36.h5"),
        "stations": frame.shape[1], "lead_hours": list(range(LEAD, LEAD + HORIZON)),
        "history_hours": HISTORY, "seed": SEED, "unit": "µg/m³",
        "periods": periods, "test_observed_station_hours": int(observed.sum()),
        "scores": results, "models": shapes,
        "paired": {name: bootstrap.block_bootstrap(sums["distance_graph"], sums[name], daily_counts)
                   for name in ("self", "rewired_graph", "weekly")},
    }
    wf.publish_json(args.output / "summary.json", report)
    print({name: result["mae"] for name, result in results.items()}, flush=True)


if __name__ == "__main__":
    main()

"""Resumable local family fits, with isolated workers and source/model provenance.

Use the ROCm environment documented in docs/GAT_EXPERIMENTS.md. Run --prepare, then
start --run under a user service. GPU and CPU lanes each execute one job at a time.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT = ROOT / "runs/model_families/20261205"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, value):
    def clean(item):
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: clean(v) for key, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        return item
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def prepare(output):
    import yaml
    plan_path = output / "plan.json"
    if plan_path.exists():
        raise FileExistsError(f"Keep the existing plan or choose another output: {plan_path}")
    specifications = [
        ("gat_interconnects_curves", "GATv2: physical interconnectors", "c3s_gat_interconnects_curves_rolling", "gpu"),
        ("gat_self_curves", "GATv2: self loops", "c3s_gat_self_curves_rolling", "gpu"),
        ("gat_full_curves", "GATv2: full attention", "c3s_gat_full_curves_rolling", "gpu"),
        ("gat_jao_curves", "GATv2: JAO summaries", "c4s_gat_interconnects_jao_rolling", "gpu"),
        ("gat_constraints_curves", "GATv2: constraint nodes", "c4s_gat_interconnects_constraints_rolling", "gpu"),
        ("gru_mlp", "GRU–MLP", "c25_gru_mlp_asof", "gpu"),
        ("xgb_zone", "XGBoost: own-zone features", "c1_xgb_zone_asof", "cpu"),
        ("xgb_neighbours", "XGBoost: neighbour features", "c2_xgb_neighbours_asof", "cpu"),
        ("lear", "LEAR: static LASSO", None, "cpu"),
        ("naive", "Six deterministic price baselines", None, "cpu"),
    ]
    jobs = []
    for identifier, label, original, lane in specifications:
        if original:
            cfg = yaml.safe_load((ROOT / "configs/experiments" / (original + ".yaml")).read_text())
        else:
            cfg = {"model": "lear" if identifier == "lear" else "naive", "fit_splits": ["pretrain", "train"], "eval_splits": ["val", "test"]}
        cfg.pop("rolling", None)
        cfg.update(name="family_20261205_" + identifier, seed=0, device="cuda" if lane == "gpu" else "cpu")
        if lane == "cpu" and cfg["model"] == "asof":
            cfg.setdefault("params", {}).update(n_jobs=4, random_state=0)
        if cfg["model"] == "lear":
            cfg.update(weather=False, calibration="static", fallback="similar_day")
        path = ROOT / "configs/experiments/families" / (identifier + ".yaml")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        jobs.append({"id": identifier, "label": label, "name": cfg["name"], "lane": lane, "config": str(path.relative_to(ROOT)), "source_config": original})
    write_json(plan_path, {"schema_version": 1, "created_at": now(), "jobs": jobs,
        "protocol": "Static fits, seed 0, all available pretrain+train rows (2016-01-01 through 2024-03-31). Validation selects stopping; test only scores. No synthetic augmentation or rolling adaptation.",
        "periods": {"fit": ["2016-01-01", "2024-03-31"], "val": ["2024-04-01", "2025-03-31"], "test": ["2025-04-01", "2026-09-30"]}})
    update_status(output)
    print(plan_path)


def update_status(output):
    plan = json.loads((output / "plan.json").read_text())
    with (output / ".status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = []
        for job in plan["jobs"]:
            p = output / job["id"] / "status.json"
            jobs.append({**job, **(json.loads(p.read_text()) if p.exists() else {"status": "queued"})})
        write_json(output / "status.json", {**plan, "updated_at": now(), "jobs": jobs})
        public = ROOT / "runs/web-results"
        if public.is_dir():
            write_json(public / "family-training-status.json", json.loads((output / "status.json").read_text()))


def publish(output):
    """Serialize publication between independent CPU/GPU lanes."""
    with (output / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for cmd in ([sys.executable, str(ROOT / "scripts/reports/collect_models.py"), "--local-suite", str(output)],
                    [sys.executable, str(ROOT / "scripts/reports/results_web.py")]):
            result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if result.returncode:
                print("Report publication failed:", result.stderr[-3000:], flush=True)
                return
        print(f"Published completed family runs at {now()}", flush=True)


def worker(output, identifier):
    import numpy as np
    import torch
    import yaml
    from epgnn import train as training
    from epgnn.run import main as run_experiment

    plan = json.loads((output / "plan.json").read_text())
    job = next(j for j in plan["jobs"] if j["id"] == identifier)
    cfg = yaml.safe_load((ROOT / job["config"]).read_text())
    directory = output / identifier
    directory.mkdir(parents=True, exist_ok=True)
    if job["lane"] == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU job requires a working ROCm/CUDA interpreter; refusing CPU fallback")
    torch.set_num_threads(4)
    np.random.seed(0)
    sources = {}
    for source in sorted((ROOT / "epgnn").rglob("*.py")):
        relative = str(source.relative_to(ROOT))
        sources[relative] = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "text": source.read_text()}
    sources[job["config"]] = {"sha256": hashlib.sha256((ROOT / job["config"]).read_bytes()).hexdigest(), "text": (ROOT / job["config"]).read_text()}
    write_json(directory / "provenance.json", {"started_at": now(), "config": cfg, "sources": sources,
        "runtime": {"python": sys.version, "torch": str(torch.__version__), "rocm": torch.version.hip,
                    "device": torch.cuda.get_device_name(0) if job["lane"] == "gpu" else "CPU",
                    "fused_miopen_gru": False if torch.version.hip else None}})
    original_fit = training.fit

    def observed_fit(model, *args, **kwargs):
        write_json(directory / "architecture.json", {"class": type(model).__module__ + "." + type(model).__name__,
            "repr": str(model), "parameters": sum(p.numel() for p in model.parameters()),
            "modules": [{"path": name, "type": type(module).__name__, "repr": module.extra_repr(),
                         "own_parameters": sum(p.numel() for p in module.parameters(recurse=False))}
                        for name, module in model.named_modules()]})
        return original_fit(model, *args, **kwargs)

    training.fit = observed_fit
    context = torch.backends.cudnn.flags(enabled=False) if torch.version.hip else nullcontext()
    with context:
        if cfg["model"] == "naive":
            from epgnn.models.naive import run_suite
            records = run_suite(cfg)
        else:
            records = [run_experiment(str(ROOT / job["config"]))]
    for record in records:
        record["local_training"] = {"suite": str(output.relative_to(ROOT)), "job": identifier,
            "provenance": str((directory / "provenance.json").relative_to(ROOT)),
            "architecture": str((directory / "architecture.json").relative_to(ROOT)) if (directory / "architecture.json").exists() else None,
            "protocol": plan["protocol"], "fit_period": plan["periods"]["fit"]}
        write_json(ROOT / "results" / (record["name"] + ".json"), record)
    write_json(directory / "completed.json", {"finished_at": now(), "records": [r["name"] for r in records]})


def run_lane(output, lane):
    plan = json.loads((output / "plan.json").read_text())
    for job in [j for j in plan["jobs"] if j["lane"] == lane]:
        directory = output / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "completed.json").exists():
            continue
        start = time.time()
        write_json(directory / "status.json", {"status": "running", "started_at": now()})
        update_status(output)
        with (directory / "training.log").open("a", buffering=1) as log:
            env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--output", str(output), "--worker", job["id"]], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        state = "complete" if result.returncode == 0 and (directory / "completed.json").exists() else "failed"
        write_json(directory / "status.json", {"status": state, "finished_at": now(), "seconds": round(time.time() - start), "returncode": result.returncode})
        update_status(output)
        print(f"{job['id']}: {state}", flush=True)
        publish(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--worker")
    mode.add_argument("--lane", choices=["cpu", "gpu"])
    args = parser.parse_args()
    output = args.output.resolve()
    if args.prepare:
        prepare(output)
    elif args.worker:
        worker(output, args.worker)
    elif args.lane:
        with (output / ("." + args.lane + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_lane(output, args.lane)
    else:
        with (output / ".queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(run_lane, output, lane) for lane in ("gpu", "cpu")]
                for future in futures:
                    future.result()
        update_status(output)


if __name__ == "__main__":
    main()

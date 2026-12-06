"""Daily live forecast service; run with --help for preparation and scheduler commands."""
import argparse
import json
from pathlib import Path

from epgnn.paths import ROOT
from epgnn.live_forecast import weather


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'validate-weather', 'preview-weather', 'tick', 'outcomes', 'publish'])
    p.add_argument('--state', type=Path, default=ROOT / 'runs/live_forecast')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/web-results/latest-data.json')
    p.add_argument('--geography', type=Path, default=ROOT / 'configs/live_weather_geography.json')
    p.add_argument('--zones', type=Path, default=ROOT / 'configs/live_forecast_zones.json')
    p.add_argument('--features', type=Path, default=ROOT / 'features/v1/zone_features_hourly.parquet')
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'runs/gat_update_ablation/real_4_epochs/seed_0/recent/2026-08/model.pt')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/c3s_gat_interconnects_curves.yaml')
    p.add_argument('--device', default='cpu', help='Daily one-day inference is lightweight; cuda selects ROCm')
    p.add_argument('--refresh-preview', action='store_true', help='Rebuild a late preview; never changes a frozen forecast')
    return p


def main():
    args = parser().parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    zones = json.loads(args.zones.read_text())
    if args.command == 'prepare':
        weather.prepare(zones, args.state, args.features, json.loads(args.geography.read_text()))
        print('Weather adapter ready', flush=True)
    elif args.command == 'validate-weather':
        from epgnn.live_forecast.validation import evaluate
        evaluate(args, zones)
    else:
        from epgnn.live_forecast.service import run
        run(args, zones)


if __name__ == '__main__':
    main()

"""Build pinned population/area-weighted bidding-zone weather samples."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from epgnn.live_forecast.geography import build

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cache', type=Path, default=ROOT/'runs/live_forecast/geography-sources')
p.add_argument('--output', type=Path, default=ROOT/'configs/live_weather_geography.json')
p.add_argument('--country-url', required=True, help='Pinned Natural Earth 50m countries GeoJSON URL')
a = p.parse_args()
build(json.loads((ROOT/'configs/live_forecast_zones.json').read_text()), a.cache, a.output, a.country_url)

"""Retrospective, paired held-out weather and price checks; never selects a new model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from epgnn.live_forecast import features, weather
from epgnn.pipeline.zone_features import WEATHER
from epgnn.paths import ROOT
from epgnn.walk_forward import publish_json


def city_geography(zones):
    result = {'zones': {z['zone']: {'points': [{**z, 'point_id': z['zone']+'-city',
               'population_weight': 1., 'area_weight': 1.}]} for z in zones}}
    result['fingerprint'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result


def metrics(actual, pred):
    ok = np.isfinite(actual) & np.isfinite(pred)
    if not ok.any():
        return {'hours': 0, 'mae': None, 'rmse': None}
    error = actual[ok]-pred[ok]
    return {'hours': int(ok.sum()), 'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt((error**2).mean()))}


def evaluate(args, zones):
    geography = json.loads(args.geography.read_text())
    adapter = weather.load(args.state, geography)
    directory = args.state/'zone-weather-validation'/geography['fingerprint'][:16]
    directory.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp('2026-07-15', tz='UTC'), pd.Timestamp('2026-10-01', tz='UTC')
    historical = pd.read_parquet(args.features, filters=[('ts_utc', '>=', start), ('ts_utc', '<', end)])
    grid, _ = weather.fetch_grid(geography, start, end, directory/'zone-source', archive=True)
    city = city_geography(zones)
    point, _ = weather.fetch_grid(city, start, end, directory/'city-source', archive=True)

    # Isolate geography using identical calibration dates, design, anomaly baseline and price weights.
    weather.prepare_points(zones, args.state, args.features)
    source = pd.concat([pd.read_parquet(p) for p in sorted((args.state/'weather-calibration').glob('points-*.parquet'))], ignore_index=True)
    if source.empty:
        raise ValueError('The initial city weather calibration cache is needed for the matched control')
    source['point_id'] = source.zone+'-city'
    source = weather.aggregate(source, city)
    selected = pd.Series(False, index=source.index)
    for a, b in weather.CALIBRATION_WINDOWS:
        selected |= (source.ts_utc >= pd.Timestamp(a, tz='UTC')) & (source.ts_utc < pd.Timestamp(b, tz='UTC'))
    reference_2025 = pd.read_parquet(args.features, columns=['zone', 'ts_utc', *WEATHER],
        filters=[('ts_utc', '>=', pd.Timestamp('2025-01-01', tz='UTC')), ('ts_utc', '<', pd.Timestamp('2026-01-01', tz='UTC'))])
    matched_adapter = weather.fit_adapter(source[selected].merge(reference_2025, on=['zone', 'ts_utc'], validate='one_to_one'), reference_2025, city)
    publish_json(directory/'city-matched-adapter.json', matched_adapter)
    legacy_adapter = json.loads((args.state/'weather-adapter.json').read_text())
    legacy_point = point.drop(columns=['wind_power_proxy', 'solar_power_proxy'])
    adapted = {'zone_weighted': weather.apply(grid, adapter), 'city_matched': weather.apply(point, matched_adapter),
               'city_legacy': weather.apply(legacy_point, legacy_adapter)}
    for name, frame in adapted.items():
        frame.to_parquet(directory/f'{name}-weather.parquet', index=False)
    days = pd.date_range('2026-08-01', '2026-09-30').strftime('%Y-%m-%d').tolist()
    baseline = pd.read_parquet(args.checkpoint.parent/'predictions.parquet', filters=[('delivery_date', 'in', days)])
    valid = baseline[baseline.target_valid & baseline.actual.notna()].copy()
    prices = {'training_weather_reference': metrics(valid.actual.to_numpy(float), valid.prediction.to_numpy(float))}
    per_zone = {z: {'price': {'training_weather_reference': metrics(f.actual.to_numpy(float), f.prediction.to_numpy(float))}, 'weather': {}}
                for z, f in valid.groupby('zone')}
    for name, frame in adapted.items():
        replacement = features.replace_weather(historical, frame)
        zt, prediction, slots, _ = features.infer_many(replacement, directory/name, args.checkpoint, args.config, days, args.device)
        records = [{'zone': zone, 'ts_utc': pd.Timestamp(zt.hours[t], unit='ns', tz='UTC'), 'pred': float(prediction[z, d, k])}
                   for z, zone in enumerate(zt.zones) for d in range(len(days)) for k, t in enumerate(slots[d]) if t >= 0]
        rows = valid.merge(pd.DataFrame(records), on=['zone', 'ts_utc'], validate='one_to_one')
        if len(rows) != len(valid) or not np.isfinite(rows.pred.to_numpy(float)).all():
            raise ValueError('Weather variants must retain exactly the same price scoring cohort')
        prices[name] = metrics(rows.actual.to_numpy(float), rows.pred.to_numpy(float))
        for zone, group in rows.groupby('zone'):
            per_zone[zone]['price'][name] = metrics(group.actual.to_numpy(float), group.pred.to_numpy(float))
        print(f'{name}: held-out price MAE {prices[name]["mae"]:.4f}', flush=True)
    weather_scores = {}
    truth = historical[historical.ts_utc >= pd.Timestamp('2026-08-01', tz='UTC')][['zone', 'ts_utc', *WEATHER]]
    for name, frame in adapted.items():
        matched = truth.merge(frame, on=['zone', 'ts_utc'], validate='one_to_one', suffixes=('_true', '_proxy'))
        weather_scores[name] = {col: metrics(matched[col+'_true'].to_numpy(float), matched[col+'_proxy'].to_numpy(float)) for col in WEATHER}
        for zone, group in matched.groupby('zone'):
            per_zone.setdefault(zone, {'price': {}, 'weather': {}})['weather'][name] = {col: metrics(group[col+'_true'].to_numpy(float), group[col+'_proxy'].to_numpy(float)) for col in WEATHER}
    result = {'schema_version': 1, 'geography_fingerprint': geography['fingerprint'],
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), 'period': ['2026-08-01', '2026-09-30'],
              'calibration_windows': weather.CALIBRATION_WINDOWS, 'price': prices, 'weather': weather_scores, 'by_zone': per_zone,
              'interpretation': 'Exploratory retrospective comparison on previously inspected dates; archived forecasts do not prove historical issue-time availability. Same saved GAT weights and scoring hours throughout. City-matched and zone-weighted controls share calibration dates, design and anomaly reference; city-legacy reproduces the previous full-year point adapter.'}
    publish_json(directory/'comparison.json', result)
    publish_json(ROOT/'results/live_weather_comparison.json', result)
    print(json.dumps(prices, indent=2), flush=True)
    return result

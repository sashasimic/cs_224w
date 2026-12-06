"""Explicit adapter from representative-point weather to the model's zone features."""
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib

import numpy as np
import pandas as pd

from epgnn.live_forecast import feeds
from epgnn.pipeline.zone_features import WEATHER
from epgnn.walk_forward import publish_json


def design(frame):
    t, w, s = (frame[c].to_numpy(float) for c in feeds.WEATHER_COLUMNS)
    hours = frame.ts_utc.dt.hour.to_numpy()
    months = frame.ts_utc.dt.month.to_numpy()
    base = np.column_stack([t, w, w*w, w*w*w, s, s*t,
                            np.sin(hours*np.pi/12), np.cos(hours*np.pi/12),
                            np.sin((months-1)*np.pi/6), np.cos((months-1)*np.pi/6)])
    if "wind_power_proxy" in frame:
        base = np.column_stack([base, frame.wind_power_proxy, frame.solar_power_proxy])
    return base


def prepare_points(zones, state, historical_features):
    """Fit weather-only ridge mappings on 2025; never use electricity prices."""
    destination = state / 'weather-adapter.json'
    if destination.exists():
        return json.loads(destination.read_text())
    cache = state / 'weather-calibration'
    cache.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp('2025-01-01', tz='UTC'), pd.Timestamp('2026-01-01', tz='UTC')
    parts = []
    for i in range(0, len(zones), 5):
        group = zones[i:i+5]
        path = cache / f'points-{i:02d}.parquet'
        if path.exists():
            frame = pd.read_parquet(path)
        else:
            for attempt in range(4):
                try:
                    frame, _ = feeds.weather(group, start, end, cache / 'receipts', archive=True)
                    break
                except RuntimeError:
                    if attempt == 3:
                        raise
                    time.sleep(35)
            frame.to_parquet(path, index=False)
            # The public research endpoint counts large multi-location queries towards its rate limit.
            if i + 5 < len(zones):
                time.sleep(12)
        print(f'Weather calibration: {min(i+5, len(zones))}/{len(zones)} locations captured', flush=True)
        parts.append(frame)
    historical = pd.read_parquet(historical_features, columns=['zone', 'ts_utc', *WEATHER],
                                 filters=[('ts_utc', '>=', start), ('ts_utc', '<', end)])
    joined = pd.concat(parts).merge(historical, on=['zone', 'ts_utc'], validate='one_to_one')
    mappings = {}
    for zone in zones:
        frame = joined[joined.zone == zone['zone']]
        x, y = design(frame), frame[list(WEATHER)].to_numpy(float)
        ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        if ok.sum() < 1000:
            raise ValueError(f'Insufficient calibration overlap for {zone["zone"]}')
        x, y = x[ok], y[ok]
        mean, std = x.mean(0), x.std(0) + 1e-6
        a = np.column_stack([np.ones(len(x)), (x-mean)/std])
        penalty = np.eye(a.shape[1]) * 10
        penalty[0, 0] = 0
        coef = np.linalg.solve(a.T @ a + penalty, a.T @ y)
        mappings[zone['zone']] = {'mean': mean.tolist(), 'std': std.tolist(), 'coef': coef.tolist(),
                                  'hours': int(ok.sum()), 'fit_rmse': np.sqrt(((a @ coef-y)**2).mean(0)).tolist()}
    result = {'version': 1, 'created_at': feeds.now(), 'period': ['2025-01-01', '2025-12-31'],
              'method': 'Per-zone ridge regression of representative-point historical forecasts onto historical zone weather; no price labels',
              'targets': list(WEATHER), 'locations': zones, 'mappings': mappings}
    publish_json(destination, result)
    return result


def apply(frame, adapter):
    result = frame[['zone', 'ts_utc']].copy()
    for col in WEATHER:
        result[col] = np.nan
    for zone, group in frame.groupby('zone'):
        mapping = adapter['mappings'][zone]
        x = design(group)
        a = np.column_stack([np.ones(len(x)), (x-np.array(mapping['mean']))/np.array(mapping['std'])])
        prediction = a @ np.array(mapping['coef'])
        prediction[:, 2:] = np.clip(prediction[:, 2:], 0, 1)
        prediction[group.shortwave_radiation.to_numpy() <= 0, 3] = 0
        if 'climatology' in mapping:
            prediction[:, 1] = prediction[:, 0] - reference(group.ts_utc, mapping['climatology'])
        result.loc[group.index, list(WEATHER)] = prediction
    return result


CALIBRATION_WINDOWS = [(f'2025-{m:02d}-01', f'2025-{m:02d}-15') for m in (1, 4, 7, 10)]


def adapter_path(state, geography):
    return state / f"weather-adapter-zone-{geography['fingerprint'][:16]}.json"


def load(state, geography):
    actual = hashlib.sha256(json.dumps({k: v for k, v in geography.items() if k != 'fingerprint'}, sort_keys=True).encode()).hexdigest()
    if actual != geography['fingerprint']:
        raise ValueError('Sampling geography was edited without rebuilding its fingerprint')
    adapter = json.loads(adapter_path(state, geography).read_text())
    if adapter.get('geography_fingerprint') != geography['fingerprint']:
        raise ValueError('Weather adapter was fitted for a different sampling geography')
    return adapter


def aggregate(frame, geography):
    """Population-average temperature; transform local wind/solar before area averaging.

    All configured samples must be present for an hour. Missing locations are not silently
    dropped or reweighted, which would change the effective geography.
    """
    points = pd.DataFrame([p for zone in geography['zones'].values() for p in zone['points']])
    point_zones = points.set_index('point_id').zone
    if not frame.zone.eq(frame.point_id.map(point_zones)).all():
        raise ValueError('Weather point is labelled with the wrong bidding zone')
    if frame.duplicated(['point_id', 'ts_utc']).any():
        raise ValueError('Duplicate point-hour weather input')
    unknown = set(frame.point_id) - set(points.point_id)
    if unknown:
        raise ValueError('Weather sample identity is not in the pinned geography')
    merged = frame.merge(points[['point_id', 'population_weight', 'area_weight']], on='point_id', validate='many_to_one')
    t, w, solar = (merged[c].to_numpy(float) for c in feeds.WEATHER_COLUMNS)
    wind = np.clip((w**3 - 3**3)/(12**3 - 3**3), 0, 1)
    wind[w >= 25] = 0
    pv = np.clip(solar/1000 * (1-.004*(t-25)), 0, 1)
    merged['wind_power_proxy'], merged['solar_power_proxy'] = wind, pv
    variables = [*feeds.WEATHER_COLUMNS, 'wind_power_proxy', 'solar_power_proxy']
    result = []
    for zone, group in merged.groupby('zone', sort=True):
        expected = {p['point_id'] for p in geography['zones'][zone]['points']}
        grid = group.pivot(index='ts_utc', columns='point_id', values=variables).reindex(columns=pd.MultiIndex.from_product([variables, sorted(expected)]))
        weights = points.set_index('point_id').loc[sorted(expected)]
        row = pd.DataFrame({'ts_utc': grid.index, 'zone': zone})
        for col in variables:
            values = grid[col].to_numpy(float)
            weight = weights.population_weight if col == 'temperature_2m' else weights.area_weight
            row[col] = np.where(np.isfinite(values).all(1), values @ weight.to_numpy(float), np.nan)
        result.append(row)
    return pd.concat(result, ignore_index=True)


def fetch_grid(geography, start, end, directory, archive=False):
    points = [p for z in geography['zones'].values() for p in z['points']]
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    cursor = start
    while cursor < end:
        stop = min(cursor + pd.Timedelta(days=14), end)
        for i in range(0, len(points), 6):
            jobs.append((cursor, stop, points[i:i+6]))
        cursor = stop

    def fetch(job):
        a, b, batch = job
        key = hashlib.sha256(json.dumps([a.isoformat(), b.isoformat(), batch, archive], sort_keys=True).encode()).hexdigest()
        path, metadata = directory / (key+'.parquet'), directory / (key+'.json')
        if path.exists() and metadata.exists():
            return pd.read_parquet(path), json.loads(metadata.read_text())
        for attempt in range(4):
            try:
                values, receipt = feeds.weather(batch, a, b, directory/'receipts', archive=archive)
                values = values[(values.ts_utc >= a) & (values.ts_utc < b)]
                values.to_parquet(path, index=False)
                publish_json(metadata, receipt)
                time.sleep(2)  # Bound the public API's multi-location request rate.
                return values, receipt
            except RuntimeError:
                if attempt == 3:
                    raise
                time.sleep(35)
    frames, receipts = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (values, receipt) in enumerate(pool.map(fetch, jobs), 1):
            frames.append(values); receipts.append(receipt)
            if i % 30 == 0 or i == len(jobs):
                print(f"Zone weather {start.date()}–{end.date()}: {i}/{len(jobs)} batches", flush=True)
    return aggregate(pd.concat(frames, ignore_index=True), geography), receipts


def reference(timestamps, climatology):
    # Store 365×24 reference values from (temp_pw - temp_anom), preserving the training product's
    # original baseline without estimating a new climatology from held-out weather.
    keys = timestamps.dt.strftime('%m-%d-%H')
    calendar = pd.date_range('2001-01-01', '2002-01-01', inclusive='left', freq='h').strftime('%m-%d-%H')
    mapping = dict(zip(calendar, climatology, strict=True))
    for hour in range(24):
        mapping[f'02-29-{hour:02d}'] = .5*(mapping[f'02-28-{hour:02d}'] + mapping[f'03-01-{hour:02d}'])
    return keys.map(mapping).to_numpy(float)


def fit_adapter(joined, historical, geography):
    mappings = {}
    for zone, _ in geography['zones'].items():
        frame = joined[joined.zone == zone]
        x, y = design(frame), frame[list(WEATHER)].to_numpy(float)
        ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        if ok.sum() < 1000:
            raise ValueError(f'Insufficient calibration overlap for {zone}')
        x, y = x[ok], y[ok]
        mean, std = x.mean(0), x.std(0) + 1e-6
        a = np.column_stack([np.ones(len(x)), (x-mean)/std])
        penalty = np.eye(a.shape[1])*10; penalty[0, 0] = 0
        coef = np.linalg.solve(a.T@a+penalty, a.T@y)
        h = historical[historical.zone == zone].sort_values('ts_utc')
        climatology = (h.temp_pw-h.temp_anom).to_numpy(float)
        if len(climatology) != 8760 or not np.isfinite(climatology).all():
            raise ValueError('The 2025 source climatology is incomplete')
        mappings[zone] = {'mean': mean.tolist(), 'std': std.tolist(), 'coef': coef.tolist(),
                          'climatology': climatology.tolist(), 'hours': int(ok.sum()),
                          'fit_rmse': np.sqrt(((a@coef-y)**2).mean(0)).tolist()}
    return {'version': 2, 'created_at': feeds.now(), 'geography_fingerprint': geography['fingerprint'],
            'period': CALIBRATION_WINDOWS, 'targets': list(WEATHER), 'mappings': mappings,
            'method': 'Zone population/area-weighted weather; ridge calibration on four seasonal fortnights in 2025, no prices; original temperature-anomaly reference preserved'}


def prepare(zones, state, historical_features, geography=None):
    if geography is None:
        return prepare_points(zones, state, historical_features)
    destination = adapter_path(state, geography)
    if destination.exists():
        return load(state, geography)
    cache = state/'zone-weather-calibration'/geography['fingerprint'][:16]
    parts = []
    for a, b in CALIBRATION_WINDOWS:
        frame, _ = fetch_grid(geography, pd.Timestamp(a, tz='UTC'), pd.Timestamp(b, tz='UTC'), cache, archive=True)
        parts.append(frame)
    historical = pd.read_parquet(historical_features, columns=['zone', 'ts_utc', *WEATHER],
        filters=[('ts_utc', '>=', pd.Timestamp('2025-01-01', tz='UTC')), ('ts_utc', '<', pd.Timestamp('2026-01-01', tz='UTC'))])
    joined = pd.concat(parts).merge(historical, on=['zone', 'ts_utc'], validate='one_to_one')
    adapter = fit_adapter(joined, historical, geography)
    publish_json(destination, adapter)
    (state/'weather-geographies').mkdir(parents=True, exist_ok=True)
    publish_json(state/'weather-geographies'/f"{geography['fingerprint']}.json", geography)
    return adapter

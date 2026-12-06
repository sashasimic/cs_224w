"""Locked daily capture, immutable cutoff forecasts, outcomes and public JSON projection."""
import fcntl
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from epgnn.live_forecast import feeds, features, weather
from epgnn.paths import ROOT
from epgnn.walk_forward import publish_json


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def numbers(values):
    return [round(float(value), 3) if np.isfinite(value) else None for value in values]


def freeze(directory, cutoff, clock):
    """Freeze only a completed pre-cutoff candidate. Replays leave the forecast bytes intact."""
    final = directory / 'forecast.json'
    candidate = read(directory / 'candidate.json')
    if final.exists() or clock < cutoff or candidate is None:
        return False
    if pd.Timestamp(candidate['generated_at']) > cutoff or pd.Timestamp(candidate['input_received_at']) > cutoff:
        raise ValueError('Late inputs cannot become a prospective forecast')
    candidate['status'] = 'frozen'
    candidate['frozen_at'] = clock.isoformat()
    publish_json(final, candidate)
    return True


def collect(args, zones, day, directory):
    first, end, cutoff = features.bounds(day)
    start = first.floor('D') - pd.Timedelta(days=18)
    token = feeds.credential()
    topology = read(ROOT / 'configs/live_forecast_graph.json')
    roster = {z['zone']: z for z in zones}
    receipts, prices, loads, flows = [], {}, {}, {}
    pairs = [(topology['zones'][a], topology['zones'][b]) for a, b in zip(*topology['edges'])]
    jobs = [('price', z['zone'], None) for z in zones] + [('load_fc', z['zone'], None) for z in zones]
    jobs += [('flow', a, b) for a, b in pairs]

    def fetch(job):
        kind, source, target = job
        # No current/future physical flows are requested. Auction inputs exclude the target day.
        limit = min(cutoff.floor('h'), pd.Timestamp(feeds.now()).floor('h')) if kind == 'flow' else first if kind == 'price' else end
        series, receipt = feeds.entsoe_series(kind, roster[source]['eic'], start, limit, token,
                                              directory / 'receipts', roster[target]['eic'] if target else None)
        return job, series, receipt

    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (job, series, receipt) in enumerate(pool.map(fetch, jobs), 1):
            kind, source, target = job
            receipts.append(receipt)
            if kind == 'price':
                prices[source] = series
            elif kind == 'load_fc':
                loads[source] = series
            else:
                flows[source, target] = series
            if index % 40 == 0:
                print(f'ENTSO-E: {index}/{len(jobs)} series checked', flush=True)
    hours = pd.date_range(start, end, freq='h', inclusive='left')
    imports = {}
    for zone in roster:
        links = [series.reindex(hours) * (1 if target == zone else -1)
                 for (source, target), series in flows.items() if zone in (source, target)]
        # Never treat an unavailable border as zero flow.
        imports[zone] = pd.concat(links, axis=1).sum(axis=1, min_count=len(links)) if links else pd.Series(np.nan, index=hours)
    geography = read(args.geography)
    raw_weather, weather_receipts = weather.fetch_grid(geography, start, end, directory / 'zone-weather')
    receipts.extend(weather_receipts)
    received = max(pd.Timestamp(r['received_at']) for r in receipts)
    adapted = weather.apply(raw_weather, weather.load(args.state, geography))
    frame = features.build(roster, start, end, day, prices, loads, imports, adapted, received)
    publish_json(directory / 'capture.json', {'received_at': received.isoformat(), 'receipts': receipts})
    return frame, received, receipts


def forecast(args, zones, day, directory, captured=None):
    capture_dir = args.state / 'captures' / pd.Timestamp(feeds.now()).strftime('%Y%m%dT%H%M%S')
    frame, received, receipts = collect(args, zones, day, capture_dir) if captured is None else captured
    capture_dir.mkdir(parents=True, exist_ok=True)
    _, _, cutoff = features.bounds(day)
    if received > cutoff and (directory / 'candidate.json').exists():
        freeze(directory, cutoff, pd.Timestamp(feeds.now()))
        return read(directory / 'forecast.json')
    zt, prediction, slots, checkpoint_sha = features.infer(frame, capture_dir, args.checkpoint, args.config, day, args.device)
    first, end, cutoff = features.bounds(day)
    generated = pd.Timestamp(feeds.now())
    selected = frame[frame.delivery_date == day]
    rows, usable = {}, 0
    for index, zone in enumerate(zt.zones):
        history = frame[(frame.zone == zone) & (frame.ts_utc < first) & (frame.ts_utc >= first-pd.Timedelta(days=7))]
        observed = frame[(frame.zone == zone) & (frame.ts_utc <= cutoff) & (frame.ts_utc > cutoff-pd.Timedelta(days=7))]
        own = selected[selected.zone == zone]
        weekly = own.price_lag168.to_numpy(float)
        quality = {'recent_price': float(history.price.notna().mean()), 'weekly_price': float(np.isfinite(weekly).mean()),
                   'load_forecast': float(own.load_fc.notna().mean()),
                   'weather': float(observed.temp_pw.notna().mean()),
                   'physical_imports': float(observed.net_import.notna().mean())}
        # BA/GB had no supervised price targets in the experiment; retain as context nodes only.
        supported = zone not in ('BA', 'GB') and min(quality['recent_price'], quality['weekly_price']) >= .9
        values = prediction[index] if supported else np.full(len(slots), np.nan)
        if supported and not np.isfinite(values).all():
            raise ValueError('Model returned non-finite prices')
        usable += int(supported)
        rows[zone] = {'gat': numbers(values), 'weekly': numbers(weekly), 'coverage': quality,
                      'supported': supported, 'reason': None if supported else 'No trained price target or insufficient recent auction prices'}
    if usable < 25:
        raise ValueError('Too few markets have sufficient recent auction prices; preserving the previous forecast')
    result = {'delivery_day': day, 'status': 'candidate' if generated <= cutoff and received <= cutoff else 'preview',
              'generated_at': generated.isoformat(), 'input_received_at': received.isoformat(), 'cutoff': cutoff.isoformat(),
              'hours': [pd.Timestamp(zt.hours[s], unit='ns', tz='UTC').isoformat() for s in slots],
              'zones': rows, 'model': {'name': 'Interconnector GAT, four-epoch recent adaptation, seed 0',
                                     'sha256': checkpoint_sha, 'training_through': '2026-07-31', 'daily_retraining': False},
              'weather_adapter_sha256': hashlib.sha256(weather.adapter_path(args.state, read(args.geography)).read_bytes()).hexdigest(),
              'weather': weather_description(args),
              'feature_sha256': hashlib.sha256((capture_dir / 'zone_features_hourly.parquet').read_bytes()).hexdigest(),
              'feed_summary': {status: sum(r['status'] == status for r in receipts) for status in sorted({r['status'] for r in receipts})},
              'forecast_markets': usable}
    if result['status'] == 'preview' and (directory / 'candidate.json').exists():
        freeze(directory, cutoff, generated)
        return read(directory / 'forecast.json')
    publish_json(directory / ('candidate.json' if result['status'] == 'candidate' else 'forecast.json'), result)
    print(f'{day}: {result["status"]}, GAT forecasts for {usable} markets', flush=True)
    return result


def refresh_outcomes(args, zones):
    token = feeds.credential()
    roster = {z['zone']: z for z in zones}
    days = sorted((args.state / 'days').glob('????-??-??'))[-7:]
    for directory in days:
        record = read(directory / 'forecast.json')
        if record is None:
            continue
        first, last, _ = features.bounds(directory.name)
        # Only request auctions that could have been published; existing forecasts are never inputs here.
        if pd.Timestamp(feeds.now()) < first - pd.Timedelta(hours=12):
            continue
        old = read(directory / 'outcomes.json', {'zones': {}})
        outcome = {'received_at': feeds.now(), 'zones': dict(old['zones'])}

        def fetch(zone):
            series, receipt = feeds.entsoe_series('price', roster[zone]['eic'], first, last, token,
                                                  args.state / 'outcome-receipts')
            return zone, numbers(series.reindex(pd.to_datetime(record['hours'], utc=True)).to_numpy()), receipt['status']

        source_status = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for zone, values, received_status in pool.map(fetch, [z for z in record['zones'] if z not in ('BA', 'GB')]):
                source_status.append(received_status)
                previous = outcome['zones'].get(zone, [None]*len(values))
                outcome['zones'][zone] = [a if a is not None else b for a, b in zip(values, previous, strict=True)]
        if source_status and all(s in ('unavailable', 'http_error', 'invalid_response') for s in source_status):
            raise RuntimeError('All auction outcome requests failed; preserving the previous results')
        outcome['received_at'] = feeds.now()
        publish_json(directory / 'outcomes.json', outcome)
        print(f'{directory.name}: auction outcomes refreshed', flush=True)


def publish(args):
    days = []
    for directory in sorted((args.state / 'days').glob('????-??-??'))[-32:]:
        record = read(directory / 'forecast.json') or read(directory / 'candidate.json')
        if record is None:
            continue
        # Explicit field list: raw data, provider queries and credentials never enter the public site.
        public = {key: record[key] for key in ('delivery_day', 'status', 'generated_at', 'input_received_at',
                   'cutoff', 'hours', 'zones', 'model', 'forecast_markets', 'feed_summary')}
        public['weather'] = record.get('weather')
        public['comparison'] = record.get('comparison')
        public['outcomes'] = read(directory / 'outcomes.json')
        days.append(public)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    geography = read(getattr(args, 'geography', ROOT / 'configs/live_weather_geography.json'))
    validation = read(ROOT / 'results/live_weather_comparison.json')
    if validation and geography and validation['geography_fingerprint'] != geography['fingerprint']:
        validation = None
    publish_json(args.output, {'schema_version': 1, 'published_at': feeds.now(), 'status': read(args.state / 'status.json'),
                              'schedule': 'Inputs 09:00, 09:25 and 09:45 UTC; freeze 10:05 UTC; auction results 13:30 and 18:30 UTC daily',
                              'weather_geography': geography, 'weather_validation': validation,
                              'weather_note': 'Weather sampled across bidding-zone polygons. Population-weighted temperature and land-area-weighted wind/solar proxies are calibrated to the training features; this remains an approximation, not exact PECD weather.',
                              'days': days})


def weather_description(args):
    geography = read(args.geography)
    return {'kind': 'bidding_zone', 'geography_fingerprint': geography['fingerprint'],
            'name': geography['name'], 'samples': sum(len(r['points']) for r in geography['zones'].values()),
            'note': 'Six samples per bidding zone. Temperature uses population weights; wind/solar proxies use land-area weights and calibration. This is an approximate operational replacement for PECD reanalysis.'}


def preview_weather(args, zones):
    """Replace only weather in a late preview; keep the prior preview and every frozen day intact."""
    eligible = [(p, read(p/'forecast.json')) for p in sorted((args.state/'days').glob('????-??-??'))]
    eligible = [(p, r) for p, r in eligible if r and r['status'] == 'preview']
    if not eligible:
        raise ValueError('No late preview exists; frozen forecasts cannot be replaced')
    directory, original = eligible[-1]
    if pd.Timestamp(feeds.now()) >= features.bounds(directory.name)[1]:
        raise ValueError('The latest preview is already past delivery; leave it immutable')
    source = None
    for path in sorted((args.state/'captures').glob('*/zone_features_hourly.parquet')):
        if hashlib.sha256(path.read_bytes()).hexdigest() == original['feature_sha256']:
            source = path
            break
    if source is None:
        raise ValueError('The preview input snapshot could not be found')
    frame = pd.read_parquet(source)
    geography = read(args.geography)
    captured = args.state/'weather-preview-captures'/pd.Timestamp(feeds.now()).strftime('%Y%m%dT%H%M%S')
    values, receipts = weather.fetch_grid(geography, frame.ts_utc.min(), frame.ts_utc.max()+pd.Timedelta(hours=1), captured)
    adapted = weather.apply(values, weather.load(args.state, geography))
    adapted.loc[adapted.ts_utc > features.bounds(directory.name)[2], list(weather.WEATHER)] = np.nan
    frame = features.replace_weather(frame, adapted)
    received = max(pd.Timestamp(r['received_at']) for r in receipts)
    archive = directory/'alternatives'; archive.mkdir(exist_ok=True)
    old_hash = hashlib.sha256((directory/'forecast.json').read_bytes()).hexdigest()
    publish_json(archive/f'{old_hash}.json', original)
    result = forecast(args, zones, directory.name, directory, captured=(frame, received, receipts))
    result['weather_only_replacement_of'] = original['feature_sha256']
    result['weather_capture_directory'] = str(captured.relative_to(args.state))
    result['comparison'] = original.get('comparison') or {
        'name': 'Earlier city-point preview', 'generated_at': original['generated_at'],
        'note': 'Same price/load/flow snapshot and model weights; weather source, aggregation and calibration differ.',
        'zones': {z: r['gat'] for z, r in original['zones'].items()}}
    publish_json(directory/'forecast.json', result)


def tick(args, zones):
    clock = pd.Timestamp(feeds.now())
    day = (clock.tz_convert('Europe/Brussels') + pd.DateOffset(days=1)).strftime('%Y-%m-%d')
    directory = args.state / 'days' / day
    directory.mkdir(parents=True, exist_ok=True)
    _, _, cutoff = features.bounds(day)
    # On restart also seal yesterday's completed candidate without fetching new inputs.
    for pending in (args.state / 'days').glob('????-??-??'):
        freeze(pending, features.bounds(pending.name)[2], clock)
    if (directory / 'forecast.json').exists():
        record = read(directory / 'forecast.json')
        if record['status'] == 'frozen' or not args.refresh_preview:
            return
    if not weather.adapter_path(args.state, read(args.geography)).exists():
        raise ValueError('Run prepare once to calibrate weather before starting daily forecasts')
    forecast(args, zones, day, directory)


def status(args, ok, **fields):
    previous = read(args.state / 'status.json', {})
    operations = previous.get('operations', {})
    entry = {'last_attempt_at': feeds.now(), 'operation': args.command, 'ok': ok, **fields}
    operations[args.command] = entry
    publish_json(args.state / 'status.json', {**entry, 'operations': operations})


def run(args, zones):
    with (args.state / 'service.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another daily service operation is active; skipping this duplicate', flush=True)
            return
        if args.command == 'publish':
            publish(args)
            return
        try:
            {'tick': tick, 'outcomes': refresh_outcomes, 'preview-weather': preview_weather}[args.command](args, zones)
            status(args, True)
        except Exception as error:
            # URLs in urllib errors can contain the private token. Persist only the exception class.
            status(args, False, error=type(error).__name__,
                   message='Update failed; the previous successful forecast has been retained. See private receipts.')
            publish(args)
            print(f'Daily {args.command} failed ({type(error).__name__}); previous forecast retained', flush=True)
            raise SystemExit(1) from None
        publish(args)

"""Cutoff-aware features and inference using the saved experiment scalers and weights."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn.data.scaling import ZScaler
from epgnn.models import gat_scope
from epgnn.paths import ROOT
from epgnn.pipeline.zone_features import WEATHER, add_calendar, add_weather


def bounds(delivery_day):
    first = pd.Timestamp(delivery_day, tz='Europe/Brussels')
    last = first + pd.DateOffset(days=1)
    cutoff = pd.Timestamp(delivery_day, tz='UTC') - pd.Timedelta(days=1) + pd.Timedelta(hours=10)
    return first.tz_convert('UTC'), last.tz_convert('UTC'), cutoff


def build(zones, start, end, delivery_day, prices, loads, imports, weather, received_at):
    hours = pd.date_range(start, end, freq='h', inclusive='left')
    frame = pd.MultiIndex.from_product([sorted(zones), hours], names=['zone', 'ts_utc']).to_frame(index=False)
    for name, records in [('price', prices), ('load_fc', loads), ('net_import', imports)]:
        values = {(zone, timestamp): value for zone, series in records.items() for timestamp, value in series.items()}
        frame[name] = [values.get((z, t), np.nan) for z, t in zip(frame.zone, frame.ts_utc)]
    first, _, cutoff = bounds(delivery_day)
    # Target-day prices can already exist during a late preview; never feed them to the model.
    frame.loc[frame.ts_utc >= first, 'price'] = np.nan
    frame.loc[frame.ts_utc + pd.Timedelta(hours=1) > min(cutoff, received_at), 'net_import'] = np.nan
    frame['has_price'] = frame.price.notna()
    local = frame.ts_utc.dt.tz_convert('Europe/Brussels')
    frame['delivery_date'] = local.dt.strftime('%Y-%m-%d')
    frame['hour_local'], frame['dow'], frame['month'] = local.dt.hour, local.dt.day_of_week, local.dt.month
    frame = frame.merge(weather, on=['zone', 'ts_utc'], how='left', validate='one_to_one')
    # Weather is a forecast product, but only past valid hours enter this observed-weather architecture.
    frame.loc[frame.ts_utc > cutoff, list(WEATHER)] = np.nan
    group = frame.groupby('zone', sort=False)
    for hours_lag in (24, 168):
        frame[f'price_lag{hours_lag}'] = group.price.shift(hours_lag)
    frame['net_import_lag48'] = group.net_import.shift(48)
    for col in WEATHER:
        frame[f'{col}_lag24'] = group[col].shift(24)
    add_calendar(frame)
    add_weather(frame)
    return frame


def infer_many(frame, directory, checkpoint, config, delivery_days, device='cpu'):
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / 'zone_features_hourly.parquet', index=False)
    cfg = yaml.safe_load(config.read_text())
    zt, inputs, hist_cols, day_cols = gat_scope.load_inputs(cfg, directory, guard_price_lag24=True)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    data = inputs.copy()
    for name in ('hist', 'xday', 'curves'):
        scaler = ZScaler()
        scaler.mean = np.array(state['scalers'][name]['mean'])
        scaler.std = np.array(state['scalers'][name]['std'])
        data[name] = torch.as_tensor(scaler.transform(inputs[name]))
    topology = json.loads((ROOT / 'configs/live_forecast_graph.json').read_text())
    if topology['zones'] != zt.zones or cfg['graph'] != 'interconnects':
        raise ValueError('Checkpoint graph and live zone order must agree')
    edges = np.array(topology['edges'], dtype=np.int64)
    # PE is included in state_dict; use that exact training basis, avoiding eigenvector sign differences.
    pe = state['model'].get('pe')
    model = gat_scope.build_model(cfg, zt.zones, edges, pe, len(hist_cols), len(day_cols))
    model.load_state_dict(state['model'], strict=True)
    days = np.flatnonzero(np.isin(zt.days, delivery_days))
    if len(days) != len(delivery_days) or (zt.cutoff[days] < 168).any():
        raise ValueError('Insufficient history for the requested forecast day')
    torch.set_num_threads(2)
    prediction = gat_scope.predict_prices(model, data, zt, days, 8, 168, {}, device)
    return zt, prediction, zt.slots[days], hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def infer(frame, directory, checkpoint, config, delivery_day, device='cpu'):
    zt, prediction, slots, sha = infer_many(frame, directory, checkpoint, config, [delivery_day], device)
    valid = slots[0][slots[0] >= 0]
    return zt, prediction[:, 0, :len(valid)], valid, sha


def replace_weather(frame, adapted):
    result = frame.drop(columns=list(WEATHER)).merge(adapted[['zone', 'ts_utc', *WEATHER]],
        on=['zone', 'ts_utc'], how='left', validate='one_to_one').sort_values(['zone', 'ts_utc']).reset_index(drop=True)
    for col in WEATHER:
        result[f'{col}_lag24'] = result.groupby('zone', sort=False)[col].shift(24)
    add_weather(result)
    return result

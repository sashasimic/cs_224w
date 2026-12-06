"""ENTSO-E and Open-Meteo capture with credential-free receipt records.

The A44 handling follows the earlier forecast_service/feed.py implementation,
including primary-auction selection and complete sub-hour aggregation.
"""

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from epgnn.walk_forward import publish_json

ENTSOE = 'https://web-api.tp.entsoe.eu/api'
WEATHER = 'https://api.open-meteo.com/v1/forecast'
WEATHER_ARCHIVE = 'https://historical-forecast-api.open-meteo.com/v1/forecast'
WEATHER_COLUMNS = ('temperature_2m', 'wind_speed_100m', 'shortwave_radiation')
RESOLUTIONS = {'PT15M': 15, 'PT30M': 30, 'PT60M': 60}


def now():
    return datetime.now(timezone.utc).isoformat()


def credential():
    token = os.environ.get('ENTSOE_API_TOKEN') or os.environ.get('ENTSOE_API_KEY')
    if not token:
        path = Path(os.environ.get('ENTSOE_TOKEN_FILE', '~/.config/epgnn-forecast/entsoe.token')).expanduser()
        token = path.read_text().strip()
    if not token.strip():
        raise ValueError('The configured ENTSO-E token is empty')
    return token.strip()


def capture(endpoint, params, directory, secret=None, timeout=25):
    """Retain receipts and raw payloads privately, with sanitized failure messages."""
    directory.mkdir(parents=True, exist_ok=True)
    public_params = {key: value for key, value in params.items() if key != 'securityToken'}
    key = hashlib.sha256(json.dumps([endpoint, public_params], sort_keys=True).encode()).hexdigest()
    received = now()
    payload = None
    status, http = 'unavailable', None
    for attempt in range(2):
        try:
            url = endpoint + '?' + urllib.parse.urlencode(params)
            request = urllib.request.Request(url, headers={'User-Agent': 'EPGNN-Research/1.0'})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                http = response.status
                payload = response.read(40_000_001)
            if len(payload) > 40_000_000:
                raise ValueError('Oversized source response')
            status = 'ok'
            break
        except urllib.error.HTTPError as error:
            http = error.code
            status = 'http_error'
            if http == 400:
                payload = error.read(1_000_000)
                status = 'ok'  # Parse the acknowledgement, distinguishing no data from rejection.
                break
            if http < 500:
                break
        except (OSError, ValueError):
            status = 'unavailable'
        if attempt == 0:
            time.sleep(1)
    received = now()
    if payload is not None and secret and secret.encode() in payload:
        payload, status = None, 'invalid_response'
    receipt = {'endpoint': endpoint, 'parameters': public_params, 'received_at': received,
               'status': status, 'request_id': key, 'http_status': http, 'sha256': hashlib.sha256(payload).hexdigest() if payload else None}
    if payload:
        (directory / (key + '.raw')).write_bytes(payload)
    publish_json(directory / (key + '.json'), receipt)
    return payload, receipt


def parse_entsoe(payload, kind, start, end, source_eic, target_eic=None):
    """Aggregate complete hours, preferring the finest available native resolution."""
    root = ET.fromstring(payload)
    for element in root.iter():
        element.tag = element.tag.rsplit('}', 1)[-1]
    if root.tag == 'Acknowledgement_MarketDocument':
        messages = ' '.join(element.text or '' for element in root.findall('.//Reason/text')).lower()
        if 'no matching data' in messages or 'no data' in messages:
            return pd.Series(dtype=float)
        raise ValueError('ENTSO-E rejected the request')
    expected = {'price': 'A44', 'load_fc': 'A65', 'flow': 'A11'}[kind]
    if root.findtext('type') != expected:
        raise ValueError('Unexpected ENTSO-E document type')
    grids = {}
    for series in root.findall('TimeSeries'):
        if kind == 'price':
            if series.findtext('contract_MarketAgreement.type', 'A01') != 'A01':
                continue
            if series.findtext('classificationSequence_AttributeInstanceComponent.position') not in (None, '1'):
                continue
            if any(series.findtext(side + '_Domain.mRID') != source_eic for side in ('in', 'out')):
                raise ValueError('Unexpected price area')
            if series.findtext('currency_Unit.name') != 'EUR' or series.findtext('price_Measure_Unit.name') != 'MWH':
                raise ValueError('Unexpected price currency or unit')
        else:
            if kind == 'load_fc':
                area = series.findtext('outBiddingZone_Domain.mRID') or series.findtext('out_Domain.mRID')
                if area != source_eic or root.findtext('process.processType') not in (None, 'A01'):
                    raise ValueError('Unexpected load area or process')
            if series.findtext('quantity_Measure_Unit.name') not in ('MAW', 'MW'):
                raise ValueError('Unexpected quantity unit')
            if kind == 'flow' and (series.findtext('out_Domain.mRID') != source_eic
                                   or series.findtext('in_Domain.mRID') != target_eic):
                raise ValueError('Unexpected flow direction')
        curve = series.findtext('curveType', 'A01')
        if curve not in ('A01', 'A03'):
            raise ValueError('Unsupported time-series curve')
        for period in series.findall('Period'):
            minutes = RESOLUTIONS.get(period.findtext('resolution'))
            if minutes is None:
                raise ValueError('Unsupported source resolution')
            first = pd.Timestamp(period.findtext('timeInterval/start'))
            last = pd.Timestamp(period.findtext('timeInterval/end'))
            if first.tzinfo is None or last.tzinfo is None or last <= first:
                raise ValueError('Invalid source period')
            step = pd.Timedelta(minutes=minutes)
            if (last - first) % step or first.value % step.value:
                raise ValueError('Misaligned source period')
            length = int((last - first) / step)
            points = {}
            field = 'price.amount' if kind == 'price' else 'quantity'
            for point in period.findall('Point'):
                position = int(point.findtext('position', '0')) - 1
                value = float(point.findtext(field, 'nan'))
                if not 0 <= position < length or position in points:
                    raise ValueError('Invalid or duplicate source position')
                points[position] = value if np.isfinite(value) else np.nan
            offered = grids.setdefault(minutes, {})
            previous = np.nan
            for position in range(length):
                if position in points:
                    previous = points[position]
                timestamp = first + position * step
                if start <= timestamp < end:
                    value = previous if curve == 'A03' else points.get(position, np.nan)
                    if timestamp in offered and not np.isclose(offered[timestamp], value, equal_nan=True):
                        value = np.nan
                    offered[timestamp] = value
    hours = pd.date_range(start, end, freq='h', inclusive='left')
    result = pd.Series(np.nan, index=hours, dtype=float)
    for timestamp in hours:
        for minutes, values in sorted(grids.items()):
            slots = [timestamp + pd.Timedelta(minutes=k) for k in range(0, 60, minutes)]
            if any(slot in values for slot in slots):
                parts = [values.get(slot, np.nan) for slot in slots]
                result.loc[timestamp] = np.mean(parts) if np.isfinite(parts).all() else np.nan
                break
    return result


def entsoe_series(kind, eic, start, end, token, directory, target=None):
    params = {'documentType': {'price': 'A44', 'load_fc': 'A65', 'flow': 'A11'}[kind],
              'periodStart': start.strftime('%Y%m%d%H%M'), 'periodEnd': end.strftime('%Y%m%d%H%M'),
              'securityToken': token}
    if kind == 'price':
        params.update({'in_Domain': eic, 'out_Domain': eic, 'contract_MarketAgreement.Type': 'A01'})
    elif kind == 'load_fc':
        params.update({'outBiddingZone_Domain': eic, 'processType': 'A01'})
    else:
        params.update({'out_Domain': eic, 'in_Domain': target})
    raw, receipt = capture(ENTSOE, params, directory, secret=token)
    series = pd.Series(dtype=float)
    if raw is not None:
        try:
            series = parse_entsoe(raw, kind, start, end, eic, target)
        except (ValueError, ET.ParseError):
            receipt['status'] = 'invalid_response'
    receipt['complete_hours'] = int(series.notna().sum())
    if receipt['status'] == 'ok' and receipt['complete_hours'] == 0:
        receipt['status'] = 'no_data'
    receipt['series'] = kind
    publish_json(directory / (receipt['request_id'] + '.json'), receipt)
    return series, receipt


def weather(zones, start, end, directory, archive=False):
    params = {'latitude': ','.join(str(zone['latitude']) for zone in zones),
              'longitude': ','.join(str(zone['longitude']) for zone in zones),
              'hourly': ','.join(WEATHER_COLUMNS), 'wind_speed_unit': 'ms', 'timezone': 'GMT',
              'timeformat': 'unixtime', 'start_date': start.strftime('%Y-%m-%d'),
              'end_date': (end - pd.Timedelta(seconds=1)).strftime('%Y-%m-%d')}
    raw, receipt = capture(WEATHER_ARCHIVE if archive else WEATHER, params, directory, timeout=60)
    if raw is None:
        raise RuntimeError('Weather provider did not return a usable response')
    records = json.loads(raw)
    records = records if isinstance(records, list) else [records]
    if len(records) != len(zones):
        raise ValueError('Weather response has an unexpected number of locations')
    frames = []
    for zone, record in zip(zones, records, strict=True):
        if abs(record['latitude'] - zone['latitude']) > .6 or abs(record['longitude'] - zone['longitude']) > .6:
            raise ValueError('Weather response location differs from the request')
        units = record.get('hourly_units', {})
        if any(units.get(k) != v for k, v in zip(WEATHER_COLUMNS, ('°C', 'm/s', 'W/m²'))):
            raise ValueError('Unexpected weather units')
        hourly = record['hourly']
        frame = pd.DataFrame({name: hourly[name] for name in WEATHER_COLUMNS})
        frame['ts_utc'] = pd.to_datetime(hourly['time'], unit='s', utc=True)
        frame['zone'] = zone['zone']
        if 'point_id' in zone:
            frame['point_id'] = zone['point_id']
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    keys = ['ts_utc', 'point_id'] if 'point_id' in frame else ['ts_utc', 'zone']
    if frame.duplicated(keys).any():
        raise ValueError('Duplicate weather source hours')
    return frame, receipt

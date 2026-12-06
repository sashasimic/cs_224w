"""Capture an independent historical extension; never alter pinned experiment inputs.

ENTSO-E auction prices/load/flows, zone-weighted Open-Meteo weather proxies, and
JAO CORE final domains have separate receipts, coverage and availability metadata.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from epgnn.live_forecast import feeds, weather
from epgnn.paths import dataset_path
from epgnn.pipeline import constraints as K, zone_features
from epgnn.walk_forward import publish_json, sha256


def atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix('.partial')
    frame.to_parquet(part, index=False)
    part.replace(path)


def entsoe(output, start, end, roster, topology):
    token = feeds.credential()
    pairs = [(topology['zones'][a], topology['zones'][b]) for a,b in zip(*topology['edges'])]
    windows = []
    cursor = start
    while cursor < end:
        stop = min((cursor + pd.offsets.MonthBegin(1)).normalize(), end)
        windows.append((cursor, stop)); cursor = stop
    jobs = [(kind,z,None,a,b) for kind in ('price','load_fc') for z in roster for a,b in windows]
    jobs += [('flow',a,b,lo,hi) for a,b in pairs for lo,hi in windows]
    def fetch(job):
        kind,zone,target,a,b=job
        key=hashlib.sha256(json.dumps([kind,zone,target,a.isoformat()]).encode()).hexdigest()
        path=output/'entsoe'/f'{key}.parquet';meta=path.with_suffix('.json')
        old=pd.read_parquet(path) if path.exists() else None
        previous=json.loads(meta.read_text()) if meta.exists() else None
        limit=min(b,pd.Timestamp.now(tz='UTC').floor('h')) if kind=='flow' else b
        expected=max(0,int((limit-a).total_seconds()/3600))
        if old is not None and previous:
            complete=int(old[kind].notna().sum())>=expected
            checked_today=previous.get('received_at','')[:10]==feeds.now()[:10]
            if complete or checked_today:return old,previous
        series,receipt=feeds.entsoe_series(kind,roster[zone]['eic'],a,b,token,output/'receipts/entsoe',roster[target]['eic'] if target else None)
        frame=series.rename(kind).rename_axis('ts_utc').reset_index()
        frame['zone']=zone
        if target:frame['to_zone']=target
        if old is not None:
            frame=pd.concat([old,frame.dropna(subset=[kind])],ignore_index=True).drop_duplicates('ts_utc',keep='last').sort_values('ts_utc')
        receipt.update(complete_hours=int(frame[kind].notna().sum()),expected_hours=expected,
                       missing_hours=max(0,expected-int(frame[kind].notna().sum())),zone=zone,target=target,
                       window_start=a.isoformat(),window_end=b.isoformat())
        atomic_parquet(frame,path);publish_json(meta,receipt)
        time.sleep(.25)
        return frame,receipt
    frames={k:[] for k in ('price','load_fc','flow')};receipts=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(frame,receipt) in enumerate(pool.map(fetch,jobs),1):
            frames[receipt['series']].append(frame);receipts.append(receipt)
            if i%30==0:print(f'ENTSO-E: {i}/{len(jobs)} series windows',flush=True)
    combined={kind:pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['ts_utc','zone',kind]) for kind,parts in frames.items()}
    for kind,frame in combined.items():atomic_parquet(frame,output/f'{kind}.parquet')
    return combined,receipts


def jao(output,start,end):
    """Sequential cached daily API requests, with presolved filtering and pagination."""
    frames=[];coverage=[]
    for day in pd.date_range(start.tz_convert('Europe/Brussels').date(),(end-pd.Timedelta(seconds=1)).tz_convert('Europe/Brussels').date()):
        lo=day.tz_localize('Europe/Brussels').tz_convert('UTC');hi=(day+pd.Timedelta(days=1)).tz_localize('Europe/Brussels').tz_convert('UTC')
        folder=output/'jao'/day.strftime('%Y-%m-%d');folder.mkdir(parents=True,exist_ok=True)
        marker=folder/'complete.json'
        try:
            if marker.exists():
                meta=json.loads(marker.read_text());records=[]
                for name in meta['pages']:records.extend(json.loads((folder/name).read_text())['data'])
            else:
                records=[];pages=[]
                while True:
                    params={'FromUtc':lo.isoformat(),'ToUtc':(hi-pd.Timedelta(seconds=1)).isoformat(),'Skip':len(records),'Take':10000,'Filter':json.dumps({'presolved':True})}
                    url='https://publicationtool.jao.eu/core/api/data/finalComputation?'+urllib.parse.urlencode(params)
                    with urllib.request.urlopen(url,timeout=90) as response:raw=response.read()
                    payload=json.loads(raw)
                    if not isinstance(payload.get('data'),list):raise ValueError('Unexpected JAO envelope')
                    name=f'page-{len(pages):04d}.json';(folder/name).write_bytes(raw);pages.append(name)
                    new=payload['data'];records.extend(new)
                    if len(records)>=int(payload['totalRowsWithFilter']):break
                    if not new:raise ValueError('Incomplete JAO pagination')
                    time.sleep(2)
                meta={'day':str(day.date()),'pages':pages,'rows':len(records),'received_at':feeds.now(),'publication_vintage_verified':False}
                publish_json(marker,meta)
            f=pd.DataFrame(records)
            if not f.empty:
                f=f[f.presolved.eq(True)].copy()
                f['ts_utc']=pd.to_datetime(f.dateTimeUtc,utc=True).astype('datetime64[ns, UTC]')
                if not ((f.ts_utc>=lo)&(f.ts_utc<hi)).all():raise ValueError('JAO returned hours outside requested day')
                f=f[~K.is_synthetic(f.cneName)]
                identities=[f"{(e if e not in K.MISSING_EIC else None) or n or ''}|{d or ''}|{c or 'BASECASE'}" for e,n,d,c in f[['cneEic','cneName','direction','contName']].fillna('').itertuples(index=False,name=None)]
                f['constraint_id']=[K._sid(s) for s in identities]
                f['min_ram_factor']=pd.to_numeric(f.minRamFactor,errors='coerce')
                f['f0core']=pd.to_numeric(f.get('f0core',pd.Series(np.nan,index=f.index)),errors='coerce')
                f['fltn']=pd.to_numeric(f.ftotalLtn,errors='coerce')
                for col in ['ram','fmax','frm','amr','iva']:f[col]=pd.to_numeric(f[col],errors='coerce')
                f['ram_fmax']=f.ram/f.fmax.where(f.fmax>0)
                K.add_policy_columns(f)
                f=f.rename(columns={'ptdf_DE':'ptdf_DE_LU'})
                columns=['ts_utc','constraint_id',*K.NODE_FEATURES,*[f'ptdf_{z}' for z in K.CORE_ZONES]]
                frames.append(f[columns].sort_values('ram_fmax').drop_duplicates(['ts_utc','constraint_id']))
            coverage.append({'day':str(day.date()),'status':'ok','rows':len(f)})
            print(f'JAO {day.date()}: {len(f)} physical presolved rows',flush=True)
        except Exception as error:
            coverage.append({'day':str(day.date()),'status':'failed','error':type(error).__name__})
            print(f'JAO {day.date()}: unavailable ({type(error).__name__})',flush=True)
        time.sleep(2)
    publish_json(output/'jao-coverage.json',coverage)
    if not frames:return None
    result=pd.concat(frames,ignore_index=True).sort_values(['ts_utc','constraint_id'])
    atomic_parquet(result,output/'constraints_extension.parquet')
    return result


def hourly_utc(frame):
    return frame.assign(ts_utc=pd.to_datetime(frame["ts_utc"], utc=True).dt.as_unit("ns"))


def build(output, data, adapted, constraints, start, end, *, include_constraints=True):
    old_path=ROOT/'features/v1/zone_features_hourly.parquet'
    old=pd.read_parquet(old_path)
    zones=sorted(old.zone.unique())
    hours=pd.date_range(start,end,freq='h',inclusive='left').as_unit("ns")
    new=pd.MultiIndex.from_product([zones,hours],names=['zone','ts_utc']).to_frame(index=False)
    for column in ('price','load_fc'):
        values = hourly_utc(data[column][["zone", "ts_utc", column]])
        new=new.merge(values,on=['zone','ts_utc'],how='left',validate='one_to_one')
    flow=hourly_utc(data['flow']).rename(columns={'zone':'from_zone','flow':'flow_phys'})
    incoming=flow.groupby(['to_zone','ts_utc']).flow_phys.sum(min_count=1).rename_axis(['zone','ts_utc'])
    outgoing=flow.groupby(['from_zone','ts_utc']).flow_phys.sum(min_count=1).rename_axis(['zone','ts_utc'])
    net=incoming.sub(outgoing,fill_value=0).rename('net_import').reset_index()
    new=new.merge(net,on=['zone','ts_utc'],how='left',validate='one_to_one').merge(hourly_utc(adapted),on=['zone','ts_utc'],how='left',validate='one_to_one')
    local=new.ts_utc.dt.tz_convert('Europe/Brussels')
    new['delivery_date']=local.dt.strftime('%Y-%m-%d');new['hour_local']=local.dt.hour;new['dow']=local.dt.day_of_week;new['month']=local.dt.month
    new['has_price']=new.price.notna();new['price_filled']=False
    raw=['zone','ts_utc','delivery_date','hour_local','dow','month','price','has_price','price_filled','load_fc','net_import',*zone_features.WEATHER]
    pad=old[old.ts_utc>=start-pd.Timedelta(days=35)][raw]
    recent=pd.concat([pad,new[raw]],ignore_index=True).sort_values(['zone','ts_utc']).reset_index(drop=True)
    for lag in (24,168):recent[f'price_lag{lag}']=recent.groupby('zone').price.shift(lag)
    recent['net_import_lag48']=recent.groupby('zone').net_import.shift(48)
    for col in zone_features.WEATHER:recent[f'{col}_lag24']=recent.groupby('zone')[col].shift(24)
    c, exposures = None, None
    if include_constraints:
        c = hourly_utc(pd.read_parquet(ROOT / "features/v1/constraints_hourly.parquet"))
        if constraints is not None:
            c = pd.concat([c, hourly_utc(constraints)], ignore_index=True).drop_duplicates(
                ["ts_utc", "constraint_id"], keep="first")
        exposures = K.zone_exposure(c[c.ts_utc >= start - pd.Timedelta(days=35)])
    recent=zone_features.build(recent,exposures)
    extension=recent[recent.ts_utc>=start].copy()
    extension['weather_source']='Open-Meteo historical/near-term forecast; zone adapter fitted on 2025'
    old['weather_source']='Original ERA5/PECD training product'
    combined=pd.concat([old,extension],ignore_index=True).sort_values(['zone','ts_utc']).reset_index(drop=True)
    if combined.duplicated(['zone','ts_utc']).any():raise ValueError('Duplicate zone hours')
    features=output/'features';features.mkdir(exist_ok=True)
    atomic_parquet(combined,features/'zone_features_hourly.parquet')
    if c is not None:
        atomic_parquet(c,features/'constraints_hourly.parquet')
    atomic_parquet(flow,output/'edge_extension.parquet')
    coverage=[]
    for zone,group in extension.groupby('zone'):
        coverage.append({'zone':zone,'hours':len(group),**{col:int(group[col].notna().sum()) for col in ('price','load_fc','net_import',*zone_features.WEATHER)}})
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    return {'rows':len(combined),'zones':len(zones),'start':str(combined.delivery_date.min()),'end':str(combined.delivery_date.max()),
            'extension_hours':len(extension),'price_zone_hours':int(extension.has_price.sum()),'feature_sha256':sha256(features/'zone_features_hourly.parquet')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through',default=datetime.now(ZoneInfo('Europe/Zurich')).date().isoformat())
    parser.add_argument('--output',type=Path,default=ROOT/'runs/data_extension/20261205')
    parser.add_argument('--entsoe-only',action='store_true',help='Daily gap repair; preserve cached complete series and retry gaps once per UTC day')
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    start=pd.Timestamp('2026-10-01',tz='Europe/Brussels').tz_convert('UTC')
    end=(pd.Timestamp(args.through,tz='Europe/Brussels')+pd.DateOffset(days=1)).tz_convert('UTC')
    settings={'status':'running','started_at':feeds.now(),'requested_through':args.through,'original_inputs_unchanged':True,
              'weather_note':'Extension weather is an explicitly labelled forecast-derived proxy, not an extension of ERA5/PECD. Archived product issue-time vintages remain unverified.',
              'jao_note':'Current CORE API does not supply F0core under that name; retain it as missing rather than substitute Fcore. JAO gaps are explicit.'}
    if not args.entsoe_only:publish_json(output/'status.json',settings)
    roster={z['zone']:z for z in json.loads((ROOT/'configs/live_forecast_zones.json').read_text())}
    topology=json.loads((ROOT/'configs/live_forecast_graph.json').read_text())
    with (output/'.entsoe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        data,receipts=entsoe(output,start,end,roster,topology)
    coverage=[{'series':r['series'],'request_id':r['request_id'],'status':r['status'],
               'zone':r.get('zone'),'target':r.get('target'),'window_start':r.get('window_start'),'window_end':r.get('window_end'),
               'complete_hours':r['complete_hours'],'expected_hours':r.get('expected_hours'),
               'missing_hours':r.get('missing_hours'),'received_at':r['received_at']} for r in receipts]
    pd.DataFrame(coverage).to_csv(output/'entsoe-coverage.csv',index=False)
    publish_json(output/'entsoe-sync.json',{'status':'complete','checked_at':feeds.now(),'requested_through':args.through,
        'coverage':coverage,'series_windows':len(receipts),'note':'Complete cached windows are reused. Gaps are retried at most once per UTC day. Unavailable markets remain missing; future physical-flow hours are excluded from expected coverage.'})
    if args.entsoe_only:
        print(f'ENTSO-E check complete: {len(receipts)} series windows; coverage in {output}/entsoe-coverage.csv',flush=True)
        return
    if not sum(r['complete_hours'] for r in receipts if r['series']=='price'):raise RuntimeError('No price updates returned')
    geography=json.loads((ROOT/'configs/live_weather_geography.json').read_text())
    archive_end=min(end,pd.Timestamp.now(tz='UTC').floor('D')-pd.Timedelta(days=2))
    archive,_=weather.fetch_grid(geography,start,archive_end,output/'weather/archive',archive=True)
    parts=[archive]
    if archive_end<end:
        recent,_=weather.fetch_grid(geography,archive_end,end,output/'weather/recent')
        parts.append(recent)
    adapted=weather.apply(pd.concat(parts,ignore_index=True),weather.load(ROOT/'runs/live_forecast',geography))
    atomic_parquet(adapted,output/'weather_adapter.parquet')
    constraints=jao(output,pd.Timestamp('2026-10-29',tz='UTC'),end)
    result=build(output,data,adapted,constraints,start,end)
    summary={**settings,**result,'status':'complete','completed_at':feeds.now(),
             'receipts':{state:sum(r['status']==state for r in receipts) for state in sorted({r['status'] for r in receipts})}}
    publish_json(output/'status.json',summary);publish_json(output/'complete.json',summary)
    publish_json(ROOT/'runs/web-results/dataset-update.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()

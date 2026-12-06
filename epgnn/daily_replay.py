"""Replay daily price forecasts and post-auction fine-tuning on an extended snapshot.

The frozen and daily-adapted arms start from the same pre-period checkpoint.
Forecasts are saved before their delivery-day labels enter an update. This is a
retrospective valid-time simulation, not proof of historical publication vintages.
"""
import argparse
from contextlib import nullcontext
import copy
import fcntl
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import yaml

from epgnn import train
from epgnn.data.scaling import ZScaler
from epgnn.models import gat_scope as G
from epgnn.paths import ROOT
from epgnn.pipeline import graphs, tensors
from epgnn.walk_forward import forecast_keys, publish_json, sha256
from epgnn.walk_forward_report import benchmark_features, fit_benchmark


def update_days(days, forecast_day, window=60, after_auction=False):
    """Choose only labels available at this forecast/update event."""
    date=pd.Timestamp(forecast_day)
    last=date if after_auction else date-pd.Timedelta(days=1)
    first=last-pd.Timedelta(days=window-1)
    return np.flatnonzero((days>=first.strftime('%Y-%m-%d'))&(days<=last.strftime('%Y-%m-%d')))


def label_time(day):
    # SDAC outcomes for delivery D arrive after the D-1 10:00 UTC forecast origin.
    # 13:00 UTC on D-1 is a conservative scheduling assumption, not a receipt.
    return pd.Timestamp(day,tz='UTC')-pd.Timedelta(days=1)+pd.Timedelta(hours=13)


SCORE_COLUMNS = ('frozen', 'daily', 'load_benchmark', 'weekly')


def matching_hours(frame):
    ok=frame.target_valid & np.isfinite(frame.actual)
    for col in SCORE_COLUMNS:ok &= np.isfinite(frame[col])
    return ok


def scores(frame):
    matched=frame[matching_hours(frame)]
    def block(group):
        return {col:{'hours':len(group),'mae':float(np.abs(group[col]-group.actual).mean()) if len(group) else None,
                     'rmse':float(np.sqrt(np.mean((group[col]-group.actual)**2))) if len(group) else None} for col in SCORE_COLUMNS}
    return {'matched_hours':len(matched),'overall':block(matched),'by_zone':{z:block(g) for z,g in matched.groupby('zone')},
            'by_day':{d:block(g) for d,g in matched.groupby('delivery_date')}}


def report(output,frames,manifest,status='running',*,public_name='daily-replay.html'):
    frame=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    summary=scores(frame) if len(frame) else None
    if summary and manifest.get('weather_zones'):
        cohort=frame[frame.zone.isin(manifest['weather_zones'])]
        summary['weather_zones']=scores(cohort)['overall']
    if summary and manifest.get('score_periods'):
        summary['periods']={
            name:scores(frame[frame.delivery_date.between(first,last)])['overall']
            for name,(first,last) in manifest['score_periods'].items()
        }
    days={}
    if len(frame):
        for (day,zone),group in frame.groupby(['delivery_date','zone']):
            g=group.sort_values('ts_utc')
            row={'hours':g.ts_utc.dt.strftime('%H:%M').tolist()}
            for col in ['actual','frozen','daily','load_benchmark','weekly']:
                row[col]=[float(v) if np.isfinite(v) else None for v in g[col]]
            days.setdefault(day,{})[zone]=row
    payload={**manifest,'status':status,'completed_days':len(frames),'summary':summary,'curves':days}
    publish_json(output/'summary.json',{k:v for k,v in payload.items() if k!='curves'})
    source=(ROOT/'scripts/reports/daily_replay.html').read_text()
    encoded=json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    document=source.replace('__REPLAY_DATA__',encoded)
    from scripts.reports.results_web import legacy_model_switch
    catalogue=json.loads((ROOT/'results/model_catalogue.json').read_text())
    menu=json.dumps({'default_model':catalogue['default_model'],'models':[{k:m[k] for k in ('id','name','family','live')} for m in catalogue['models']]},separators=(',',':')).replace('<','\\u003c')
    document=legacy_model_switch(document,menu,(ROOT/'scripts/reports/model_selection.js').read_text())
    destinations=[output/'report.html']
    if manifest.get('publish',True):destinations.append(ROOT/'runs/web-results'/public_name)
    for path in destinations:
        temporary=path.with_suffix('.partial');temporary.write_text(document);temporary.replace(path)


def run(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    manifest={'schema_version':1,'status':'waiting_for_data','period':[args.start,args.end],'publish':not args.no_publish,
        'checkpoint':str(args.checkpoint.relative_to(ROOT)),'checkpoint_sha256':sha256(args.checkpoint),
        'protocol':{'update_epochs':1,'window_days':60,'learning_rate':.0001,'seed':0,'shared_warmup_epochs':1,
                    'initial_checkpoint_trained_through':'2026-07-31','frozen_scalers':True},
        'cohort_note':'Retrospective extension-period replay, separate from original Validation (2024-04–2025-03) and Test (2025-04–2026-09). MAE/RMSE use EUR/MWh on identical valid zone-hours for every arm. BA/GB remain context nodes, excluded as in the daily service. One seed; no ensemble averaging.',
        'timing_note':'Predict D at D-1 10:00 UTC, freeze the forecast, then admit D labels at an assumed D-1 13:00 UTC auction publication. Exact historical revision/issue-time vintages are unverified.',
        'weather_note':'Original training weather through September; explicitly labelled Open-Meteo zone-weather proxies afterwards. The adapter was fitted on 2025. This retrospective replay does not reconstruct original forecast issues.',
        'benchmark_note':'The load benchmark is our fitted ridge price model using ENTSO-E day-ahead load forecasts and lagged prices. It is not an official ENTSO-E price forecast. Published ENTSO-E auction prices are the ground truth.'}
    report(output,[],manifest,'waiting_for_data')
    deadline=time.monotonic()+24*3600
    while not (args.dataset/'complete.json').exists():
        if not args.wait_for_data:raise FileNotFoundError('The independent dataset extension is not complete')
        if time.monotonic()>deadline:raise TimeoutError('Dataset extension did not complete within 24 hours')
        time.sleep(30)
    features=args.dataset/'features'
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('ROCm GPU unavailable; refusing CPU fallback')
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0)
    cfg=yaml.safe_load((ROOT/'configs/experiments/c3s_gat_interconnects_curves.yaml').read_text())
    cfg.update(device=args.device,batch_days=8)
    zt,inputs,hist_cols,day_cols=G.load_inputs(cfg,features,guard_price_lag24=True)
    first=np.flatnonzero(zt.days==args.start);last=np.flatnonzero(zt.days==args.end)
    if len(first)!=1 or len(last)!=1:raise ValueError('Requested replay dates missing from extended snapshot')
    indices=np.arange(first[0],last[0]+1)
    if len(indices)!=len(pd.date_range(args.start,args.end)):raise ValueError('Incomplete replay calendar')
    bundle=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    data=inputs.copy()
    for name in ('hist','xday','curves'):
        scaler=ZScaler();scaler.mean=np.asarray(bundle['scalers'][name]['mean']);scaler.std=np.asarray(bundle['scalers'][name]['std'])
        data[name]=torch.as_tensor(scaler.transform(inputs[name]))
    dev=train.device(args.device)
    pe=bundle['model']['pe'].numpy()
    edges=graphs.edges_for('interconnects',zt.zones)
    model=G.build_model(cfg,zt.zones,edges,pe,len(hist_cols),len(day_cols)).to(dev)
    model.load_state_dict(bundle['model'],strict=True)
    extra={'spread_pairs':torch.as_tensor(graphs.spread_pairs(zt.zones),device=dev)}
    optimizer=torch.optim.Adam(model.parameters(),lr=.0001)
    def fit(days,index):
        batches=G.GatherBatches(data,days,8,168,shuffle=True,seed=index)
        loss=train._epoch(model,batches,dev,extra,cfg,optimizer)
        if not np.isfinite(loss):raise ValueError('Non-finite update loss')
        return float(loss)
    def checkpoint(path):
        temporary=path.with_suffix('.partial')
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),
                    'gpu_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},temporary)
        temporary.replace(path)
    warm=output/'shared-start.pt'
    if warm.exists():
        state=torch.load(warm,map_location=dev,weights_only=True);model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng'].cpu())
        if state['gpu_rng']:torch.cuda.set_rng_state_all([r.cpu() for r in state['gpu_rng']])
    else:
        initial=update_days(zt.days,args.start)
        assert label_time(zt.days[initial[-1]])<tensors.forecast_origins(np.array([args.start]))[0]
        fit(initial,0);checkpoint(warm)
    frozen=copy.deepcopy(model).eval()
    # Reuse the existing forecast-input ridge benchmark, with daily past-only refits.
    bench_zt=tensors.load(['load_fc'],features,guard_price_lag24=True)
    local_hours=pd.to_datetime(zt.hours,unit='ns',utc=True).tz_convert('Europe/Brussels').hour.to_numpy()
    bench_features,bench_actual=benchmark_features(bench_zt,local_hours)
    del bench_zt
    manifest.update(status='running',feature_sha256=sha256(features/'zone_features_hourly.parquet'),
        model_class=type(model).__name__,model_repr=str(model),n_params=sum(p.numel() for p in model.parameters()))
    publish_json(output/'manifest.json',manifest)
    frames=[]
    for number,di in enumerate(indices):
        day=zt.days[di];directory=output/'days'/day;directory.mkdir(parents=True,exist_ok=True)
        forecast_path=directory/'forecast.parquet';state_path=directory/'after-auction.pt'
        if forecast_path.exists() and state_path.exists():
            frames.append(pd.read_parquet(forecast_path))
            state=torch.load(state_path,map_location=dev,weights_only=True)
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);torch.set_rng_state(state['torch_rng'].cpu())
            if state['gpu_rng']:torch.cuda.set_rng_state_all([r.cpu() for r in state['gpu_rng']])
            continue
        keys=forecast_keys(zt,np.array([di]))
        keys['target_valid'] &= ~keys.zone.isin(['BA','GB'])
        slots=zt.slots[di];real=slots>=0;hours=slots[real]
        for name,arm in [('frozen',frozen),('daily',model)]:
            values=G.predict_prices(arm,data,zt,np.array([di]),8,168,extra,args.device)
            keys[name]=values[:,0,real].T.ravel()
        past=np.arange(max(0,di-730),di)
        assert label_time(zt.days[past[-1]])<tensors.forecast_origins(np.array([day]))[0]
        reference=fit_benchmark(bench_features,bench_actual,past,np.array([di]))
        keys['load_benchmark']=reference[0,local_hours[hours]].ravel()
        keys['weekly']=inputs['xday'][hours,:,day_cols.index('price_lag168')].ravel()
        if not np.isfinite(keys[['frozen','daily']].to_numpy()).all():raise ValueError('Non-finite GAT forecast')
        if not forecast_path.exists():
            temporary=forecast_path.with_suffix('.partial');keys.to_parquet(temporary,index=False);temporary.replace(forecast_path)
        else:pd.testing.assert_frame_equal(keys,pd.read_parquet(forecast_path))
        # Only now, after the frozen forecast, may this day's labels enter fitting.
        admitted=update_days(zt.days,day,after_auction=True)
        loss=fit(admitted,number+1)
        checkpoint(state_path)
        publish_json(directory/'update.json',{'delivery_day':day,'forecast_origin':tensors.forecast_origins(np.array([day]))[0].isoformat(),
            'assumed_label_available_at':label_time(day).isoformat(),'fit_first':zt.days[admitted[0]],'fit_last':zt.days[admitted[-1]],
            'fit_days':len(admitted),'epochs':1,'learning_rate':.0001,'loss':loss,'forecast_sha256':sha256(forecast_path)})
        frames.append(keys);report(output,frames,manifest)
        print(f'{day}: forecast frozen, then updated through {day}; loss {loss:.4f}',flush=True)
    report(output,frames,manifest,'complete')
    publish_json(output/'complete.json',{'period':[args.start,args.end],'days':len(frames),'completed_at':pd.Timestamp.now(tz='UTC').isoformat()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'runs/data_extension/20261205')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/daily_replay/20261205')
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'runs/gat_update_ablation/real_4_epochs/seed_0/recent/2026-08/model.pt')
    parser.add_argument('--start',default='2026-10-01');parser.add_argument('--end',default='2026-11-30')
    parser.add_argument('--device',default='cuda');parser.add_argument('--wait-for-data',action='store_true')
    parser.add_argument('--no-publish',action='store_true',help='Keep smoke/diagnostic reports out of the public site')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with torch.backends.cudnn.flags(enabled=False) if torch.version.hip else nullcontext():run(args)


if __name__=='__main__':main()

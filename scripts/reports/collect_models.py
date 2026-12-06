"""Export the presentation's model catalogue with source-backed architecture operations.

Run in the model environment to read YAML configs. Website builds use only the resulting JSON.
Presentation-only scores deliberately retain their recorded precision and missing fields.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ['price_lag24','price_lag168','load_fc','net_import','temp_pw','temp_anom','wind_cf','solar_cf']
DAY = ['price_lag24','price_lag168','load_fc','temp_pw_asof','temp_anom_asof','wind_cf_asof','solar_cf_asof','net_import_lag48','hour_sin','hour_cos','dow_sin','dow_cos','month_sin','month_cos']


def op(identifier, group, title, shape, description, aggregation='None', normalization='None', dropout='None', activation='None', source=None, formula=None):
    return dict(id=identifier, group=group, title=title, shape=shape, description=description,
                aggregation=aggregation, normalization=normalization, dropout=dropout, activation=activation,
                source=source, formula=formula)


def architecture(model):
    cfg, family = model['config'], model['family']
    f = []
    if family == 'GATv2':
        curves = bool(cfg.get('price_curves')); summaries=cfg.get('day_inputs')=='own_cyclic_asof_jao'
        forecast_features = cfg.get('forecast_features', [])
        day = 14 + len(forecast_features) + (72 if curves else 0) + (6 if summaries else 0)
        day_names = DAY + forecast_features + (['price_d-1_h00…h23','price_d-2_h00…h23','price_d-7_h00…h23'] if curves else [])
        if summaries:day_names+=['jao_n_exposed_lag24','jao_min_ram_exposed_lag24','jao_tightness_lag24','jao_amr_share_exposed_lag24','jao_min_ram_grid_exposed_lag24','jao_tightness_grid_lag24']
        if model['id']=='gat_self_curves_lag24':day_names=[c.replace('_asof','_lag24') for c in day_names]
        f += [op('standardize','Inputs','Training-fitted input scaling',f'History 168 × 8; day inputs {day}',
            'Feature-wise means and standard deviations are fitted on the initial fit rows. Missing standardized values become zero. Price curves use asinh(price/50) before z-scoring. '+', '.join(day_names),
            normalization='Per-feature z-score; frozen training statistics during monthly updates',source='epgnn/models/gat_scope.py:307'),
              op('history','Inputs','GRU history encoder','168 × 8 → 64',
            'One shared GRU reads each zone’s oldest-to-newest history through D−1 10:00 UTC. The final hidden state is copied to every delivery-hour slot. Inputs: '+', '.join(HISTORY),
            aggregation='Sequential gated state update across 168 past hours; final state only',dropout='0 inside the single-layer GRU',activation='GRU sigmoid gates and tanh candidate',source='epgnn/models/gat_scope.py:175'),
              op('position','Inputs','Laplacian positional encoding','45 zones × 8',
            'Eight eigenvectors of the physical interconnector Laplacian identify the zone position. Signs flip randomly during training; the stored basis is used for inference.',normalization='Graph-Laplacian eigenvectors; no learned normalization here',source='epgnn/models/gat_scope.py:199'),
              op('projection','Inputs','Concatenate and project',f'64 + {day} + 8 = {72+day} → 64',
            'For each zone and hourly slot, concatenate the GRU state, this slot’s day inputs and positional encoding, then apply a learned linear projection.',aggregation='Feature concatenation, not an average over zones',source='epgnn/models/gat_scope.py:181')]
        if forecast_features:
            f.insert(1, op('morning-weather', 'Inputs', 'Morning weather forecast', '3 channels in 10 zones',
                'Temperature, wind power fraction and solar power fraction come from the archived NOAA GFS run initialized at 00:00 UTC on D−1.',
                aggregation='Six geographic samples per zone. Temperature uses population weights and power proxies use area weights.',
                normalization='Per-zone z-score fitted on available training hours. Missing standardized values become zero.',
                source='epgnn/weather_full_split.py'))
        if 'forecast_net_load_mw' in forecast_features:
            f.insert(2, op('forecast-net-load', 'Inputs', 'Forecast net load', '1 additional channel in MW',
                'Subtract expected wind and solar output from day-ahead demand. Each output proxy multiplies the morning weather power fraction by the corresponding annual installed capacity.',
                normalization='Per-zone z-score fitted on available training hours. Zone-hours without the required sources use zero after scaling.',
                source='epgnn/weather_full_split.py',
                formula='net load = demand forecast − wind capacity × wind fraction − solar capacity × solar fraction'))
        if cfg.get('model')=='gat_constraints':
            f += [op('constraint-encoder','Constraint branch','Encode D−1 constraints','C × 8 → C × 16',
                'Linear(8,16), ELU, Linear(16,16). Inputs are capacity/margin ratios and scaled log Fmax. Ratios clip to [−3,3]; missing values become zero.',normalization='Scale-free ratios; log1p(Fmax)/8; no LayerNorm in this branch',activation='ELU',source='epgnn/models/gat_constraints.py:56'),
                  op('constraint-attention','Constraint branch','Constraint-to-zone attention','4 heads × 16 → 64',
                'Each CORE zone attends to exposed same-clock-hour constraints from 24 hours earlier. Exposure requires |zone-to-rest PTDF| ≥ 0.05. The message is added before zone-to-zone GAT blocks; an empty domain contributes zero.',
                aggregation='Per-head softmax over constraints; weighted sum of projected constraint values plus a signed-PTDF message; concatenate heads and project',dropout='p = 0.1 after the output projection, before the residual addition',activation='LeakyReLU, negative slope 0.2, in attention scores',source='epgnn/models/gat_constraints.py:127',formula='u_zone ← u_zone + Dropout(W_out concat_h Σ_c α_czh [W_v k_c + v_p p_cz])')]
        for i in (1,2):
            group=f'Graph block {i}'
            f += [op(f'norm-attention-{i}',group,'LayerNorm before attention','64 → 64',
                'Normalize each node state across its 64 feature channels independently. This is pre-normalization; it does not pool nodes, hours or days.',normalization='LayerNorm(64), learned affine gain/bias',source='epgnn/models/gat_scope.py:156'),
                  op(f'attention-{i}',group,'GATv2 graph convolution','64 → 4 heads × 16 → 64',
                'Separate learned source and destination projections, reused across zones, produce the node-pair score. Neighbourhood follows the selected self / physical / full scope, with a self-loop for every zone. Hourly slots never exchange messages.',
                aggregation='Softmax over source neighbours for each destination and head; weighted sum of source values; concatenate the four heads and add bias',normalization='Neighbour-wise attention softmax; LayerNorm is a separate preceding operation',activation='LeakyReLU with slope 0.2 before the attention-vector dot product',source='epgnn/models/gat_scope.py:134',formula='α_ijh = softmax_j(a_hᵀ LeakyReLU(W_l x_j + W_r x_i)); m_i = concat_h Σ_j α_ijh W_l x_j + b'),
                  op(f'residual-attention-{i}',group,'Dropout and attention residual','64 → 64',
                'Apply dropout to the attention result and add it to the original node state.',aggregation='Element-wise residual addition',dropout='p = 0.1 on the branch output; no coefficient dropout inside DenseGATv2',source='epgnn/models/gat_scope.py:165',formula='u ← u + Dropout(GATv2(LayerNorm(u)))'),
                  op(f'norm-ffn-{i}',group,'LayerNorm before feed-forward','64 → 64',
                'A second, independent pre-LayerNorm normalizes the residual state before the pointwise MLP.',normalization='LayerNorm(64), learned affine gain/bias',source='epgnn/models/gat_scope.py:158'),
                  op(f'ffn-{i}',group,'Pointwise feed-forward network','64 → 128 → 64',
                'Linear(64,128), ELU, Dropout, Linear(128,64). The same network is applied independently to each zone/hour state.',dropout='p = 0.1 between the two linear layers',activation='ELU',source='epgnn/models/gat_scope.py:159'),
                  op(f'residual-ffn-{i}',group,'Dropout and feed-forward residual','64 → 64',
                'Apply a second branch-output dropout, then add the feed-forward result to the state entering this sublayer.',aggregation='Element-wise residual addition',dropout='p = 0.1 on the feed-forward branch output',source='epgnn/models/gat_scope.py:166',formula='u ← u + Dropout(FFN(LayerNorm(u)))')]
        f += [op('head','Prediction','Prediction head','64 → 128 → 128 → 1',
            'LayerNorm(64), Linear(64,128), ReLU, Dropout, Linear(128,128), ReLU, Linear(128,1). Produces the transformed residual for each zone/hour.',normalization='LayerNorm(64) at head input',dropout='p = 0.1 after the first ReLU only',activation='ReLU after each of the first two linear layers',source='epgnn/models/gat_scope.py:184')]
        model['dimensions']={'history':8,'day':day,'position':8,'hidden':64,'heads':4,'layers':2}
    elif family=='GRU–MLP':
        f += [op('inputs','Inputs','Own-zone input scaling','History 168 × 8; day inputs 11',
            'Cutoff-available price lags, load, lagged/as-of weather, net imports and three raw calendar features. The as-of wrapper substitutes the cutoff-safe weather fields.',normalization='Per-feature z-score fitted on fit splits; NaN → 0',source='epgnn/models/gru_mlp.py:67'),
              op('history','Encoder','GRU history encoder','168 × 8 → 64',
            'The same GRU encodes each zone independently; keep its final hidden state and broadcast it over delivery slots.',aggregation='Sequential recurrent state update; final hidden state only',dropout='0 inside the single-layer GRU',activation='GRU sigmoid / tanh gates',source='epgnn/models/encoders.py:16'),
              op('head','Prediction','Concatenate and predict','64 + 11 → 128 → 128 → 1',
            'Concatenate the history state and day inputs. Linear(75,128), ReLU, Dropout, Linear(128,128), ReLU, Linear(128,1). No inter-zone message-passing step.',aggregation='Feature concatenation',dropout='p = 0.1 after the first ReLU only',activation='ReLU; no final output activation',source='epgnn/models/gru_mlp.py:37')]
        model['dimensions']={'history':8,'day':11,'position':0,'hidden':64,'heads':0,'layers':0}
    elif family=='XGBoost':
        neighbours=cfg.get('neighbours',False);n=19 if neighbours else 11
        f += [op('inputs','Inputs','Tabular day-ahead features',f'One row per zone/hour; {n} inputs',
            'Own-zone price lags, load, weather, lagged net imports and calendar fields. Tree inputs retain missing values for XGBoost to route; the separately carried weekly price is a target-transform reference.',normalization='No feature z-scoring in this implementation',source='epgnn/models/xgb.py:67')]
        if neighbours:f.append(op('neighbour-mean','Inputs','Neighbour means as extra columns','8 numeric features → 8 neighbour means',
            'Average each numeric feature over physical neighbours, then append it to the own-zone row. Calendar fields are not averaged.',aggregation='NaN-aware arithmetic mean over adjacent zones, separately for each feature',source='epgnn/data/features.py:47'))
        f += [op('trees','Estimator','Gradient-boosted decision trees','Up to 600 trees per zone; depth ≤ 6',
            'One estimator per bidding zone, histogram tree builder, learning rate 0.05, row subsample 0.8 and column subsample 0.8. Validation early stopping uses 50 rounds.',aggregation='Additive sum of boosted-tree contributions',normalization='No neural normalization layers',dropout='Not applicable; row/column subsampling are separate regularizers',activation='Tree threshold decisions',source='epgnn/models/xgb.py:53'),
              op('inverse','Prediction','Recover the price','asinh(price / 50) → EUR/MWh',
            'The default target is asinh(price/50), optimized with reg:absoluteerror. Apply 50·sinh to recover the hourly price. This differs from the neural weekly-residual target.',source='epgnn/models/xgb.py:91',formula='price = 50 sinh(tree prediction)')]
    elif family=='LEAR':
        f += [op('curves','Inputs','Lagged daily curves and weekday','4 × 24 price + 2 × 24 load + weekday dummies',
            'Own prices for D−1, D−2, D−3 and D−7; load forecasts for D and D−7; weekday indicators. The perfect-weather variant adds 72 actual day-D temperature/wind/solar values and is an oracle ablation.',source='docs/PIPELINE_REVIEW.md:245'),
              op('robust-scale','Preprocessing','Robust scaling and asinh','Median / MAD and asinh',
            'The pipeline review documents median/MAD scaling and asinh for price inputs. Exact per-fit coefficients and scaler objects were not included in the figure export.',normalization='Robust median/MAD preprocessing; no neural LayerNorm',source='docs/PIPELINE_REVIEW.md:245'),
              op('lasso','Estimator','LASSO per zone and target hour','45 × 24 local linear regressions',
            'LassoLarsIC chooses the regularization penalty by AIC. Monthly refits use the preceding 730 days. The review records a similar-day fallback for about 1.6% of hours with input gaps.',aggregation='Weighted linear combination of engineered features',dropout='Not applicable; L1 coefficient regularization',source='docs/PIPELINE_REVIEW.md:245')]
    else:
        f += [op('lag-input','Inputs','Select historical prices',model['naive_inputs'],
            model['naive_description'],source='figures/data/baselines_mae.csv'),
              op('rule','Prediction',model['naive_operator'],'Historical prices → hourly EUR/MWh',
            'Apply the fixed rule separately for each zone. No fitted weights, feature scalers, neural normalization or dropout.',aggregation=model['naive_aggregation'],source='figures/data/baselines_mae.csv',formula=model['naive_formula'])]
    if family in ('GATv2','GRU–MLP'):
        f += [op('inverse','Prediction','Restore weekly-reference price','Transformed residual → EUR/MWh',
            'Weekly reference is price_lag168, falling back to lag24 then zero. Add its asinh value to the predicted residual and invert the transform.',source='epgnn/data/scaling.py:23',formula='price = 50 sinh(r + asinh(base / 50))'),
              op('loss','Training','Masked residual and spread loss','One scalar training objective',
            'Masked L1 on transformed price residuals plus 0.5 times L1 on physical-border residual spreads. Price MAE/RMSE in the result cards are computed after inverse transformation and have a different scale.',aggregation='Mean over valid target slots plus a masked border term',source='epgnn/train.py',formula='loss = masked L1(residual) + 0.5 × masked L1(residual spread)')]
    model['operations']=f
    model.setdefault('dimensions',{'layers':0,'heads':0})
    model['normalization'] = 'Pre-LayerNorm blocks + head LayerNorm; training z-scores' if family=='GATv2' else 'Training-fitted z-scores; no LayerNorm' if family=='GRU–MLP' else 'Robust median/MAD; no neural layers' if family=='LEAR' else 'No neural normalization'
    model['dropout']='0.1 on GAT/FFN branch outputs, inside FFN and prediction head' if family=='GATv2' else '0.1 in prediction head; 0 in GRU' if family=='GRU–MLP' else 'Not applicable'
    return model


def collect(presentation=None):
    models=[];sources={}
    def source(path):
        raw=(ROOT/path).read_bytes();sources[path]=hashlib.sha256(raw).hexdigest();return raw
    def config(name):
        return yaml.safe_load(source('configs/experiments/'+name+'.yaml'))
    def result(name):return json.loads(source('results/'+name+'.json'))
    def append(identifier,label,family,cfg,metrics=None,evidence='saved_run',source_path=None,**extras):
        row={'id':identifier,'name':label,'family':family,'config':cfg,'metrics':metrics or {},'evidence':evidence,
             'source':source_path,'comparison_group':'presentation','seed':cfg.get('seed',0) if family in ('GATv2','GRU–MLP') else None,
             'graph':cfg.get('graph','none'),'update':'Monthly, 2 epochs on trailing 730 days' if cfg.get('rolling') else 'Fit once',
             'live':False,**extras}
        models.append(architecture(row));return row
    for scope in ('interconnects','full','self'):
        name=f'c3s_gat_{scope}_curves_rolling';r=result(name);cfg=r['config'];label={'interconnects':'Physical interconnectors','full':'Full attention','self':'Self attention'}[scope]
        for suffix,metrics in [('monthly',r['metrics']),('static',r['info']['static_metrics'])]:
            c=dict(cfg)
            if suffix=='static':c.pop('rolling',None)
            append(f'gat_{scope}_curves_{suffix}',f'GATv2 · {label} + curves · '+('monthly updates' if suffix=='monthly' else 'fit once'),
                   'GATv2',c,{s:m['all'] for s,m in metrics.items()},source_path=f'results/{name}.json',
                   parameters=r['info']['n_params'],presentation_slide=11,config_file=f'configs/experiments/{name}.yaml')
    for kind,test_monthly,test_static in [('constraints',17.43,19.00),('jao',17.49,18.59)]:
        name=f'c4s_gat_interconnects_{kind}_rolling';cfg=config(name)
        for suffix,value in [('monthly',test_monthly),('static',test_static)]:
            c=dict(cfg)
            if suffix=='static':c.pop('rolling',None)
            append(f'gat_{kind}_{suffix}',f'GATv2 · '+('constraint nodes' if kind=='constraints' else 'JAO zone summaries')+' · '+('monthly updates' if suffix=='monthly' else 'fit once'),
                   'GATv2',c,{'test':{'mae':value,'n_hours':None}},evidence='presentation',source_path='Presentation slide 11',
                   parameters=111201 if kind=='constraints' else 100417,presentation_slide=11,config_file=f'configs/experiments/{name}.yaml',
                   evidence_note='Rounded test score from the supplied presentation. Validation score and exact scoring count were not exported with this run. Architecture follows the corresponding config and source.')
    for scope in ('interconnects','full','self'):
        name=f'c3s_gat_{scope}_asof';r=result(name)
        append(f'gat_{scope}_asof',f'GATv2 · {scope} · as-of inputs, no curves','GATv2',r['config'],{s:m['all'] for s,m in r['metrics'].items()},
               source_path=f'results/{name}.json',parameters=r['info']['n_params'],config_file=f'configs/experiments/{name}.yaml',presentation_slide=11)
    r=result('c3s_gat_self_curves_lag24')
    append('gat_self_curves_lag24','GATv2 · self + curves · lag-24 weather','GATv2',r['config'],{s:m['all'] for s,m in r['metrics'].items()},
           source_path='results/c3s_gat_self_curves_lag24.json',parameters=r['info']['n_params'],presentation_slide=11,
           evidence_note='Legacy ablation: late delivery slots can use weather after the forecast cutoff. Keep separate from the as-of variants.')
    for name,family,label,value in [('c25_gru_mlp_asof','GRU–MLP','GRU + MLP · as-of inputs',20.40),('c1_xgb_zone_asof','XGBoost','XGBoost · per zone · as-of inputs',21.15),('c2_xgb_neighbours_asof','XGBoost','XGBoost · neighbour features · as-of inputs',21.10)]:
        cfg=config(name)
        append(name,label,family,cfg,{'test':{'mae':value,'n_hours':None}},evidence='presentation',source_path='Presentation slide 11',parameters=40577 if family=='GRU–MLP' else None,
               config_file=f'configs/experiments/{name}.yaml',presentation_slide=11,
               evidence_note='Rounded test MAE from presentation slide 11. The available older result files use different inputs; their validation scores are not substituted here.')
    for row in models:
        if row['id'] in ('gat_constraints_static','gat_jao_static'):
            row['name']=row['name'].replace('fit once','alternate slide row')
            row['update']='Update protocol unresolved in the slide export; architecture uses the corresponding source config'
            row['evidence_note']+=' The lower slide row repeats the fine-tuned label; its update protocol is not independently verified.'
    baselines=list(csv.DictReader(source('figures/data/baselines_mae.csv').decode().splitlines()))
    rules=[('naive_weekly','D-7 same hour (weekly persistence)','p(t−168h)','Copy weekly price','Same UTC hour seven days earlier','No averaging; copy the weekly lag'),
      ('naive_daily','D-1 same hour','p(t−24h)','Copy yesterday’s price','Same UTC hour one day earlier','No averaging; copy lag 24'),
      ('naive_mean','Mean of D-1 and D-7','(p(t−24h) + p(t−168h)) / 2','Average two lags','Same-hour prices one day and one week earlier','Arithmetic mean of two historical prices'),
      ('naive_similar','Similar day (Mon/Sat/Sun D-7; else D-1)','p(t−168h) on Mon/Sat/Sun; otherwise p(t−24h)','Choose a similar day','One day or one week earlier, selected by weekday','Calendar-based selection; no learned weights'),
      ('naive_weekday_median','Median of last 4 same weekdays','median[p(t−168h), p(t−336h), p(t−504h), p(t−672h)]','Median of four weekly lags','Four preceding observations of the same weekday and hour','Median over four historical prices'),
      ('naive_flat','D-1 daily mean (flat)','mean_h price(D−1,h)','Daily mean broadcast','Yesterday’s whole daily price curve','Mean over the preceding day; repeat for every target hour')]
    for identifier,name,formula,operator,inputs,agg in rules:
        row=next(r for r in baselines if r['method']==name)
        append(identifier,name,'Naïve',{}, {s:{'mae':float(row[s+'_mae']),'n_hours':None} for s in ('val','test')}, evidence='figure_export',source_path='figures/data/baselines_mae.csv',
               parameters=0,seed=None,update='Fixed historical-price rule; no training',naive_formula=formula,naive_operator=operator,naive_inputs=inputs,naive_description=inputs,naive_aggregation=agg,presentation_slide=11,
               evidence_note='Rounded MAE from the original figure export; exact masks/counts and executable baseline scratchpad were not retained in that export.')
    for identifier,name in [('lear_static','LEAR (static fit on train)'),('lear_monthly','LEAR (refit monthly; trailing 730 days)'),('lear_oracle','LEAR + perfect same-day weather')]:
        row=next(r for r in baselines if r['method']==name)
        append(identifier,name,'LEAR',{'rolling':identifier=='lear_monthly'}, {s:{'mae':float(row[s+'_mae']),'n_hours':None} for s in ('val','test')},
               evidence='figure_export',source_path='figures/data/baselines_mae.csv',parameters=None,seed=None,update='Monthly refit on trailing 730 days' if identifier=='lear_monthly' else 'Static fit on training split',presentation_slide=11,
               evidence_note='Rounded figure-export score; LEAR implementation details are recorded in docs/PIPELINE_REVIEW.md. The same-day-weather variant is an oracle ablation.' if identifier=='lear_oracle' else 'Rounded figure-export score; exact masks and fitted coefficients were not retained. Architecture settings follow docs/PIPELINE_REVIEW.md.')
    live=json.loads(source('results/live_weather_comparison.json'));cfg=config('c3s_gat_interconnects_curves');cfg['epochs']=54
    append('gat_live','Daily GAT · zone weather · current service','GATv2',cfg,{'test':{'mae':live['price']['zone_weighted']['mae'],'rmse':live['price']['zone_weighted']['rmse'],'n_hours':live['price']['zone_weighted']['hours']}},
           source_path='results/live_weather_comparison.json',parameters=100033,seed=0,comparison_group='live_weather',live=True,
           update='Four epochs per two-month update; deployed weights frozen through 2026-07-31',
           training_protocol={'initial_epochs':54,'update_epochs':4,'update_window':'previous two calendar months','deployed_trained_through':'2026-07-31','daily_retraining':False},
           config_file='configs/experiments/c3s_gat_interconnects_curves.yaml',
           evidence_note='This card scores one fixed seed-0 checkpoint with the zone-weather adapter on August–September 2026. The daily service refreshes inputs, not model weights. Separate from the presentation’s monthly-update experiment.')
    code={}
    for path in ['epgnn/models/gat_scope.py','epgnn/models/gat_constraints.py','epgnn/models/gru_mlp.py','epgnn/models/encoders.py','epgnn/models/xgb.py','epgnn/models/asof.py','epgnn/data/scaling.py','epgnn/data/features.py','epgnn/train.py','docs/PIPELINE_REVIEW.md','figures/data/baselines_mae.csv']:
        raw=source(path);code[path]=raw.decode()
    for row in models:
        cfg_path=row.get('config_file')
        if cfg_path:
            raw=source(cfg_path);code[cfg_path]=raw.decode()
        row.setdefault('evidence_note','Saved metrics from the named result JSON; static and monthly results use their respective metric blocks.')
        row['periods']={'val':['2024-04-01','2025-03-31'],'test':live['period'] if row['comparison_group']=='live_weather' else ['2025-04-01','2026-09-30']}
        row['availability']='Daily live inference available' if row['live'] else 'Historical results and architecture'
        row['parameter_basis']='Stored run metadata' if row['evidence']=='saved_run' and row['id']!='gat_live' else 'Calculated from corresponding source/config' if row.get('parameters') else 'No trainable parameters' if row.get('parameters')==0 else 'Not retained / not applicable'
        row['timing_note']='Historical explanatory inputs include ERA5/PECD reanalysis and unverified publication vintages; as-of valid-time guards alone do not certify publication-time availability.' if row['family'] in ('GATv2','GRU–MLP','XGBoost','LEAR') else 'Uses prior auction prices; the figure export does not reconstruct original publication/revision vintages.'
        if row['id']=='lear_oracle':row['timing_note']='Oracle ablation using actual delivery-day weather. Not a live forecasting input set.'
    presentation_info={'name':'CS224w project.pptx','model_slide':11,'architecture_slide':7,'sha256':hashlib.sha256(presentation.read_bytes()).hexdigest() if presentation else None}
    graph=json.loads(source('configs/live_forecast_graph.json'))
    return {'schema_version':1,'default_model':'gat_interconnects_curves_monthly','presentation':presentation_info,
            'models':models,'topology':graph,'sources':sources,'code':code,
            'comparison_groups':{'presentation':{'label':'Presentation study · full validation / test','note':'Validation 2024-04-01–2025-03-31; Test 2025-04-01–2026-09-30. Presentation/figure-only rows retain rounded scores and unknown sample counts. These are exploratory historical comparisons, not a fresh blind test.'},
                                 'live_weather':{'label':'Live weather check · test-period subset','note':'One fixed seed-0 checkpoint with zone-weather inputs, Test delivery dates 2026-08-01–2026-09-30; 62,760 observed zone-hours. Different protocol and denominator from the presentation study.'}}}


def collect_local(catalogue, directory):
    """Promote completed local fits; keep slide exports only in the archive download."""
    import copy
    plan = json.loads((directory / 'plan.json').read_text())
    lookup = {m['id']: m for m in catalogue['models']}
    templates = {'gat_interconnects_curves':'gat_interconnects_curves_static', 'gat_self_curves':'gat_self_curves_static',
                 'gat_full_curves':'gat_full_curves_static', 'gat_jao_curves':'gat_jao_static',
                 'gat_constraints_curves':'gat_constraints_static', 'gru_mlp':'c25_gru_mlp_asof',
                 'xgb_zone':'c1_xgb_zone_asof', 'xgb_neighbours':'c2_xgb_neighbours_asof', 'lear':'lear_static'}
    local = []
    for job in plan['jobs']:
        complete = directory / job['id'] / 'completed.json'
        if not complete.exists():
            continue
        provenance = json.loads((directory / job['id'] / 'provenance.json').read_text())
        for name in json.loads(complete.read_text())['records']:
            result_path = ROOT / 'results' / (name + '.json')
            record = json.loads(result_path.read_text())
            template = 'naive_' + record['config']['rule'] if job['id']=='naive' else templates[job['id']]
            model = copy.deepcopy(lookup[template])
            model.update(id=name, name='Local fit · '+ (model['name'] if job['id']=='naive' else job['label']),
                config=record['config'], config_file=job['config'], metrics={s:m['all'] for s,m in record['metrics'].items()},
                evidence='local_run', source=str(result_path.relative_to(ROOT)), comparison_group='local_families', live=False,
                update='Fixed historical-price rule; no training' if job['id']=='naive' else 'Static fit; validation-selected stopping; seed 0',
                evidence_note='New local run on the complete available training split. No rolling updates or synthetic augmentation. Source and configuration were captured by the training worker.',
                parameter_basis='Counted on the instantiated trained model' if record['info'].get('n_params') else 'Fitted estimator metadata; see recorded structure',
                seed=None if job['id']=='naive' else 0,
                actual_structure=record['info'], periods={'val':plan['periods']['val'],'test':plan['periods']['test']})
            if 'n_params' in record['info']:
                model['parameters']=record['info']['n_params']
            architecture_path=directory/job['id']/'architecture.json'
            if architecture_path.exists():
                model['actual_structure']=json.loads(architecture_path.read_text())
                assert model['actual_structure']['parameters']==model['parameters'],name
            if model['family']=='LEAR':
                model['parameters']=sum(f['nonzero_coefficients']+1 for f in record['info']['fits'])
                model['parameter_basis']='Nonzero LASSO coefficients plus one intercept per fitted zone/hour model'
                model['update']='Static fit; AIC-selected L1 penalty; no monthly refit'
                model['operations']=[op('curves','Inputs','Lagged price and load curves','151 features per zone/day',
                    '96 prices (D−1,D−2,D−3,D−7), 48 load forecasts (D,D−7), seven weekday dummies. Brussels clock hours; repeated DST hours are averaged.',source='epgnn/models/lear.py'),
                    op('robust-scale','Preprocessing','Train-only robust transform','144 continuous inputs + 7 weekday dummies',
                    'Fit median and MAD on training rows. Apply asinh((x−median)/MAD) to continuous inputs and the target; leave weekday dummies unchanged.',normalization='Training-only median/MAD then asinh',source='epgnn/models/lear.py'),
                    op('lasso','Estimator','AIC-selected LASSO',str(record['info']['models_fitted'])+' fitted zone/hour models',
                    'Static LassoLarsIC fits, one per zone and local clock hour. Invert the fitted target transform. Missing input curves use: '+record['info']['fallback'],aggregation='L1-regularized weighted feature sum',source='epgnn/models/lear.py')]
            if model['family']=='Naïve':
                for operation in model['operations']:operation['source']='epgnn/models/naive.py'
                model['evidence_note']='Recomputed from executable historical-price rules. The metric mask excludes hours without the history required by that rule; denominators can differ between rules.'
            model['code']={k:v['text'] for k,v in provenance['sources'].items() if k in {job['config'],*(o['source'].split(':')[0] for o in model['operations'])}}
            model['source_hashes']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in model['code'].items()}
            local.append(model)
    catalogue['archived_models']=[m for m in catalogue['models'] if not m['live']]
    catalogue['models']=local+[lookup['gat_live']]
    catalogue['default_model']=next((m['id'] for m in local if 'gat_interconnects' in m['id']),local[0]['id'] if local else 'gat_live')
    catalogue['local_training']={'plan':plan, 'status_url':'family-training-status.json'}
    catalogue['comparison_groups']={'local_families':{'label':'Local family reruns · static fits',
        'note':'Validation 2024-04-01–2025-03-31; Test 2025-04-01–2026-09-30, delivery dates in Europe/Brussels. Price MAE/RMSE use EUR/MWh. Seed 0 for learned models; deterministic naïve rules. All available real training rows from 2016-01-01 through 2024-03-31; validation chooses stopping, test only scores. Naïve rules can have different valid-history masks; counts are shown per row.'},
        'live_weather':catalogue['comparison_groups']['live_weather']}
    return catalogue


def collect_full_split_weather(catalogue):
    """Add the completed exact-split runs to the local static comparison."""
    import copy

    relative = 'results/weather_full_split.json'
    path = ROOT / relative
    if not path.exists():
        return catalogue
    raw = path.read_bytes()
    run = json.loads(raw)
    reference = next((m for m in catalogue['models'] if m['id'] == 'family_20261205_gat_interconnects_curves'), None)
    if reference is None:
        return catalogue
    eval_splits = ('val', 'test')
    benchmark_periods = {split: run['periods'][split] for split in eval_splits}
    if benchmark_periods != reference['periods']:
        raise ValueError('The morning-weather fit uses different benchmark dates')
    labels = {
        'control': 'Physical GAT · matched cutoff control',
        'weather': 'Physical GAT · morning weather in 10 zones',
        'net_load': 'Physical GAT · morning weather + net load',
    }
    catalogue['sources'][relative] = hashlib.sha256(raw).hexdigest()
    for arm, label in labels.items():
        outcome = run['arms'][arm]
        metrics = {split: outcome['metrics'][split]['all'] for split in eval_splits}
        if any(metrics[split]['n_hours'] != reference['metrics'][split]['n_hours'] for split in eval_splits):
            raise ValueError('The morning-weather fits must score the same zone-hours as the physical GAT')
        structure = outcome['architecture']
        model = copy.deepcopy(reference)
        code = model['code']
        for name in ('epgnn/weather_full_split.py', 'scripts/operations/fetch_gfs_morning_weather.py'):
            code[name] = (ROOT / name).read_text()
        model.update(
            id='weather_full_split_' + arm, name=label, source=relative, metrics=metrics,
            config=run['config'] | {'forecast_features': outcome['features'], 'guard_price_lag24': True},
            parameters=structure['parameters'], actual_structure=structure,
            parameter_basis='Counted on the instantiated trained model',
            update=f'Static fit with early stopping at validation epoch {outcome["fit"]["best_epoch"]}, seed 0',
            evidence_note='Original training, validation and test dates. All three weather-study arms share the same physical graph, initial shared weights and cutoff guard. The older family control uses its original price-lag handling.',
            timing_note='Price lags are guarded on the 25-hour clock-change day. The ten-zone GFS archive starts in May 2021. Archived load revisions and original weather receipt times remain unverified.' if outcome['features'] else 'Price lags are guarded on the 25-hour clock-change day. The shared lagged weather and ENTSO-E inputs retain their original publication-vintage limitations.',
            training_protocol={'fit': run['periods']['fit'], 'best_epoch': outcome['fit']['best_epoch'],
                               'cutoff_utc': run['cutoff_utc']},
            source_hashes={name: hashlib.sha256(value.encode()).hexdigest() for name, value in code.items()},
        )
        architecture(model)
        model['operations'][0]['normalization'] = 'Training statistics are frozen for validation and test'
        catalogue['models'].insert(-1, model)
    return catalogue


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--presentation',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/model_catalogue.json')
    parser.add_argument('--local-suite',type=Path)
    args=parser.parse_args();catalogue=collect(args.presentation)
    if args.local_suite:
        catalogue = collect_full_split_weather(collect_local(catalogue, args.local_suite))
    args.output.write_text(json.dumps(catalogue,indent=2,allow_nan=False)+'\n')
    print(f'Exported {len(catalogue["models"])} model variants to {args.output}')

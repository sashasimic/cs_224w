"""Protect temporal separation and matched scoring in the new local experiments."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from epgnn.daily_replay import label_time, scores, update_days
from epgnn.models.lear import daily_design, robust


class ReplayTiming(unittest.TestCase):
    def test_labels_enter_only_after_auction(self):
        days=pd.date_range('2026-07-01','2026-10-02').strftime('%Y-%m-%d').to_numpy()
        before=update_days(days,'2026-10-01')
        after=update_days(days,'2026-10-01',after_auction=True)
        self.assertEqual(len(before),60);self.assertEqual(len(after),60)
        self.assertEqual(days[before[-1]],'2026-09-30')
        self.assertEqual(days[after[-1]],'2026-10-01')
        origin=pd.Timestamp('2026-09-30T10:00Z')
        self.assertLess(label_time(days[before[-1]]),origin)
        self.assertGreater(label_time(days[after[-1]]),origin)
        self.assertLess(label_time(days[after[-1]]),origin+pd.Timedelta(days=1))

    def test_comparisons_use_the_same_hours(self):
        frame=pd.DataFrame({'target_valid':[True,True,True,False],'actual':[10.,20.,30.,40.],
            'daily':[11.,22.,np.nan,40.],'frozen':[12.,np.nan,35.,40.],
            'load_benchmark':[13.,20.,30.,40.],'weekly':[14.,20.,30.,40.],
            'zone':['DE_LU']*4,'delivery_date':['2026-10-01']*4})
        result=scores(frame)
        self.assertEqual(result['matched_hours'],1)
        for value in result['overall'].values():self.assertEqual(value['hours'],1)
        self.assertEqual(result['overall']['daily']['mae'],1)
        self.assertEqual(result['overall']['weekly']['mae'],4)


class LearInputs(unittest.TestCase):
    def test_target_day_prices_are_not_features(self):
        hours=pd.date_range('2026-01-01','2026-01-13',freq='h',inclusive='left',tz='Europe/Brussels')
        nodes=pd.DataFrame({'zone':'DE_LU','ts_utc':hours.tz_convert('UTC'),'delivery_date':hours.strftime('%Y-%m-%d'),
                            'hour_local':hours.hour,'price':np.arange(len(hours),dtype=float),'load_fc':100.})
        days,x,y=daily_design(nodes,['DE_LU'])
        changed=nodes.copy();changed.loc[changed.delivery_date>='2026-01-10','price']=1e9
        _,future,_=daily_design(changed,['DE_LU'])
        index=np.flatnonzero(days=='2026-01-10')[0]
        np.testing.assert_equal(x[index],future[index])
        self.assertEqual(x.shape[-1],151)
        self.assertFalse(np.array_equal(x[index+1],future[index+1]))

    def test_constant_inputs_have_finite_robust_scale(self):
        center,scale=robust(np.ones((10,5)))
        self.assertTrue(np.isfinite(np.arcsinh((np.ones(5)-center)/scale)).all())


class DownloadRepair(unittest.TestCase):
    def test_extension_preserves_history_and_the_25_hour_delivery_day(self):
        path=Path(__file__).resolve().parents[1]/'scripts/operations/extend_dataset.py'
        spec=importlib.util.spec_from_file_location('test_extension_build',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        start=pd.Timestamp('2026-10-25',tz='Europe/Brussels').tz_convert('UTC')
        end=pd.Timestamp('2026-10-26',tz='Europe/Brussels').tz_convert('UTC')
        zones=['DE_LU','FR']
        def grid(hours):
            frame=pd.MultiIndex.from_product([zones,hours],names=['zone','ts_utc']).to_frame(index=False)
            local=frame.ts_utc.dt.tz_convert('Europe/Brussels')
            frame['delivery_date']=local.dt.strftime('%Y-%m-%d');frame['hour_local']=local.dt.hour
            frame['dow']=local.dt.day_of_week;frame['month']=local.dt.month
            return frame
        old=grid(pd.date_range(start-pd.Timedelta(days=3),start,freq='h',inclusive='left'))
        for col in ['price','load_fc','net_import',*module.zone_features.WEATHER]:old[col]=2.
        old['has_price']=True;old['price_filled']=False
        fresh=grid(pd.date_range(start,end,freq='h',inclusive='left'))
        data={col:fresh[['zone','ts_utc']].assign(**{col:3.}) for col in ['price','load_fc']}
        flow=pd.DataFrame({'zone':np.repeat(zones,len(fresh)//2),'to_zone':np.repeat(zones[::-1],len(fresh)//2),
                           'ts_utc':np.tile(pd.date_range(start,end,freq='h',inclusive='left'),2),'flow':1.})
        data['flow']=flow
        adapted=fresh[['zone','ts_utc']].copy()
        for col in module.zone_features.WEATHER:adapted[col]=.5
        constraints=pd.DataFrame({'ts_utc':[start-pd.Timedelta(hours=1)],'constraint_id':['test'],
            **{col:[.3] for col in module.K.NODE_FEATURES},**{f'ptdf_{z}':[.2 if z=='DE_LU' else 0.] for z in module.K.CORE_ZONES}})
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(module.pd,'read_parquet',side_effect=lambda p:constraints.copy() if 'constraints_hourly' in str(p) else old.copy()),patch.object(module.zone_features.graphs,'adjacency',return_value=np.array([[0.,1.],[1.,0.]])):
                result=module.build(Path(folder),data,adapted,None,start,end)
            stored=pd.read_parquet(Path(folder)/'features/zone_features_hourly.parquet')
            extension=stored[stored.ts_utc>=start]
            self.assertEqual(len(extension),50)
            self.assertTrue(extension.groupby('zone').size().eq(25).all())
            self.assertTrue(stored[stored.ts_utc<start].price.eq(2.).all())
            self.assertEqual(result['price_zone_hours'],50)
            self.assertTrue(extension.weather_source.str.contains('Open-Meteo').all())

    def test_partial_windows_retry_next_day_and_complete_windows_are_cached(self):
        path=Path(__file__).resolve().parents[1]/'scripts/operations/extend_dataset.py'
        spec=importlib.util.spec_from_file_location('test_extension_module',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        clock=['2026-10-02T07:00:00+00:00'];calls=[]
        def fetch(kind,eic,start,end,token,directory,target=None):
            calls.append(kind)
            index=pd.date_range(start,end,freq='h',inclusive='left')
            if kind=='price' and calls.count('price')==1:index=index.delete(5)
            series=pd.Series(1.,index=index)
            if kind=='price' and calls.count('price')>1:series.iloc[0]=np.nan
            return series,{'series':kind,'received_at':clock[0],'status':'ok','request_id':kind,'complete_hours':len(series)}
        with tempfile.TemporaryDirectory() as folder,patch.object(module.feeds,'credential',return_value='test'),patch.object(module.feeds,'now',side_effect=lambda:clock[0]),patch.object(module.feeds,'entsoe_series',side_effect=fetch),patch.object(module.time,'sleep'):
            args=(Path(folder),pd.Timestamp('2026-10-01',tz='UTC'),pd.Timestamp('2026-10-02',tz='UTC'),{'DE_LU':{'eic':'test'}},{'zones':['DE_LU'],'edges':[[],[]]})
            module.entsoe(*args)
            self.assertEqual(len(calls),2)
            module.entsoe(*args)
            self.assertEqual(len(calls),2)
            clock[0]='2026-10-03T07:00:00+00:00'
            result,_=module.entsoe(*args)
            self.assertEqual(calls.count('price'),2);self.assertEqual(calls.count('load_fc'),1)
            self.assertEqual(len(result['price']),24)
            self.assertEqual(int(result['price'].price.notna().sum()),24)


if __name__=='__main__':unittest.main()

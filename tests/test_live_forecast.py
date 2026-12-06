"""Operational invariants: complete hours, cutoff isolation, DST and immutable forecasts."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from epgnn.live_forecast import feeds, features, service, weather
from epgnn.walk_forward import publish_json


def document(points, resolution='PT15M', curve='A01', currency='EUR', auction='1'):
    return f'''<Publication_MarketDocument xmlns="urn:test"><type>A44</type><TimeSeries>
    <in_Domain.mRID>AREA</in_Domain.mRID><out_Domain.mRID>AREA</out_Domain.mRID>
    <currency_Unit.name>{currency}</currency_Unit.name><price_Measure_Unit.name>MWH</price_Measure_Unit.name>
    <classificationSequence_AttributeInstanceComponent.position>{auction}</classificationSequence_AttributeInstanceComponent.position>
    <curveType>{curve}</curveType><Period><timeInterval><start>2026-12-01T00:00Z</start><end>2026-12-01T01:00Z</end></timeInterval>
    <resolution>{resolution}</resolution>{''.join(f'<Point><position>{i}</position><price.amount>{v}</price.amount></Point>' for i,v in points)}
    </Period></TimeSeries></Publication_MarketDocument>'''.encode()


def parsed(raw):
    return feeds.parse_entsoe(raw, 'price', pd.Timestamp('2026-12-01T00:00Z'), pd.Timestamp('2026-12-01T01:00Z'), 'AREA')


class LiveForecastTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory=Path(temporary.name)

    def test_subhour_complete_mean_and_negative_prices(self):
        assert parsed(document([(1,-10),(2,10),(3,20),(4,40)])).iloc[0] == 15
        assert np.isnan(parsed(document([(1,10),(2,20),(3,30)])).iloc[0])


    def test_step_curves_and_primary_auction(self):
        assert parsed(document([(1,10),(3,30)], curve='A03')).iloc[0] == 20
        assert np.isnan(parsed(document([(1,999)], resolution='PT60M', auction='2')).iloc[0])


    def test_finest_resolution_cannot_be_repaired_by_coarse_values(self):
        from xml.etree import ElementTree as ET
        fine=ET.fromstring(document([(1,10),(2,20),(3,30)]))
        coarse=ET.fromstring(document([(1,1000)], resolution='PT60M'))
        fine.append(list(coarse)[1])
        assert np.isnan(parsed(ET.tostring(fine)).iloc[0])


    def test_invalid_price_document_rejected(self):
        for raw in [document([(1,1),(1,2)]), document([(1,1)], currency='GBP'), document([(0,1)])]:
            with self.assertRaises(ValueError): parsed(raw)


    def test_acknowledgements_are_not_authentication_success(self):
        assert parsed(b'<Acknowledgement_MarketDocument><Reason><text>No matching data found</text></Reason></Acknowledgement_MarketDocument>').empty
        with self.assertRaises(ValueError):
            parsed(b'<Acknowledgement_MarketDocument><Reason><text>Invalid token</text></Reason></Acknowledgement_MarketDocument>')


    def test_delivery_bounds_are_local_calendar_days(self):
        for day,hours in [('2027-03-28',23),('2027-10-31',25),('2026-12-05',24)]:
            a,b,c=features.bounds(day)
            assert (b-a)/pd.Timedelta(hours=1)==hours
            assert c.hour==10 and c.date()==(pd.Timestamp(day)-pd.Timedelta(days=1)).date()


    def test_target_prices_and_future_weather_flows_never_enter_features(self):
        first,end,cutoff=features.bounds('2026-12-05');start=first-pd.Timedelta(days=18)
        ts=pd.date_range(start,end,freq='h',inclusive='left')
        values={'FR':pd.Series(np.arange(len(ts),dtype=float),index=ts)}
        wx=pd.DataFrame({'zone':'FR','ts_utc':ts,**{c:1. for c in ('temp_pw','temp_anom','wind_cf','solar_cf')}})
        frame=features.build(['FR'],start,end,'2026-12-05',values,values,values,wx,cutoff)
        assert frame.loc[frame.ts_utc>=first,'price'].isna().all()
        assert frame.loc[frame.ts_utc>cutoff,'temp_pw'].isna().all()
        assert frame.loc[frame.ts_utc+pd.Timedelta(hours=1)>cutoff,'net_import'].isna().all()
        target=frame[frame.delivery_date=='2026-12-05']
        assert target.price_lag168.notna().all()
        assert target.temp_pw_asof.notna().all()


    def test_freeze_is_idempotent_and_refuses_late_candidates(self):
        tmp_path=self.directory
        cutoff=pd.Timestamp('2026-12-04T10:00Z')
        candidate={'generated_at':'2026-12-04T09:59:00Z','input_received_at':'2026-12-04T09:58:00Z','zones':{'FR':[1,2]},'status':'candidate'}
        publish_json(tmp_path/'candidate.json',candidate)
        assert not service.freeze(tmp_path,cutoff,cutoff-pd.Timedelta(seconds=1))
        assert service.freeze(tmp_path,cutoff,cutoff)
        original=(tmp_path/'forecast.json').read_bytes()
        candidate['zones']={};publish_json(tmp_path/'candidate.json',candidate)
        assert not service.freeze(tmp_path,cutoff,cutoff+pd.Timedelta(hours=1))
        assert (tmp_path/'forecast.json').read_bytes()==original
        other=tmp_path/'other';other.mkdir();candidate['input_received_at']='2026-12-04T10:00:01Z'
        publish_json(other/'candidate.json',candidate)
        with self.assertRaises(ValueError):service.freeze(other,cutoff,cutoff+pd.Timedelta(hours=1))


    def test_failed_refresh_preserves_previous_public_data(self):
        tmp_path=self.directory
        args=SimpleNamespace(state=tmp_path,output=tmp_path/'public.json',command='tick')
        directory=tmp_path/'days/2026-12-05';directory.mkdir(parents=True)
        record={k:None for k in ('delivery_day','status','generated_at','input_received_at','cutoff','hours','zones','model','forecast_markets','feed_summary')}
        record.update(delivery_day='2026-12-05',status='frozen',zones={'FR':{'gat':[1,2]}},private_raw='must not leak')
        publish_json(directory/'forecast.json',record)
        def fail(*_):raise OSError('URL could contain a credential')
        with patch.object(service,'tick',fail):
            with self.assertRaises(SystemExit):service.run(args,[])
        result=json.loads(args.output.read_text())
        assert result['days'][0]['zones']['FR']['gat']==[1,2]
        assert 'private_raw' not in result['days'][0]
        assert not result['status']['ok'] and 'credential' not in args.output.read_text()


    def test_weather_adapter_clips_capacity_factors_and_solar_night(self):
        frame=pd.DataFrame({'zone':['FR','FR'],'ts_utc':pd.to_datetime(['2026-12-04T01:00Z','2026-12-04T12:00Z']),
                            'temperature_2m':[5,10],'wind_speed_100m':[5,10],'shortwave_radiation':[0,200]})
        coef=np.zeros((11,4));coef[0]=[10,-2,2,2]
        adapter={'mappings':{'FR':{'mean':[0]*10,'std':[1]*10,'coef':coef.tolist()}}}
        out=weather.apply(frame,adapter)
        assert out.wind_cf.tolist()==[1,1] and out.solar_cf.tolist()==[0,1]

    def test_late_capture_seals_earlier_candidate_without_running_inference(self):
        day='2026-12-05';directory=self.directory/'days'/day;directory.mkdir(parents=True)
        original={'generated_at':'2026-12-04T09:50:00Z','input_received_at':'2026-12-04T09:49:00Z','status':'candidate','zones':{'FR':[12,34]}}
        publish_json(directory/'candidate.json',original)
        args=SimpleNamespace(state=self.directory)
        with patch.object(feeds,'now',return_value='2026-12-04T10:02:00Z'), patch.object(service,'collect',return_value=(None,pd.Timestamp('2026-12-04T10:01:00Z'),[])), patch.object(features,'infer') as inference:
            record=service.forecast(args,[],day,directory)
        inference.assert_not_called()
        assert record['status']=='frozen' and record['zones']==original['zones']

    def test_outcome_failure_keeps_forecast_and_existing_outcomes(self):
        directory=self.directory/'days/2026-12-05';directory.mkdir(parents=True)
        record={'hours':['2026-12-05T00:00:00Z'],'zones':{'FR':{'gat':[20]}}}
        outcome={'received_at':'2026-12-04T13:30Z','zones':{'FR':[15]}}
        publish_json(directory/'forecast.json',record);publish_json(directory/'outcomes.json',outcome)
        before=(directory/'forecast.json').read_bytes(),(directory/'outcomes.json').read_bytes()
        args=SimpleNamespace(state=self.directory)
        with patch.object(feeds,'now',return_value='2026-12-04T18:00Z'), patch.object(feeds,'credential',return_value='private'), patch.object(feeds,'entsoe_series',return_value=(pd.Series(dtype=float),{'status':'unavailable'})):
            with self.assertRaises(RuntimeError):
                service.refresh_outcomes(args,[{'zone':'FR','eic':'AREA'}])
        assert before==((directory/'forecast.json').read_bytes(),(directory/'outcomes.json').read_bytes())

class GeographicWeatherTests(unittest.TestCase):
    def geography(self):
        return {'fingerprint':'test', 'zones':{'FR':{'points':[
            {'zone':'FR','point_id':'a','population_weight':.8,'area_weight':.25},
            {'zone':'FR','point_id':'b','population_weight':.2,'area_weight':.75}]}}}

    def observations(self):
        return pd.DataFrame({'zone':['FR','FR'],'point_id':['a','b'],
            'ts_utc':pd.to_datetime(['2026-08-01T12:00Z']*2),
            'temperature_2m':[10,30],'wind_speed_100m':[2,12],'shortwave_radiation':[0,1000]})

    def test_temperature_population_weights_and_local_power_conversion(self):
        row=weather.aggregate(self.observations(),self.geography()).iloc[0]
        self.assertAlmostEqual(row.temperature_2m,14)
        self.assertAlmostEqual(row.wind_power_proxy,.75)
        self.assertAlmostEqual(row.solar_power_proxy,.735)
        self.assertAlmostEqual(row.wind_speed_100m,9.5)

    def test_missing_sample_does_not_change_the_weighted_region(self):
        row=weather.aggregate(self.observations().iloc[:1],self.geography()).iloc[0]
        self.assertTrue(np.isnan(row.temperature_2m))
        self.assertTrue(np.isnan(row.wind_power_proxy))
        with self.assertRaises(ValueError):
            weather.aggregate(pd.concat([self.observations(),self.observations()]),self.geography())

    def test_geographic_samples_are_deterministic_and_preserve_both_masses(self):
        from epgnn.live_forecast.geography import quadrature
        longitude,latitude=np.meshgrid(np.linspace(1,5,20),np.linspace(43,49,25))
        population=np.ones(longitude.size);population[10]=1000
        a=quadrature(longitude.ravel(),latitude.ravel(),population)
        b=quadrature(longitude.ravel(),latitude.ravel(),population)
        self.assertEqual(a,b);self.assertEqual(len(a),6)
        self.assertAlmostEqual(sum(p['population_weight'] for p in a),1)
        self.assertAlmostEqual(sum(p['area_weight'] for p in a),1)
        for p in a:
            self.assertTrue(1<=p['longitude']<=5 and 43<=p['latitude']<=49)

    def test_original_anomaly_reference_and_leap_day(self):
        calendar=pd.date_range('2001-01-01','2002-01-01',inclusive='left',freq='h')
        climatology=np.arange(8760,dtype=float)
        timestamps=pd.Series(pd.to_datetime(['2028-02-29T00:00Z','2026-01-01T00:00Z']))
        actual=weather.reference(timestamps,climatology)
        a=climatology[calendar.get_loc(pd.Timestamp('2001-02-28'))];b=climatology[calendar.get_loc(pd.Timestamp('2001-03-01'))]
        self.assertEqual(actual.tolist(),[(a+b)/2,0])

    def test_manifest_covers_exact_model_roster_with_normalized_weights(self):
        root=Path(__file__).resolve().parents[1]
        manifest=json.loads((root/'configs/live_weather_geography.json').read_text())
        roster=json.loads((root/'configs/live_forecast_zones.json').read_text())
        self.assertEqual(set(manifest['zones']),{r['zone'] for r in roster})
        identifiers=[]
        for zone,record in manifest['zones'].items():
            self.assertEqual(len(record['points']),6)
            for key in ['population_weight','area_weight']:
                self.assertAlmostEqual(sum(p[key] for p in record['points']),1)
                self.assertTrue(all(p[key]>=0 for p in record['points']))
            identifiers.extend(p['point_id'] for p in record['points'])
        self.assertEqual(len(identifiers),len(set(identifiers)))

    def test_adapter_refuses_a_changed_sampling_manifest(self):
        import hashlib
        geography=self.geography();geography.pop('fingerprint')
        geography['fingerprint']=hashlib.sha256(json.dumps(geography,sort_keys=True).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            state=Path(directory)
            publish_json(weather.adapter_path(state,geography),{'geography_fingerprint':geography['fingerprint']})
            weather.load(state,geography)
            geography['zones']['FR']['points'][0]['population_weight']=.5
            with self.assertRaises(ValueError):weather.load(state,geography)

    def test_wrong_zone_label_is_rejected(self):
        frame=self.observations();frame.loc[0,'zone']='DE_LU'
        with self.assertRaises(ValueError):weather.aggregate(frame,self.geography())


if __name__ == "__main__":
    unittest.main()

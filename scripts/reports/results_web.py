"""Build the experiment review website from tracked snapshots without training data."""

import argparse
import base64
import html
import json
import re
import runpy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).parent
PAGES = {
    'index': 'European electricity price experiments',
    'models': 'Models and architecture browser',
    'cutoff-audit': 'Audited day-ahead GAT baseline',
    'heat-experiments': 'Heat experiments | European power prices',
    'latest': 'Latest daily electricity price forecasts',
    'europe-map': 'European bidding-zone graph through time',
    'updates': 'How much recent training helps',
    'morning-weather': 'Day-ahead price forecasts with morning weather',
    'augmentation': 'Does simulation add value?',
    'constraints': 'What JAO constraints contributed',
    'early-stopping': 'Choosing the initial training budget',
    'markets': 'ENTSO-E benchmark by market',
    'methods': 'Model, timing and reproduction',
}
NAVIGATION_LABELS = {
    'index': 'Overview',
    'models': 'Models & architecture',
    'cutoff-audit': 'Cutoff audit',
    'heat-experiments': 'Heat experiments',
    'latest': 'Latest forecasts',
    'europe-map': 'Europe graph',
    'updates': 'Recent training',
    'morning-weather': 'Morning weather',
    'augmentation': 'Simulation',
    'constraints': 'JAO constraints',
    'early-stopping': 'Initial fit',
    'markets': 'Markets',
    'methods': 'Methods',
}


def legacy_model_switch(document, menu, script):
    """Keep the shared model chooser available in the older standalone report routes."""
    bar = ('<div class="legacy-model-bar" style="width:min(1100px,calc(100% - 36px));margin:1rem auto;padding:1rem;border:1px solid #35414c;border-radius:.5rem">'
           '<a id="model-browser-link" href="models.html">Models and architecture</a>'
           '<label for="global-model" style="display:block;margin:.5rem 0;font-size:14px">Browse a model</label>'
           '<select id="global-model" aria-label="Global model browser selection" style="width:100%;min-height:44px;font-size:14px"></select></div>')
    opening = re.search(r'<main\b[^>]*>', document)
    if opening:
        document = document[:opening.end()] + bar + document[opening.end():]
    else:
        heading = re.search(r'<h1\b', document)
        if not heading:
            raise ValueError('Cannot locate the legacy report content')
        document = document[:heading.start()] + bar + document[heading.start():]
    additions = '<script id="model-catalogue" type="application/json">' + menu + '</script><script>' + script + '</script>'
    return document.replace('</html>', additions+'</html>')


def build(snapshot, output):
    data = json.loads(snapshot.read_text())
    if data['schema_version'] != 1:
        raise ValueError('Unsupported experiment snapshot schema')
    template = (TEMPLATES / 'experiment_review.html').read_text()
    css = (TEMPLATES / 'experiment_review.css').read_text() + '\n' + (TEMPLATES / 'models.css').read_text()
    models = json.loads((ROOT / 'results/model_catalogue.json').read_text())
    if models['schema_version'] != 1:
        raise ValueError('Unsupported model catalogue schema')
    model_menu = json.dumps({'default_model': models['default_model'], 'models': [{k: m[k] for k in ('id','name','family','live')} for m in models['models']]}, separators=(',', ':'), allow_nan=False).replace('<','\\u003c')
    model_selection = (TEMPLATES / 'model_selection.js').read_text()
    metric_script = (TEMPLATES / 'metric_context.js').read_text()
    javascript = (
        model_selection + '\n' + metric_script + '\n' + (TEMPLATES / 'experiment_graphics.js').read_text()
        + '\n' + (TEMPLATES / 'experiment_review.js').read_text()
    )
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    output.mkdir(parents=True, exist_ok=True)
    hourly_source = ROOT / 'runs/skl_two_month_walk_forward_gpu/full/report.html'
    hourly_link = ''
    if hourly_source.is_file():
        document = hourly_source.read_text()
        payload_match = re.search(r'<script id="report-data"[^>]*>(.*?)</script>', document, re.S)
        if not payload_match:
            raise ValueError('The archived hourly report has no forecast payload')
        refreshed = (TEMPLATES / 'two_month_walk_forward.html').read_text().replace('__WALK_FORWARD_PAYLOAD__', payload_match[1])
        (output / 'walk-forward.html').write_text(legacy_model_switch(refreshed, model_menu, model_selection))
        hourly_link = ('<p>The original hourly forecast explorer is available at '
                       '<a href="walk-forward.html">walk-forward forecasts</a> (about 10 MB).</p>')
    four_case_source = ROOT / 'runs/augmentation_selected_gpu/full'
    if (four_case_source / 'summary.json').is_file():
        legacy_builder = runpy.run_path(str(TEMPLATES / 'augmentation_summary.py'))['build']
        legacy_builder(four_case_source, output / 'four-cases.html', data['cohorts']['price_only'])
        legacy = output / 'four-cases.html'
        legacy.write_text(legacy_model_switch(legacy.read_text(), model_menu, model_selection))
    validation_source = ROOT / 'runs/augmentation_grid_gpu/validation/report.html'
    if validation_source.is_file():
        sample = data['cohorts']['validation_price_only']
        note = ('<p id="validation-score-context" style="font-size:14px;border-left:2px solid #3a4853;padding:.5rem .8rem">'
                '<strong>Scoring data: Validation</strong> · delivery dates 2024-04-01 to 2025-03-31 (Europe/Brussels). '
                'Seed 0, three training epochs per trial. Price MAE pools 359,160 observed zone-hours across 41 zones; '
                'CORE border-spread MAE pools 166,440 valid border-hours across 19 connected CORE borders. '
                'Both errors use EUR/MWh. The grid selected the simulation ratio; these are not test scores.</p>')
        (output / 'validation.html').write_text(legacy_model_switch(validation_source.read_text().replace('</html>', note + '</html>'), model_menu, model_selection))
    for page, title in PAGES.items():
        content = (TEMPLATES / 'pages' / f'{page}.html').read_text()
        content = content.replace('__HOURLY_EXPLORER__', hourly_link)
        page_css, page_script, page_payload = css, javascript, payload
        footer = ('Split, dates, metric units and scored samples are stated beside each result. '
                  '<a href="methods.html">Evaluation methods</a> · '
                  '<a href="experiment-data.json" download>Download aggregate results</a>')
        if page == 'models':
            page_payload = json.dumps(models, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
            page_script = '\n'.join([model_selection, metric_script, (TEMPLATES / 'models.js').read_text(),
                                     (TEMPLATES / 'architecture_comparison.js').read_text()])
            footer = ('Saved results and source-backed architecture descriptions · '
                      '<a href="model-data.json" download>Download model catalogue</a> · '
                      '<a href="methods.html">Metric definitions</a>')
        if page == 'latest':
            page_css += '\n' + (TEMPLATES / 'latest.css').read_text()
            page_script = model_selection + '\n' + metric_script + '\n' + (TEMPLATES / 'latest.js').read_text()
            footer = ('Live research forecasts · <a href="latest-data.json" download>Download forecast snapshot</a> · '
                      '<a href="methods.html">Historical evaluation methods</a>')
        if page == 'cutoff-audit':
            audit_path = ROOT / 'results/cutoff_audit.json'
            audit = json.loads(audit_path.read_text())
            if audit['schema_version'] != 1:
                raise ValueError('Unsupported cutoff audit schema')
            page_payload = json.dumps(audit, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
            page_script = model_selection + '\n' + (TEMPLATES / 'cutoff_audit.js').read_text()
            shutil.copyfile(audit_path, output / 'cutoff-audit-data.json')
            footer = ('<a href="cutoff-audit-data.json" download>Download the audit results and monthly scores</a> · '
                      '<a href="methods.html">Evaluation methods</a>')
        if page == 'heat-experiments':
            chart = (TEMPLATES / 'assets/heatwave-hourly-price.png').read_bytes()
            content = content.replace('__HEATWAVE_PRICE_CHART__', base64.b64encode(chart).decode('ascii'))
            page_css += '\n' + (TEMPLATES / 'heat_experiments.css').read_text()
            page_script, page_payload = model_selection, '{}'
            footer = ('<a href="cutoff-audit.html">Cutoff audit</a> · '
                      '<a href="morning-weather.html">Morning weather experiments</a> · '
                      '<a href="methods.html">Evaluation methods</a>')
        if page == 'morning-weather':
            study_path = ROOT / 'results/morning_weather_study.json'
            page_payload = json.dumps(json.loads(study_path.read_text()), separators=(',', ':'),
                                      allow_nan=False).replace('<','\\u003c')
            page_script = model_selection + '\n' + (TEMPLATES / 'morning_weather.js').read_text()
            shutil.copyfile(study_path, output / 'weather-study-data.json')
            footer = ('<a href="weather-study-data.json" download>Download the weather study results</a> · '
                      '<a href="methods.html">Metric definitions</a>')
        if page == 'europe-map':
            map_source = ROOT / 'results/bidding_zone_timeline.json'
            graph = json.loads(map_source.read_text())
            if graph['schema_version'] != 1:
                raise ValueError('Unsupported graph timeline schema')
            page_payload = json.dumps(graph, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
            source = (TEMPLATES / 'assets/europe-zones.svg').read_text()
            paths = source[source.index('>') + 1:source.rindex('</svg>')]
            content = content.replace('__MAP_GEOGRAPHY__', paths)
            content = content.replace('__MAP_VIEWBOX__', ' '.join(map(str, graph['viewbox'])))
            page_css += '\n' + (TEMPLATES / 'europe_map.css').read_text()
            page_script = model_selection + '\n' + (TEMPLATES / 'europe_map.js').read_text()
            shutil.copyfile(map_source, output / 'graph-timeline.json')
            footer = ('Fixed reference geography from Sophie-An’s report using '
                      '<a href="https://github.com/EnergieID/entsoe-py/tree/master/entsoe/geo/geojson">entsoe-py</a> '
                      'and Natural Earth. <a href="graph-timeline.json" download>Download topology events</a>.')
        navigation = ''.join(
            f'<a href="{name}.html"' + (' aria-current="page"' if name == page else '')
            + f'>{html.escape(label)}</a>'
            for name, label in NAVIGATION_LABELS.items()
        )
        document = template.replace('__CONTENT__', content)
        for name, value in {'TITLE': html.escape(title), 'PAGE': page, 'NAVIGATION': navigation,
                            'STYLE': page_css, 'SCRIPT': page_script, 'DATA': page_payload,
                            'FOOTER': footer, 'MODEL_CATALOGUE': model_menu}.items():
            document = document.replace(f'__{name}__', value)
        path = output / f'{page}.html'
        temporary = path.with_suffix('.partial')
        temporary.write_text(document)
        temporary.replace(path)
    (output / 'model-data.json').write_text(json.dumps(models, indent=2, allow_nan=False) + '\n')
    (output / 'experiment-data.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    replay_source = ROOT / 'runs/daily_replay/20261205/report.html'
    if replay_source.is_file():
        replay_document = replay_source.read_text()
    else:
        pending = {'status':'not_started','period':['2026-10-01','2026-11-30'],'completed_days':0,'curves':{},'summary':None,'protocol':{},
                   'cohort_note':'Retrospective extension-period replay, separate from the original validation/test splits. Price MAE/RMSE use EUR/MWh on matched zone-hours.',
                   'timing_note':'Forecasts precede post-auction daily updates. Run python -m epgnn.daily_replay --wait-for-data to generate the report.',
                   'benchmark_note':'The ridge price benchmark uses ENTSO-E load forecasts. It is not an official ENTSO-E price forecast.',
                   'weather_note':'The extension uses explicitly labelled forecast-derived zone-weather proxies.'}
        replay_document = (TEMPLATES / 'daily_replay.html').read_text().replace('__REPLAY_DATA__',json.dumps(pending))
    if 'id="global-model"' not in replay_document:
        replay_document = legacy_model_switch(replay_document,model_menu,model_selection)
    (output / 'daily-replay.html').write_text(replay_document)
    weather_replay = ROOT / 'runs/weather_recency_90/report.html'
    if weather_replay.is_file():
        replay_document = weather_replay.read_text()
    else:
        pending = {
            'status': 'preparing_replay', 'period': ['2026-08-27', '2026-11-24'],
            'completed_days': 0, 'curves': {}, 'summary': None,
            'protocol': {'seed': 0, 'initial_checkpoint_trained_through': '2026-08-26',
                         'shared_warmup_epochs': 0, 'update_epochs': 1, 'window_days': 60,
                         'learning_rate': 0.0001},
            'cohort_note': '90-day retrospective replay on matched zone-hours. August and September overlap the historical test. October and November come from the independent extension.',
            'timing_note': 'Each forecast is saved before its delivery-day auction prices enter training.',
            'benchmark_note': 'The ridge benchmark is our own price forecast using ENTSO-E load forecasts and lagged prices.',
            'weather_note': 'Both GAT arms use the same archived pre-cutoff weather inputs in six zones.',
        }
        replay_document = (TEMPLATES / 'daily_replay.html').read_text().replace('__REPLAY_DATA__',json.dumps(pending))
    if 'id="global-model"' not in replay_document:
        replay_document = legacy_model_switch(replay_document, model_menu, model_selection)
    (output / 'weather-replay.html').write_text(replay_document)
    print(f'Built {len(PAGES)} HTML pages in {output} (including models, experiment reports and the live forecast tab)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=ROOT / 'results/gat_experiments.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/web-results')
    args = parser.parse_args()
    build(args.snapshot, args.output)

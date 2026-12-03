"""Build the experiment review website from the tracked aggregate results snapshot.

This command uses the Python standard library and runs without training data.
Each HTML page embeds its data, CSS and JavaScript for offline use.
"""

import argparse
import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = Path(__file__).parent
PAGES = {
    'index': 'European electricity price experiments',
    'europe-map': 'European bidding-zone graph through time',
    'updates': 'How much recent training helps',
    'augmentation': 'Does simulation add value?',
    'constraints': 'What JAO constraints contributed',
    'early-stopping': 'Choosing the initial training budget',
    'markets': 'ENTSO-E benchmark by market',
    'methods': 'Model, timing and reproduction',
}
NAVIGATION_LABELS = {
    'index': 'Overview',
    'europe-map': 'Europe graph',
    'updates': 'Recent training',
    'augmentation': 'Simulation',
    'constraints': 'JAO constraints',
    'early-stopping': 'Initial fit',
    'markets': 'Markets',
    'methods': 'Methods',
}


def build(snapshot, output):
    data = json.loads(snapshot.read_text())
    if data['schema_version'] != 1:
        raise ValueError('Unsupported experiment snapshot schema')
    template = (TEMPLATES / 'experiment_review.html').read_text()
    css = (TEMPLATES / 'experiment_review.css').read_text()
    javascript = (
        (TEMPLATES / 'experiment_graphics.js').read_text()
        + '\n' + (TEMPLATES / 'experiment_review.js').read_text()
    )
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    output.mkdir(parents=True, exist_ok=True)
    hourly_source = ROOT / 'runs/skl_two_month_walk_forward_gpu/full/report.html'
    hourly_link = ''
    if hourly_source.is_file():
        shutil.copyfile(hourly_source, output / 'walk-forward.html')
        hourly_link = ('<p>The original hourly forecast explorer is available at '
                       '<a href="walk-forward.html">walk-forward forecasts</a> (about 10 MB).</p>')
    for page, title in PAGES.items():
        content = (TEMPLATES / 'pages' / f'{page}.html').read_text()
        content = content.replace('__HOURLY_EXPLORER__', hourly_link)
        page_css, page_script, page_payload = css, javascript, payload
        footer = ('Scores in EUR/MWh. Lower MAE is better. '
                  '<a href="methods.html">Evaluation methods</a> · '
                  '<a href="experiment-data.json" download>Download aggregate results</a>')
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
            page_script = (TEMPLATES / 'europe_map.js').read_text()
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
                            'FOOTER': footer}.items():
            document = document.replace(f'__{name}__', value)
        path = output / f'{page}.html'
        temporary = path.with_suffix('.partial')
        temporary.write_text(document)
        temporary.replace(path)
    (output / 'experiment-data.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print(f'Built {len(PAGES)} offline HTML pages in {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=ROOT / 'results/gat_experiments.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/web-results')
    args = parser.parse_args()
    build(args.snapshot, args.output)

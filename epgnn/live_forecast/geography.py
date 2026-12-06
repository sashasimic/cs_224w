"""Build a small, reproducible weather quadrature inside each bidding-zone polygon.

Geometry/raster dependencies are needed only to rebuild this tracked manifest.
The daily service reads the manifest with the standard library.
"""
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from epgnn.walk_forward import publish_json

BOUNDARY_COMMIT = '2de114ce6dba908dcf7e02179278371514ffcd9b'
POPULATION_URL = ('https://jrc-ghsl.s3.eu-central-1.amazonaws.com/ghs-pop/r2023a/4326/30asec/2020/'
                  'GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif')


def download(url, path):
    if not path.exists():
        request = urllib.request.Request(url, headers={'User-Agent': 'EPGNN-Research/1.0'})
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = response.read(40_000_001)
        if len(raw) > 40_000_000:
            raise ValueError('Oversized geometry response')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return path.read_bytes()


def quadrature(longitude, latitude, population, count=6):
    """Weighted k-means medoids; temperature and land area retain distinct weights."""
    area = np.cos(np.deg2rad(latitude))
    population = np.maximum(population, 0)
    if population.sum() <= 0 or len(latitude) < 2:
        raise ValueError('Insufficient population or land cells for geographic sampling')
    mass = .5 * (population/population.sum() + area/area.sum())
    coordinates = np.column_stack([longitude*np.cos(np.deg2rad(latitude.mean())), latitude])
    first = np.argmin(((coordinates - (coordinates*mass[:, None]).sum(0))**2).sum(1))
    chosen = [first]
    for _ in range(min(count, len(latitude))-1):
        distance = ((coordinates[:, None]-coordinates[chosen])**2).sum(2).min(1)
        chosen.append(int(np.argmax(distance*mass)))
    for _ in range(40):
        assignment = ((coordinates[:, None]-coordinates[chosen])**2).sum(2).argmin(1)
        updated = []
        for index, previous in enumerate(chosen):
            members = np.flatnonzero(assignment == index)
            if not len(members):
                updated.append(previous)
                continue
            center = np.average(coordinates[members], weights=mass[members], axis=0)
            updated.append(int(members[np.argmin(((coordinates[members]-center)**2).sum(1))]))
        if chosen == updated:
            break
        chosen = updated
    chosen = sorted(set(chosen), key=lambda k: (latitude[k], longitude[k]))
    assignment = ((coordinates[:, None]-coordinates[chosen])**2).sum(2).argmin(1)
    return [{'latitude': round(float(latitude[k]), 5), 'longitude': round(float(longitude[k]), 5),
             'population_weight': float(population[assignment == i].sum()/population.sum()),
             'area_weight': float(area[assignment == i].sum()/area.sum())}
            for i, k in enumerate(chosen)]


def population_grid(cache):
    import rasterio
    from rasterio.windows import from_bounds
    path = cache / 'population-europe-01deg.npz'
    if path.exists():
        return dict(np.load(path))
    # Read just Europe from the cloud-optimized global raster. Sum native population counts explicitly,
    # avoiding population loss through an averaged image overview or latitude-area reweighting.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',
                      GDAL_HTTP_TIMEOUT='60', GDAL_HTTP_MAX_RETRY='2'):
        with rasterio.open(POPULATION_URL, OVERVIEW_LEVEL='NONE') as source:
            window = from_bounds(-12, 34, 37, 72, transform=source.transform).round_offsets().round_lengths()
            values = source.read(1, window=window)
            transform = source.window_transform(window)
    rows, cols = (s//12*12 for s in values.shape)
    values = np.where(np.isfinite(values[:rows, :cols]) & (values[:rows, :cols] > 0), values[:rows, :cols], 0)
    population = values.reshape(rows//12, 12, cols//12, 12).sum(axis=(1, 3), dtype=np.float64)
    latitude = transform.f + (np.arange(rows//12)+.5)*12*transform.e
    longitude = transform.c + (np.arange(cols//12)+.5)*12*transform.a
    result = {'latitude': latitude, 'longitude': longitude, 'population': population}
    np.savez_compressed(path, **result)
    print('European population raster read and aggregated to 0.1-degree cells', flush=True)
    return result


def build(zones, cache, destination, country_url):
    from shapely import contains_xy, make_valid
    from shapely.geometry import shape, mapping
    from shapely.ops import unary_union
    cache.mkdir(parents=True, exist_ok=True)
    countries_raw = download(country_url, cache / 'countries.geojson')
    countries = json.loads(countries_raw)['features']

    def country(name):
        return make_valid(unary_union([shape(f['geometry']) for f in countries if f['properties']['ADMIN'] == name]))

    uk = country('United Kingdom')
    parts = list(uk.geoms) if uk.geom_type == 'MultiPolygon' else [uk]
    northern_ireland = unary_union([p for p in parts if p.centroid.x < -5 and 53 < p.centroid.y < 55.5])
    if northern_ireland.is_empty:
        raise ValueError('Northern Ireland was not identified in the country geometry')
    fallbacks = {'BA': country('Bosnia and Herzegovina'), 'ME': country('Montenegro'),
                 'MK': country('North Macedonia'), 'IE_SEM': unary_union([country('Ireland'), northern_ireland]),
                 'GB': uk.difference(northern_ireland)}

    def geometry(zone):
        name = zone['zone']
        if name in fallbacks:
            return name, fallbacks[name], {'url': country_url, 'sha256': hashlib.sha256(countries_raw).hexdigest(),
                                         'rule': 'Country boundary; IE_SEM includes Northern Ireland, GB excludes it'}
        url = f'https://raw.githubusercontent.com/EnergieID/entsoe-py/{BOUNDARY_COMMIT}/entsoe/geo/geojson/{name}.geojson'
        raw = download(url, cache / 'zones' / f'{name}.geojson')
        obj = json.loads(raw)
        geom = unary_union([shape(f['geometry']) for f in obj['features']]) if obj['type'] == 'FeatureCollection' else shape(obj)
        return name, make_valid(geom), {'url': url, 'sha256': hashlib.sha256(raw).hexdigest()}

    with ThreadPoolExecutor(max_workers=5) as pool:
        geometries = list(pool.map(geometry, zones))
    grid = population_grid(cache)
    longitude, latitude = np.meshgrid(grid['longitude'], grid['latitude'])
    records = {}
    for name, geom, source in geometries:
        mask = contains_xy(geom, longitude, latitude)
        if mask.sum() < 2:
            raise ValueError(f'Insufficient geographic cells in {name}')
        points = quadrature(longitude[mask], latitude[mask], grid['population'][mask])
        for i, point in enumerate(points):
            point.update(zone=name, point_id=f'{name}-{i+1:02d}')
            if not contains_xy(geom, point['longitude'], point['latitude']):
                raise ValueError(f'Weather sample outside {name}')
        records[name] = {'source': source, 'grid_cells': int(mask.sum()),
                         'represented_population': float(grid['population'][mask].sum()), 'points': points,
                         'geometry': mapping(geom.simplify(.015, preserve_topology=True))}
        print(f'{name}: {len(points)} samples across {mask.sum()} land cells', flush=True)
    result = {'schema_version': 2, 'name': 'Bidding-zone weather with population and land-area weighting',
              'population_source': {'url': POPULATION_URL, 'epoch': 2020, 'license': 'CC-BY-4.0',
                                    'subset_sha256': hashlib.sha256((cache/'population-europe-01deg.npz').read_bytes()).hexdigest()},
              'method': 'Six medoids per zone, selected on a 0.1-degree grid with equal population/land-area clustering mass. Temperature uses population weights; local wind/solar proxies use land-area weights before calibration.',
              'limitations': 'Six-point quadrature approximates zone weather. Wind/solar weights are land area, not installed fleet capacity. Boundaries are fixed current reference zones; this is not exact PECD reconstruction.',
              'zones': records}
    result['fingerprint'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    publish_json(destination, result)
    print(f'Wrote {sum(len(r["points"]) for r in records.values())} weather samples for {len(records)} zones', flush=True)
    return result

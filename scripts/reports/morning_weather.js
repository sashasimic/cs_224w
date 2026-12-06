'use strict';
(() => {
  const result = JSON.parse(document.getElementById('experiment-data').textContent);
  const pick = id => document.getElementById(id);
  const number = value => value.toFixed(3);
  const signed = value => (value < 0 ? '−' : '+') + number(Math.abs(value));
  function node(tag, text) {
    const element = document.createElement(tag);
    if (text != null) element.textContent = text;
    return element;
  }
  function showTable(id, data) {
    const wrap = node('div');
    wrap.className = 'table-wrap';
    const table = node('table');
    const header = node('tr');
    for (const label of ['Scoring cohort', 'Baseline MAE', 'Morning weather MAE', 'Change (95% interval)']) {
      header.append(node('th', label));
    }
    const head = node('thead');
    head.append(header);
    table.append(head);
    const body = node('tbody');
    for (const [scope, label] of [['weather_zones', 'Six zones with morning weather'], ['all_zones', 'All 43 scored zones']]) {
      const delta = data.weather_minus_baseline[scope];
      const row = node('tr');
      const heading = node('th', label);
      heading.scope = 'row';
      row.append(heading, node('td', number(delta.mae_b)), node('td', number(delta.mae_a)),
                 node('td', signed(delta.delta) + ' (' + delta.ci95.map(signed).join(', ') + ')'));
      body.append(row);
    }
    table.append(body);
    wrap.append(table);
    const note = node('p', 'Historical test subset · ' + data.period.join(' to ') +
      ' · price MAE in EUR/MWh · ' + data.scores.baseline.weather_zones.zone_hours.toLocaleString() + ' matched zone-hours in the six weather zones and ' +
      data.scores.baseline.all_zones.zone_hours.toLocaleString() + ' across all 43 scored zones per seed · ' +
      (data.seeds.length > 1 ? 'mean of seeds ' + data.seeds.join(', ') : 'seed ' + data.seeds[0]) +
      '. The 95% intervals resample paired weeks of delivery days.');
    note.className = 'metric-note';
    pick(id).append(wrap, note);
  }
  showTable('weather-fresh', result.fresh_fit);
  pick('weather-fresh').append(node('p',
    'Both fits start from scratch and take ' + result.fresh_fit.epochs + ' epochs over the same full history through July 2026. The morning forecasts cover 61 of 3,865 training days in six zones.'));
  const masked = result.masked.weather_minus_baseline.weather_zones;
  pick('weather-mask').textContent = 'With the trained weights held fixed, masking the new weather channels raised six-zone test MAE from ' +
    number(masked.mae_a) + ' to ' + number(masked.mae_b) + ' EUR/MWh on the same 8,784 August–September zone-hours.';
  const zones = [...result.fresh_fit.weather_zones].sort((a, b) =>
    result.fresh_fit.weather_minus_baseline[a].delta - result.fresh_fit.weather_minus_baseline[b].delta);
  const widest = Math.max(...zones.map(zone => Math.abs(result.fresh_fit.weather_minus_baseline[zone].delta)));
  for (const zone of zones) {
    const delta = result.fresh_fit.weather_minus_baseline[zone].delta;
    const bar = node('div');
    bar.className = 'bar';
    const track = node('span');
    track.className = 'track';
    track.setAttribute('aria-hidden', 'true');
    const fill = node('span');
    fill.className = 'fill';
    fill.style.width = 100 * Math.abs(delta) / widest + '%';
    track.append(fill);
    bar.append(node('span', zone), node('strong', signed(delta)), track);
    pick('weather-by-zone').append(bar);
  }
  showTable('weather-update', result.recent_update);
  pick('weather-update').append(node('p',
    'The two update arms start from the same checkpoint within each seed and take four passes over June–July 2026. This experiment uses three seeds. The fresh-fit experiment uses one seed and its own full-history control.'));
})();

'use strict';
(() => {
  const element = id => document.getElementById(id);
  const audit = JSON.parse(element('experiment-data').textContent);
  const splitSelect = element('audit-split');
  const metricSelect = element('audit-metric');
  const monthSelect = element('audit-month');
  const splits = {val: 'Validation', test: 'Test'};
  const runs = {published: 'Sasha’s published replay', frozen: 'Audited frozen GAT', rolling: 'Audited monthly GAT'};
  const integer = new Intl.NumberFormat('en');
  const number = value => value.toFixed(2);
  const span = ([first, last]) => `${first} to ${last}`;
  const text = (tag, value) => {
    const node = document.createElement(tag);
    node.textContent = value;
    return node;
  };
  const priceError = () => `price ${metricSelect.value.toUpperCase()} in EUR/MWh`;

  for (const [split, label] of Object.entries(splits)) {
    const score = audit.runs.rolling[split];
    const card = document.createElement('article');
    card.append(text('h3', `${label} price MAE`), text('strong', number(score.mae)),
      text('small', `EUR/MWh · ${integer.format(score.n_hours)} observed zone-hours`),
      text('small', span(audit.periods[split])));
    element('audit-scorecards').append(card);
  }
  const testGain = audit.runs.frozen.test.mae - audit.runs.rolling.test.mae;
  element('audit-result').textContent = `Monthly updates reduced test price MAE by ${number(testGain)} EUR/MWh compared with the frozen checkpoint.`;
  const source = audit.provenance;
  element('audit-published-source').href = `https://github.com/sashasimic/cs_224w/blob/${source.published_commit}/results/${source.published_run}.json`;
  const protocol = audit.protocol;
  element('audit-fit').textContent = `The initial model used seed ${protocol.seed} and ${protocol.initial_epochs} fixed epochs on ${span(protocol.fit)}. Each monthly update uses ${protocol.update_epochs} epochs over the preceding ${protocol.window_days} days. Input scaling is fitted during the initial fit and frozen throughout evaluation.`;

  const weather = audit.weather;
  element('audit-weather-context').textContent = `The 00 UTC cycle covered every validation and test day. Three of the ${integer.format(weather.cycle_days_checked)} checked 00 UTC cycles missed the cutoff, all in training. Weather was masked for those delivery days (${weather.late_00z_delivery_days.join(', ')}).`;
  for (const [split, label] of Object.entries(splits)) {
    const record = weather.coverage[split];
    const row = document.createElement('tr');
    const heading = text('th', label);
    heading.scope = 'row';
    row.append(heading, text('td', `${record.gfs_06z} of ${record.days}`), text('td', String(record.gfs_00z_fallback)));
    element('audit-weather-coverage').append(row);
  }

  function drawBars(container, scores) {
    const metric = metricSelect.value;
    const max = Math.max(...Object.values(scores).map(value => value[metric]));
    container.replaceChildren();
    for (const [run, metrics] of Object.entries(scores)) {
      const row = document.createElement('div');
      row.className = 'bar';
      const value = text('span', number(metrics[metric]));
      value.className = 'bar-value';
      const track = document.createElement('span');
      track.className = 'track';
      track.setAttribute('aria-hidden', 'true');
      const fill = document.createElement('span');
      fill.className = 'fill';
      fill.style.width = `${max > 0 ? 100 * metrics[metric] / max : 0}%`;
      if (run !== 'rolling') fill.style.background = run === 'published' ? 'var(--muted)' : 'var(--accent)';
      track.append(fill);
      row.append(text('span', runs[run]), value, track);
      container.append(row);
    }
  }

  function showMonth() {
    const current = audit.months.find(record => record.month === monthSelect.value);
    element('audit-update').textContent = current.update_dates
      ? `The rolling update trained on ${span(current.update_dates)} before forecasting this month.`
      : 'Both runs forecast this month from the initial checkpoint.';
    element('audit-month-context').textContent = `${splits[current.split]} · ${span(current.dates)} · ${integer.format(current.hours)} observed zone-hours · ${priceError()}`;
    drawBars(element('audit-month-bars'), current.scores);
  }

  function showComparison() {
    const split = splitSelect.value;
    const scores = Object.fromEntries(Object.keys(runs).map(run => [run, audit.runs[run][split]]));
    element('audit-score-context').textContent = `${splits[split]} · ${span(audit.periods[split])} · ${integer.format(scores.rolling.n_hours)} observed zone-hours · ${priceError()}`;
    drawBars(element('audit-comparison-bars'), scores);
    showMonth();
  }

  function useSplit() {
    const split = splitSelect.value;
    const choices = audit.months.filter(record => record.split === split);
    monthSelect.replaceChildren(...choices.map(record => new Option(record.month, record.month)));
    showComparison();
  }
  splitSelect.addEventListener('change', useSplit);
  metricSelect.addEventListener('change', showComparison);
  monthSelect.addEventListener('change', showMonth);
  useSplit();
})();

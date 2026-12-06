'use strict';
(() => {
  const catalogue = JSON.parse(document.getElementById('experiment-data').textContent);
  const models = new Map(catalogue.models.map(model => [model.id, model]));
  const byId = id => document.getElementById(id);
  const left = byId('pair-left');
  const right = byId('pair-right');
  const examples = [
    ['Add constraint nodes', 'gat_interconnects_curves', 'gat_constraints_curves'],
    ['Connect physical neighbours', 'gat_self_curves', 'gat_interconnects_curves'],
    ['Add JAO summaries', 'gat_interconnects_curves', 'gat_jao_curves'],
    ['Add neighbour averages', 'xgb_zone', 'xgb_neighbours'],
    ['Add morning weather', 'weather_full_split_control', 'weather_full_split_weather'],
    ['Add forecast net load', 'weather_full_split_weather', 'weather_full_split_net_load']
  ];
  const name = model => model.name.replace(/^Local fit · /, '');
  const local = [...models.values()].filter(model => model.comparison_group === 'local_families');
  function node(tag, text, className) {
    const el = document.createElement(tag);
    if (text != null) el.textContent = text;
    if (className) el.className = className;
    return el;
  }
  function drawScores() {
    const split = byId('plot-split').value;
    const label = split === 'test' ? 'Test' : 'Validation';
    const bars = byId('score-bars');
    bars.replaceChildren();
    if (!local.length) {
      byId('plot-scope').textContent = 'Local family results are unavailable.';
      return;
    }
    const scores = local.filter(m => Number.isFinite(m.metrics[split]?.mae));
    const ceiling = Math.max(5, 5 * Math.ceil(Math.max(...scores.map(m => m.metrics[split].mae)) / 5));
    byId('plot-scope').textContent = label + ' · ' + local[0].periods[split].join(' to ') +
      ' · local static fits, seed 0 for learned models. Each row gives its scored zone-hours. Historical price rules require different lag coverage.';
    for (const family of new Set(scores.map(m => m.family))) {
      const group = node('div', null, 'bar-family');
      group.append(node('h3', family));
      for (const model of scores.filter(m => m.family === family).sort((a,b) => a.metrics[split].mae - b.metrics[split].mae)) {
        const metric = model.metrics[split];
        const row = node('button', null, 'score-bar');
        row.type = 'button';
        const label = node('span', name(model));
        label.append(node('small', metric.n_hours.toLocaleString('en-GB') + ' zone-hours'));
        const track = node('span', null, 'score-track');
        const fill = node('span');
        fill.style.width = (metric.mae * 100 / ceiling) + '%';
        track.append(fill);
        row.append(label, track, node('strong', metric.mae.toFixed(3)));
        row.addEventListener('click', () => {
          setPair(left.value, model.id);
          byId('architecture-pair').scrollIntoView();
          right.focus({preventScroll:true});
        });
        group.append(row);
      }
      bars.append(group);
    }
  }

  const scopes = {interconnects:'Physical neighbours + self', self:'Self only', full:'All zones'};
  function route(model, op) {
    return op.id.startsWith('attention-') ? scopes[model.graph] : null;
  }
  function fields(model, op) {
    const result = {Operation:op.title, Dimensions:op.shape, Normalization:op.normalization, Dropout:op.dropout};
    if (route(model, op)) result.Connections = route(model, op);
    // Both neural families use the same single-layer GRU. Their catalogue prose
    // describes the sigmoid/tanh gates and final-state aggregation differently.
    if (op.id !== 'history') {
      result.Aggregation = op.aggregation;
      result.Activation = op.activation;
      result.Formula = op.formula;
    }
    if (op.id === 'standardize') result['Day inputs'] = model.config.day_inputs;
    return result;
  }

  // Insert right-only stages immediately before the next shared operation.
  // The recorded families preserve relative order among shared operation IDs.
  function align(a, b) {
    const ids = a.operations.map(op => op.id);
    for (let i = b.operations.length - 1; i >= 0; i--) {
      const id = b.operations[i].id;
      if (!ids.includes(id)) {
        const next = b.operations[i + 1];
        ids.splice(next ? ids.indexOf(next.id) : ids.length, 0, id);
      }
    }
    return ids.map(id => {
      const before = a.operations.find(op => op.id === id);
      const after = b.operations.find(op => op.id === id);
      let status = before ? 'removed' : 'added';
      let changes = [];
      if (before && after) {
        const from = fields(a,before), to = fields(b,after);
        changes = [...new Set([...Object.keys(from), ...Object.keys(to)])].filter(k => from[k] !== to[k]);
        status = changes.length ? 'changed' : 'shared';
      }
      return {id,before,after,status,changes};
    });
  }
  function operationCard(model, op, changes) {
    const box = node('div', null, 'pair-stage');
    if (!op) {
      box.classList.add('absent');
      box.textContent = '—';
      box.setAttribute('aria-label','Operation absent');
      return box;
    }
    const link = node('a', op.title);
    const url = new URL(location.href);
    url.searchParams.set('from', left.value);
    url.searchParams.set('to', right.value);
    url.searchParams.set('model', model.id);
    url.searchParams.set('layer', op.id);
    url.hash = 'model-inspector';
    link.href = url.href;
    box.append(node('small', op.group), link, node('span', op.shape));
    if (route(model,op)) box.append(node('span', route(model,op)));
    if (op.group === 'Constraint branch') box.append(node('span', op.description));
    if (op.id === 'standardize' && changes.includes('Day inputs') && model.config.day_inputs?.endsWith('_jao')) {
      box.append(node('span', 'Six previous-day constraint summaries enter as zone features.'));
    }
    const extra = changes.filter(k => !['Operation','Dimensions','Connections'].includes(k));
    if (extra.length) {
      const detail = node('details');
      detail.append(node('summary', extra.join(' · ')));
      for (const k of extra) detail.append(node('p', k + ': ' + (fields(model,op)[k] ?? 'None')));
      box.append(detail);
    }
    return box;
  }
  function drawPair() {
    const a = models.get(left.value), b = models.get(right.value);
    const rows = align(a,b);
    const counts = {added:0,removed:0,changed:0,shared:0};
    for (const row of rows) counts[row.status]++;
    byId('pair-summary').textContent = Object.entries(counts).map(([state,n]) => n + ' ' + state).join(' · ') +
      '. Shared stages expand in place. Select an operation to inspect its implementation.';
    const flow = byId('pair-flow');
    flow.replaceChildren();
    const header = node('div',null,'pair-columns pair-heading');
    for (const model of [a,b]) {
      const title = node('strong',name(model));
      if (model.family === 'GATv2' || model.family === 'GRU–MLP') {
        if (Number.isFinite(model.parameters)) title.append(node('small',model.parameters.toLocaleString('en-GB') + ' trainable parameters'));
      }
      header.append(title);
    }
    flow.append(header);
    let shared = null;
    for (const row of rows) {
      const line = node('div',null,'pair-columns pair-line ' + row.status);
      const badge = {added:'+ Added',removed:'− Removed',changed:'Δ Changed',shared:'Shared'};
      line.dataset.status = row.status;
      if (row.status !== 'shared') line.append(node('strong',badge[row.status],'pair-state'));
      line.append(operationCard(a,row.before,row.changes),operationCard(b,row.after,row.changes));
      if (row.status === 'shared') {
        if (!shared) {
          shared = node('details',null,'shared-stages');
          shared.append(node('summary'));
          flow.append(shared);
        }
        shared.append(line);
        const first = shared.querySelector('a').textContent;
        const n = shared.children.length - 1;
        shared.firstChild.textContent = n === 1 ? 'Shared · ' + first : n + ' shared stages · ' + first + ' → ' + row.after.title;
      } else {
        shared = null;
        flow.append(line);
      }
    }
  }
  function setPair(a,b) {
    left.value = a;
    right.value = b;
    drawPair();
    const url = new URL(location.href);
    url.searchParams.set('from',a);
    url.searchParams.set('to',b);
    if (url.protocol !== 'file:') history.replaceState(null,'',url);
  }
  for (const model of models.values()) {
    for (const selector of [left,right]) selector.add(new Option(name(model),model.id));
  }
  const presets = [];
  for (const [label,from,to] of examples) {
    const a = models.get(from) || local.find(m => m.id.endsWith('_'+from));
    const b = models.get(to) || local.find(m => m.id.endsWith('_'+to));
    if (!a || !b) continue;
    presets.push([a.id,b.id]);
    const button = node('button',label);
    button.type = 'button';
    button.addEventListener('click',() => setPair(a.id,b.id));
    byId('pair-examples').append(button);
  }
  const params = new URLSearchParams(location.search);
  const defaults = presets[0] || [left.options[0].value,right.options[0].value];
  left.value = models.has(params.get('from')) ? params.get('from') : defaults[0];
  right.value = models.has(params.get('to')) ? params.get('to') : defaults[1];
  for (const selector of [left,right]) selector.addEventListener('change',() => setPair(left.value,right.value));
  byId('pair-swap').addEventListener('click',() => setPair(right.value,left.value));
  byId('plot-split').addEventListener('change',drawScores);
  drawScores();
  drawPair();
})();

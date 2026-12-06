/* Score labels and sample notes are shared by the review and the live forecast tab. */
const MetricContext = (() => {
  const definitions = {
    mae: {label:'Overall price MAE', unit:'EUR/MWh', description:'Mean absolute error of the recovered hourly electricity price.'},
    core_mae: {label:'CORE price MAE', unit:'EUR/MWh', description:'Mean absolute hourly price error restricted to the 12 CORE zones.'},
    core_spread_mae: {label:'CORE border-spread MAE', unit:'EUR/MWh', description:'Mean absolute error of the price difference across each connected CORE border, requiring valid prices at both ends.'},
    rmse: {label:'Price RMSE', unit:'EUR/MWh', description:'Square root of the mean squared hourly price error.'},
  };
  function seedText(seeds) { return seeds.length===1 ? `Seed ${seeds[0]}` : `Arithmetic mean of individual model errors for seeds ${seeds.join(', ')}; predictions are not ensembled`; }
  function describe(cohorts, key, {metric='mae', seeds=[0,1,2], block='all'}={}) {
    const parent=cohorts[key],sample=block==='all'?parent:parent.blocks[block],definition=definitions[metric];
    const split=parent.split==='validation'?'Validation':'Test';
    const scope=block==='all'?(key==='after_update'?'post-update subset':'full scoring cohort'):`selected two-month block ${block}`;
    const count=sample.metrics[metric];
    const coverage=metric==='core_spread_mae'?`${count.border_pairs} connected CORE borders`:
      metric==='core_mae'?`${parent.core_zones.length} CORE zones`:`${sample.observed_zones} scored zones (${parent.graph_zones} graph nodes)`;
    return `${split} · ${scope} · delivery dates ${sample.period[0]} to ${sample.period[1]}, inclusive (Europe/Brussels). ${definition.label}, ${definition.unit}: ${count.count.toLocaleString('en-GB')} ${count.sample_unit} per seed across ${coverage}. ${seedText(seeds)}. Errors are pooled over the selected valid hours; blocks and countries are not equally weighted.`;
  }
  function append(container, text, id) {
    const note=document.createElement('p');note.className='metric-note';note.id=id;
    const label=document.createElement('strong');label.textContent='Scoring data: ';
    note.append(label,document.createTextNode(text));container.append(note);
    for(const table of container.querySelectorAll('table'))table.setAttribute('aria-describedby',id);
    return note;
  }
  return {definitions,describe,append,seedText};
})();

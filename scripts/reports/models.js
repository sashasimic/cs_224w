'use strict';
(() => {
  const catalogue=JSON.parse(document.getElementById('experiment-data').textContent);
  const $=id=>document.getElementById(id),models=new Map(catalogue.models.map(m=>[m.id,m]));
  const evidence={local_run:'Local trained run',saved_run:'Saved result',presentation:'Presentation only',figure_export:'Figure export'};
  let current,operation;
  function element(tag,text,className) {const n=document.createElement(tag);if(text!=null)n.textContent=text;if(className)n.className=className;return n;}
  function value(model,score) {return Number.isFinite(score)?score.toFixed(['saved_run','local_run'].includes(model.evidence)?3:2):'—';}
  function scope(model) {return ({interconnects:'Physical neighbours + self',full:'All 45 zones',self:'Self-loop only',none:'No graph layer'})[model.graph]||model.graph;}
  function seed(model) {return model.seed==null?(model.family==='Naïve'?'Deterministic rule':'Training seed not retained in this source'):`One model, seed ${model.seed}; no seed or ensemble averaging`;}
  function count(metric) {return Number.isFinite(metric?.n_hours)?metric.n_hours.toLocaleString('en-GB')+' observed zone-hours':'exact sample count not retained in the source';}
  function describeScores(model) {
    const measure=$('model-metric').value,unit='EUR/MWh',name=measure.toUpperCase();
    return ['val','test'].map(split=>{
      const m=model.metrics[split],label=split==='val'?'Validation':'Test';
      return `${label}: ${model.periods[split].join(' to ')} delivery dates (Europe/Brussels); `+(m&&Number.isFinite(m[measure])?`price ${name}, ${unit}, on ${count(m)}.`:`price ${name} was not retained for this variant.`);
    }).join(' ')+` ${seed(model)}. Errors pool valid priced zone-hours, rather than equally weighting countries. ${evidence[model.evidence]}. ${model.evidence_note} ${model.timing_note}`;
  }
  function renderCards() {
    const metric=$('model-metric').value;
    $('model-scorecards').replaceChildren();
    for(const [key,label] of [['val','Validation'],['test','Test']]) {
      const card=element('article'),m=current.metrics[key];card.append(element('h3',`${label} price ${metric.toUpperCase()} · EUR/MWh`),element('strong',value(current,m?.[metric])),element('small',current.periods[key].join(' to ')),element('small',m&&Number.isFinite(m[metric])?count(m):'Metric unavailable in retained source'));
      $('model-scorecards').append(card);
    }
    $('model-score-context').textContent='Scoring data: '+describeScores(current);
  }
  function renderModel() {
    current=models.get(ModelSelection.current)||models.get(catalogue.default_model);
    $('model-summary').replaceChildren();
    const badges=element('div',null,'model-badges');
    for(const text of [current.family,scope(current),evidence[current.evidence],current.live?'Daily live model':current.evidence==='local_run'?'Local fitted model':'Historical model'])badges.append(element('span',text,'model-badge'+(current.live&&text==='Daily live model'?' live':'')));
    $('model-summary').append(element('h2',current.name),badges,element('p',current.update),element('p',`Trainable parameters: ${current.parameters==null?'not retained / not applicable':current.parameters.toLocaleString('en-GB')}. ${current.parameter_basis}.`,'meta'));
    const edges=current.family==='GATv2'?`45 zone nodes; ${current.graph==='full'?1980:current.graph==='self'?0:174} directed non-self links + 45 self-loops. `:'';
    $('model-architecture-summary').textContent=`${edges}${current.operations.length} inspectable operations · ${current.dimensions.layers||0} graph-convolution layers · normalization: ${current.normalization} · dropout: ${current.dropout}. Click an operation for its aggregation, dimensions and exact placement in the computation.`;
    $('model-inputs').replaceChildren();
    const tiles=current.family==='GATv2'||current.family==='GRU–MLP'?[['History',`168 hourly steps × ${current.dimensions.history} channels`],['Day inputs',`${current.dimensions.day} channels per delivery slot`],['Position',current.dimensions.position?`${current.dimensions.position} graph eigenvectors`:'No positional encoding']]:[['Representation',current.family==='Naïve'?'Historical price rule':'Engineered tabular features'],['Estimator',current.family==='LEAR'?'Per zone and target hour':current.family==='XGBoost'?'One tree ensemble per zone':'No learned weights'],['Graph role',current.config.neighbours?'Neighbour averages as features':'No graph convolution']];
    for(const [title,description] of tiles){const tile=element('div');tile.append(element('strong',title),element('span',description));$('model-inputs').append(tile);}
    $('model-cohort').value=current.comparison_group;
    if($('model-family').value!=='all'&&$('model-family').value!==current.family)$('model-family').value='all';
    const requested=new URLSearchParams(location.search).get('layer');
    operation=current.operations.find(o=>o.id===requested)||current.operations.find(o=>o.id==='attention-1')||current.operations.find(o=>o.id==='trees'||o.id==='lasso'||o.id==='rule')||current.operations[0];
    renderFlow();selectOperation(operation.id);renderCards();renderComparison();renderMessages();fillSources();
    $('model-fitted-structure').hidden=!current.actual_structure;$('model-fitted-code').textContent=current.actual_structure?.repr||JSON.stringify(current.actual_structure,null,2)||'';
    $('model-provenance').textContent=catalogue.local_training?'This browser now shows completed local family runs and the separately labelled deployed checkpoint. Architecture descriptions use the actual training configurations, source snapshots, parameter counts and recorded fitted structures. Earlier slide-only results remain in the downloadable catalogue archive.':`The supplied ${catalogue.presentation.name} contains the model comparison on slide ${catalogue.presentation.model_slide} and the GAT architecture on slide ${catalogue.presentation.architecture_slide}. This catalogue contains ${catalogue.models.length} variants, including the separately labelled daily-service checkpoint. Saved metrics come from result JSONs, rounded baselines from the figure CSV, and explicitly marked presentation-only values from slide 11. Source hashes are included in the download.`;
  }
  function renderFlow() {
    $('model-flow').replaceChildren();
    const groups=[...new Set(current.operations.map(o=>o.group))];
    for(const group of groups) {
      const detail=element('details');detail.dataset.group=group;detail.open=$('model-expand').checked||operation.group===group;
      const operations=current.operations.filter(o=>o.group===group);
      detail.append(element('summary',`${group} · ${operations.length} operations`));
      for(const item of operations) {
        const button=element('button',null,'operation'+(item.id.startsWith('attention-')?' attention':''));button.type='button';button.dataset.operation=item.id;
        button.setAttribute('aria-pressed',String(item.id===operation.id));button.append(element('strong',item.title),element('small',item.shape));
        button.addEventListener('click',()=>{selectOperation(item.id);if(innerWidth<640)$('model-inspector').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth',block:'start'});});detail.append(button);
      }
      $('model-flow').append(detail);
    }
  }
  function selectOperation(id) {
    operation=current.operations.find(o=>o.id===id)||current.operations[0];
    const index=current.operations.indexOf(operation);
    $('operation-position').textContent=`${operation.group} · operation ${index+1} of ${current.operations.length}`;
    $('operation-title').textContent=operation.title;$('operation-shape').textContent=operation.shape;$('operation-description').textContent=operation.description;
    $('operation-properties').replaceChildren();
    for(const [label,key] of [['Aggregation','aggregation'],['Normalization','normalization'],['Dropout','dropout'],['Activation','activation']])$('operation-properties').append(element('dt',label),element('dd',operation[key]));
    $('operation-formula').hidden=!operation.formula;$('operation-formula').textContent=operation.formula||'';
    $('operation-previous').disabled=index===0;$('operation-next').disabled=index===current.operations.length-1;
    for(const button of $('model-flow').querySelectorAll('[data-operation]')) {
      const selected=button.dataset.operation===operation.id;button.setAttribute('aria-pressed',String(selected));
      if(selected)button.closest('details').open=true;
    }
    $('operation-source').replaceChildren();
    if(operation.source) {
      const source=element('a',`Source: ${operation.source}`);source.href='#model-source-code';
      source.addEventListener('click',event=>{event.preventDefault();const [path,line]=operation.source.split(':');const detail=$('model-source-code').closest('details');detail.open=true;
        if(current.code?.[path]||catalogue.code[path]){$('model-source-file').value=path;renderSource(Number(line));}else $('model-source-note').textContent='This source is identified in the catalogue provenance.';
        detail.scrollIntoView({behavior:'smooth',block:'start'});});$('operation-source').append(source);
    }
    const url=new URL(location.href);url.searchParams.set('model',current.id);url.searchParams.set('layer',operation.id);
    if(location.protocol!=='file:')history.replaceState(null,'',url.pathname+url.search+url.hash);
    $('model-share').value=url.href;
  }
  function fillSources() {
    const paths=[...new Set([current.config_file,...current.operations.map(o=>o.source?.split(':')[0])].filter(p=>p&&(current.code?.[p]||catalogue.code[p])))];
    $('model-source-file').replaceChildren();
    for(const path of paths)$('model-source-file').append(new Option(path,path));
    if(paths.length)renderSource();else{$('model-source-code').textContent='';$('model-source-note').textContent='Executable source was not retained for this exported rule. Its recorded evidence and formula are shown above.';}
  }
  function renderSource(around) {
    const path=$('model-source-file').value,raw=current.code?.[path]||catalogue.code[path]||'',lines=raw.split('\n');
    const start=around?Math.max(0,around-5):0,end=around?Math.min(lines.length,around+33):lines.length;
    $('model-source-code').textContent=lines.slice(start,end).map((line,i)=>String(start+i+1).padStart(4,' ')+'  '+line).join('\n');
    $('model-source-note').textContent=`${path} · lines ${start+1}–${end} · SHA-256 ${current.source_hashes?.[path]||catalogue.sources[path]}. Source and configuration are captured from the named run. Local reruns use static fits.`;
  }
  function svg(tag,attrs) {const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);return n;}
  function renderMessages() {
    const isGAT=current.family==='GATv2',isNeighbours=current.family==='XGBoost'&&current.config.neighbours;
    $('model-message-panel').hidden=!(isGAT||isNeighbours);if(!isGAT&&!isNeighbours)return;
    const target=$('model-zone').value||'DE_LU',zones=catalogue.topology.zones,zoneIndex=zones.indexOf(target);
    let contributors=isGAT&&current.graph==='full'?[...zones]:isGAT&&current.graph==='self'?[target]:catalogue.topology.edges[0].flatMap((source,k)=>catalogue.topology.edges[1][k]===zoneIndex?[zones[source]]:[]);
    if(isGAT&&!contributors.includes(target))contributors.push(target);
    contributors=[...new Set(contributors)];
    const sources=contributors.filter(z=>z!==target),shown=sources.slice(0,10),graph=$('model-message-graph'),width=Math.max(280,graph.clientWidth||640),center=width/2,radius=Math.min(125,(width-100)/2);
    graph.setAttribute('viewBox',`0 0 ${width} 340`);graph.replaceChildren();
    const defs=svg('defs',{}),marker=svg('marker',{id:'message-arrow',viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:5,markerHeight:5,orient:'auto'});marker.append(svg('path',{d:'M0 0 L10 5 L0 10Z',fill:'#8ed7c1'}));defs.append(marker);graph.append(defs);
    function drawNode(label,x,y,central=false) {
      const w=Math.max(44,label.length*8+12),rect=svg('rect',{x:x-w/2,y:y-17,width:w,height:34,rx:8,fill:central?'#276755':'#243440',stroke:central?'#8ed7c1':'#657988','stroke-width':1.4});
      const text=svg('text',{x,y:y+5,'text-anchor':'middle'});text.textContent=label;graph.append(rect,text);
    }
    shown.forEach((z,i)=>{const angle=2*Math.PI*i/Math.max(1,shown.length)-Math.PI/2,x=center+radius*Math.cos(angle),y=170+radius*Math.sin(angle);
      graph.append(svg('line',{x1:x,y1:y,x2:center+(x-center)*.17,y2:170+(y-170)*.17,stroke:'#8ed7c1','stroke-width':1.6,'marker-end':'url(#message-arrow)'}));drawNode(z,x,y);});
    if(contributors.includes(target))graph.append(svg('path',{d:`M${center-17} 150 C${center-64} 100,${center+64} 100,${center+17} 150`,fill:'none',stroke:'#ffb17d','stroke-width':2,'marker-end':'url(#message-arrow)'}));
    drawNode(target,center,170,true);
    $('model-message-title').textContent=isGAT?'Sources in one GATv2 convolution':'Neighbours used as tabular features';
    $('model-message-caption').textContent=`${target} receives from ${contributors.length} ${isGAT?'source zones including its self-loop':'physical neighbours, with own features kept separately'}. ${shown.length<sources.length?`Showing ${shown.length} of ${sources.length} non-self sources; the full list is below. `:''}`+(isGAT?'Each head softmax-normalizes scores over these source zones, sums projected values and concatenates heads. Lines show permitted connections, not learned attention weights.':'Each numeric column gets its own NaN-aware arithmetic neighbour mean. This is a fixed feature aggregation, not a learned graph-convolution layer.');
    $('model-contributors').textContent=contributors.sort().join(', ');
  }
  function renderComparison() {
    const cohort=$('model-cohort').value,family=$('model-family').value,metric=$('model-metric').value,query=$('model-search').value.trim().toLocaleLowerCase();
    const rows=catalogue.models.filter(m=>m.comparison_group===cohort&&(family==='all'||m.family===family)&&(!query||(m.name+' '+m.family+' '+m.evidence).toLowerCase().includes(query)));
    rows.sort((a,b)=>(a.metrics.test?.[metric]??Infinity)-(b.metrics.test?.[metric]??Infinity)||a.name.localeCompare(b.name));
    $('model-val-heading').textContent=`Validation price ${metric.toUpperCase()} · EUR/MWh`;$('model-test-heading').textContent=`Test price ${metric.toUpperCase()} · EUR/MWh`;
    $('model-comparison-context').textContent='Scoring data: '+catalogue.comparison_groups[cohort].note+' Per-row sample counts are shown where retained. Select a row for its full scoring context and architecture.';
    $('model-table-status').textContent=`${rows.length} variants in this view. ${rows.some(m=>m.id===current.id)?'Selected variant is highlighted.':'The selected model remains open in the architecture browser above.'}`;
    $('model-comparison-rows').replaceChildren();
    for(const model of rows) {
      const row=element('tr');row.setAttribute('aria-current',String(model.id===current.id));
      const first=element('th');first.scope='row';const button=element('button',model.name);button.type='button';button.addEventListener('click',()=>{ModelSelection.set(model.id);$('model-summary').scrollIntoView({behavior:'smooth',block:'start'});});first.append(button);row.append(first);
      for(const split of ['val','test']) {
        const m=model.metrics[split],cell=element('td',value(model,m?.[metric]));cell.append(element('span',m&&Number.isFinite(m[metric])?(m.n_hours?m.n_hours.toLocaleString('en-GB')+' hours':'count not exported'):'not retained','row-period'));row.append(cell);
      }
      row.append(element('td',evidence[model.evidence]));$('model-comparison-rows').append(row);
    }
  }
  if(catalogue.local_training) {
    $('model-training').hidden=false;
    async function trainingStatus() {
      try {
        const response=await fetch(catalogue.local_training.status_url,{cache:'no-store'});if(!response.ok)return;
        const status=await response.json(),jobs=status.jobs;
        $('model-training-summary').textContent=`${jobs.filter(j=>j.status==='complete').length}/${jobs.length} jobs complete. ${status.protocol}`;
        $('model-training-jobs').replaceChildren();
        for(const job of jobs)$('model-training-jobs').append(element('li',`${job.label}: ${job.status}`));
      }catch{}
    }
    trainingStatus();setInterval(trainingStatus,30000);
  }
  for(const [key,cohort] of Object.entries(catalogue.comparison_groups))$('model-cohort').append(new Option(cohort.label,key));
  for(const family of [...new Set(catalogue.models.map(m=>m.family))])$('model-family').append(new Option(family,family));
  for(const zone of catalogue.topology.zones)$('model-zone').append(new Option(zone,zone));$('model-zone').value='DE_LU';
  for(const id of ['model-cohort','model-family'])$(id).addEventListener('change',renderComparison);
  $('model-search').addEventListener('input',renderComparison);
  $('model-metric').addEventListener('change',()=>{renderCards();renderComparison();});
  $('model-expand').addEventListener('change',()=>{for(const detail of $('model-flow').querySelectorAll('details'))detail.open=$('model-expand').checked||detail.dataset.group===operation.group;});
  $('model-zone').addEventListener('change',renderMessages);$('model-source-file').addEventListener('change',()=>renderSource());
  for(const [id,delta] of [['operation-previous',-1],['operation-next',1]])$(id).addEventListener('click',()=>selectOperation(current.operations[current.operations.indexOf(operation)+delta].id));
  $('model-download').addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(current,null,2)],{type:'application/json'})),a=element('a');a.href=url;a.download=current.id+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  $('model-share').addEventListener('focus',event=>event.target.select());
  window.addEventListener('resize',()=>{if(current)renderMessages();});window.addEventListener('model-selection',renderModel);
  $('global-model').addEventListener('change', () => $('model-summary').scrollIntoView());
  renderModel();
})();

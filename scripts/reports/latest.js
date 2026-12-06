'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const fmt = v => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toFixed(2);
  const percent = v => `${Math.round(100*v)}%`;
  const time = v => new Date(v).toLocaleString('en-GB', {timeZone:'Europe/Zurich',day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit',timeZoneName:'short'});
  const local = v => new Date(v).toLocaleTimeString('en-GB', {timeZone:'Europe/Brussels',hour:'2-digit',minute:'2-digit',timeZoneName:'shortOffset'});
  const utc = v => new Date(v).toISOString().slice(11,16);
  let payload, day, zone, hover = -1;
  const canvas = $('live-chart');
  function current() { return day?.zones[zone]; }
  function city() { return day?.comparison?.zones[zone] || day?.hours.map(() => null) || []; }
  function actual() { return day?.outcomes?.zones[zone] || day?.hours.map(() => null) || []; }
  function inspect(i) {
    if (!day || i < 0) return;
    hover = i;
    $('live-inspect').textContent = `${local(day.hours[i])} (${utc(day.hours[i])} UTC) · GAT ${fmt(current().gat[i])} · last week ${fmt(current().weekly[i])} · auction ${fmt(actual()[i])}${day.comparison?' · city preview '+fmt(city()[i]):''} EUR/MWh`;
    draw();
  }
  function draw() {
    const ctx = canvas.getContext('2d');
    const w = canvas.clientWidth, h = 330, dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w*dpr); canvas.height = h*dpr; ctx.scale(dpr,dpr);
    if (!day) return;
    const series = [current().gat, current().weekly, actual(), city()];
    const values = series.flat().filter(v => v != null && Number.isFinite(v));
    if (!values.length) { ctx.fillStyle='#adb9c5';ctx.font='16px system-ui';ctx.fillText('No usable price series for this market',15,80);return; }
    const pad = {l:54,r:16,t:26,b:38}, plotW=w-pad.l-pad.r, plotH=h-pad.t-pad.b;
    const low = Math.min(...values), high = Math.max(...values), margin=Math.max(5,(high-low)*.12);
    const a=low-margin, b=high+margin;
    const x=i=>pad.l+i*plotW/Math.max(1,day.hours.length-1), y=v=>pad.t+(b-v)/(b-a)*plotH;
    ctx.font='14px system-ui'; ctx.fillStyle='#adb9c5';ctx.fillText('EUR/MWh',pad.l,15);
    for(let i=0;i<5;i++) { const v=a+(b-a)*i/4;ctx.strokeStyle='#35414c';ctx.beginPath();ctx.moveTo(pad.l,y(v));ctx.lineTo(w-pad.r,y(v));ctx.stroke();ctx.textAlign='right';ctx.fillText(v.toFixed(0),pad.l-9,y(v)+5); }
    const ticks = w<500 ? [0,Math.floor((day.hours.length-1)/2),day.hours.length-1] : [0,6,12,18,day.hours.length-1];
    ctx.textAlign='center';ticks.forEach(i=>ctx.fillText(local(day.hours[i]).split(' ')[0],x(i),h-12));
    series.forEach((values,k)=> {ctx.strokeStyle=['#8ed7c1','#8ebdff','#ffb17d','#c0a3e8'][k];ctx.lineWidth=k===0?2.8:2;ctx.setLineDash(k===1?[5,5]:k===3?[3,5]:[]);ctx.beginPath();let active=false;values.forEach((v,i)=>{if(v==null){active=false;return;}if(active)ctx.lineTo(x(i),y(v));else ctx.moveTo(x(i),y(v));active=true;});ctx.stroke();});
    ctx.setLineDash([]);
    if (hover>=0) {ctx.strokeStyle='#adb9c5';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(hover),pad.t);ctx.lineTo(x(hover),h-pad.b);ctx.stroke();}
  }
  function textCell(row, value) { const td=document.createElement('td');td.textContent=value;row.append(td); }
  function render() {
    if (!day) return;
    const row=current(), outcome=actual(), vals=row.gat.filter(v=>v!=null);
    const label = {preview:'Late preview',candidate:'Morning candidate',frozen:'Frozen before auction'}[day.status] || day.status;
    const stale = Date.now()-new Date(day.input_received_at)>32*3600*1000;
    const forecastStatus = payload.status?.operations?.tick || payload.status;
    const failed = forecastStatus && !forecastStatus.ok;
    $('live-status').textContent = `${stale?'STALE · ':''}${failed?'Latest update failed; showing the previous successful forecast. ':''}${label} · ${day.delivery_day} · ${day.forecast_markets} markets. ` +
      (day.status==='preview'?'Inputs were captured after the 10:00 UTC cutoff. This curve is excluded from prospective scores.':day.status==='candidate'?'This prediction can update until the 10:00 UTC cutoff.':'This forecast is fixed; published auction prices are added separately.');
    $('live-timing').textContent = `Inputs received ${time(day.input_received_at)} · forecast generated ${time(day.generated_at)} · cutoff ${time(day.cutoff)}. Page checks for updates every minute.`;
    $('live-stats').replaceChildren();
    [['Daily mean',vals.length?fmt(vals.reduce((a,b)=>a+b,0)/vals.length):'—'],['Low / high',vals.length?`${fmt(Math.min(...vals))} / ${fmt(Math.max(...vals))}`:'—'],['Matched auction hours',`${outcome.filter((v,i)=>v!=null&&row.gat[i]!=null).length} / ${day.hours.length}`]].forEach(([label,value])=>{const div=document.createElement('div'),s=document.createElement('span'),v=document.createElement('strong');s.textContent=label;v.textContent=value;div.append(s,v);$('live-stats').append(div);});
    const q=row.coverage;
    $('live-coverage').textContent = `${!row.supported?row.reason+'. ':''}Non-missing coverage for ${zone}: recent auction prices ${percent(q.recent_price)}, weekly reference ${percent(q.weekly_price)}, delivery-day load forecast ${percent(q.load_forecast)}, recent weather ${percent(q.weather)}, complete physical imports ${percent(q.physical_imports)}. Missing inputs use saved training means.`;
    $('live-weather').textContent = day.weather?.note || 'This saved forecast uses the earlier representative city-point weather adapter.';
    $('live-city-legend').hidden = !day.comparison;
    $('live-city-column').hidden = !day.comparison;
    renderGeography();
    renderValidation();
    $('live-model').textContent = `${day.model.name}. Training through ${day.model.training_through}. Daily updates run inference with fixed weights and training scalers. Model SHA-256: ${day.model.sha256}.`;
    $('live-schedule').textContent = payload.schedule;
    const matched=outcome.map((v,i)=>v!=null&&row.gat[i]!=null&&row.weekly[i]!=null?i:-1).filter(i=>i>=0);
    $('live-scores').textContent = matched.length ? `${day.status==='frozen'?'Prospective':'Exploratory; excluded from prospective totals'} price MAE on ${matched.length} matched hours: GAT ${fmt(matched.reduce((s,i)=>s+Math.abs(row.gat[i]-outcome[i]),0)/matched.length)}, weekly ${fmt(matched.reduce((s,i)=>s+Math.abs(row.weekly[i]-outcome[i]),0)/matched.length)} EUR/MWh.` : 'Auction outcomes have not yet been published for matched forecast hours.';
    $('live-score-context').textContent=`Scoring data: ${day.status==='frozen'?'Prospective daily forecast':'Exploratory '+day.status+'; excluded from prospective totals'} — ${zone}, delivery date ${day.delivery_day} (Europe/Brussels). ${matched.length} hours with both GAT and weekly predictions and a published ENTSO-E auction price. Price MAE is the mean absolute error over these same hours in EUR/MWh, for one seed-0 checkpoint; no averaging across seeds or markets. This is separate from the historical validation/test cohorts.`;
    $('live-hours').replaceChildren();day.hours.forEach((v,i)=>{const tr=document.createElement('tr');const values=[local(v),utc(v),fmt(row.gat[i]),fmt(row.weekly[i]),fmt(outcome[i])];if(day.comparison)values.push(fmt(city()[i]));values.forEach(s=>textCell(tr,s));$('live-hours').append(tr);});
    hover=-1;$('live-inspect').textContent='Hover over the chart or use the arrow keys to inspect an hour.';draw();
    const params=new URLSearchParams(location.search);params.set('day',day.delivery_day);params.set('zone',zone);history.replaceState(null,'',location.pathname+'?'+params);
  }
  function svgElement(tag,attrs) {
    const node=document.createElementNS('http://www.w3.org/2000/svg',tag);
    Object.entries(attrs).forEach(([key,value])=>node.setAttribute(key,value));return node;
  }
  function renderGeography() {
    const geography=payload.weather_geography;
    const available=day.weather?.geography_fingerprint===geography?.fingerprint && geography?.zones[zone];
    $('live-geography').hidden=!available;if(!available)return;
    const record=geography.zones[zone], geometry=record.geometry;
    const svg=$('live-weather-map'),width=Math.max(200,svg.clientWidth||640);
    svg.setAttribute('viewBox',`0 0 ${width} 300`);
    svg.setAttribute('aria-label',`Weather sampling locations inside bidding zone ${zone}`);
    const polygons=geometry.type==='Polygon'?[geometry.coordinates]:geometry.coordinates;
    const coords=polygons.flat(2), xs=coords.map(p=>p[0]),ys=coords.map(p=>p[1]);
    const lon0=Math.min(...xs),lon1=Math.max(...xs),lat0=Math.min(...ys),lat1=Math.max(...ys);
    const aspect=Math.cos((lat0+lat1)*Math.PI/360),scale=Math.min((width-50)/((lon1-lon0)*aspect),250/(lat1-lat0));
    const x=v=>width/2+(v-(lon0+lon1)/2)*aspect*scale, y=v=>150-(v-(lat0+lat1)/2)*scale;
    svg.replaceChildren();
    const d=polygons.map(poly=>poly.map(ring=>ring.map((p,i)=>`${i?'L':'M'}${x(p[0]).toFixed(2)},${y(p[1]).toFixed(2)}`).join(' ')+'Z').join(' ')).join(' ');
    svg.append(svgElement('path',{d,fill:'#293d4a',stroke:'#8b9baa','stroke-width':1,'fill-rule':'evenodd'}));
    $('live-weather-points').replaceChildren();
    record.points.forEach((p,i)=>{
      const marker=svgElement('circle',{cx:x(p.longitude),cy:y(p.latitude),r:4+13*Math.sqrt(p.population_weight),fill:'#8ed7c1','fill-opacity':.7,stroke:'#111519','stroke-width':1});
      const title=svgElement('title',{});title.textContent=`${p.point_id}: ${p.latitude.toFixed(3)}, ${p.longitude.toFixed(3)}; population ${percent(p.population_weight)}, area ${percent(p.area_weight)}`;marker.append(title);svg.append(marker);
      const label=svgElement('text',{x:x(p.longitude)+12,y:y(p.latitude)-9});label.textContent=String(i+1);svg.append(label);
      const row=document.createElement('tr');[String(i+1),`${p.latitude.toFixed(3)} / ${p.longitude.toFixed(3)}`,percent(p.population_weight),percent(p.area_weight)].forEach(v=>textCell(row,v));$('live-weather-points').append(row);
    });
    $('live-weather-map-caption').textContent=`${zone}: six samples inside the zone. Larger circles carry more population weight for temperature. Wind and solar proxies use separate land-area weights; these are not installed-fleet weights. Population: GHSL 2020, summarized on a 0.1° grid. Boundaries: entsoe-py / Natural Earth.`;
  }
  function renderValidation() {
    const check=payload.weather_validation;
    const valid=check && check.geography_fingerprint===day.weather?.geography_fingerprint;
    $('live-weather-validation').hidden=!valid;if(!valid)return;
    const byZone=check.by_zone[zone];
    $('live-weather-validation-note').textContent=`${zone} · Test-period subset, delivery dates ${check.period[0]} to ${check.period[1]} (Europe/Brussels). Overall price MAE across ${check.price.zone_weighted.hours.toLocaleString('en-GB')} matched zone-hours: zone ${fmt(check.price.zone_weighted.mae)}, matched city ${fmt(check.price.city_matched.mae)}, original weather ${fmt(check.price.training_weather_reference.mae)} EUR/MWh. One fixed seed-0 GAT checkpoint, trained through 2026-07-31; no seed or ensemble averaging. Same price targets. City (matched) and zone recipes share calibration dates and methods. This is an exploratory retrospective test-subset check, not validation; archived weather does not establish historical issue-time availability.`;
    const priceCount=byZone?.price.zone_weighted?.hours||0,weatherScores=byZone?.weather.zone_weighted;
    $('live-weather-score-context').textContent=`Scoring data: table rows use ${zone} only, with ${priceCount.toLocaleString('en-GB')} matched auction zone-hours for price MAE (EUR/MWh). The overall price line above pools ${check.price.zone_weighted.hours.toLocaleString('en-GB')} zone-hours across all scored markets, without equal-country weighting. Weather columns use valid weather hours from 2026-08-01 00:00 UTC to 2026-10-01 00:00 UTC, exclusive: temperature RMSE ${weatherScores?.temp_pw.hours.toLocaleString('en-GB')||0} hours (°C); wind CF MAE ${weatherScores?.wind_cf.hours.toLocaleString('en-GB')||0} hours and solar CF MAE ${weatherScores?.solar_cf.hours.toLocaleString('en-GB')||0} hours (dimensionless 0–1). Weather errors compare the adapted inputs with the prepared PECD reference, not auction prices. Calibration uses four seasonal fortnights in 2025. These are different targets and denominators.`;
    $('live-weather-validation-rows').replaceChildren();
    [['training_weather_reference','Original training weather'],['city_legacy','Earlier city adapter'],['city_matched','City, matched calibration'],['zone_weighted','Bidding-zone samples']].forEach(([key,label])=>{
      const row=document.createElement('tr'),scores=byZone?.weather[key];
      [label,fmt(byZone?.price[key]?.mae),fmt(scores?.temp_pw?.rmse),fmt(scores?.wind_cf?.mae),fmt(scores?.solar_cf?.mae)].forEach(v=>textCell(row,v));
      $('live-weather-validation-rows').append(row);
    });
  }
  function selectDay() {
    day=payload.days.find(d=>d.delivery_day===$('live-day').value);
    const prior=$('live-zone').value || new URLSearchParams(location.search).get('zone') || 'FR';
    $('live-zone').replaceChildren();Object.keys(day.zones).sort().forEach(z=>{const opt=new Option(z+(day.zones[z].supported?'':' · context / unavailable'),z);$('live-zone').append(opt);});
    zone=day.zones[prior]?prior:'FR';$('live-zone').value=zone;render();
  }
  async function load() {
    $('live-refresh').disabled=true;
    try {
      const response=await fetch('latest-data.json',{cache:'no-store'});
      if(!response.ok) throw new Error('No live snapshot');
      const next=await response.json();
      if(next.schema_version!==1) throw new Error('Unknown snapshot format');
      if(!next.days.length) { $('live-status').textContent=next.status?.message || 'The daily service is waiting for its first successful capture.';return; }
      const previous=$('live-day').value;
      const latestChanged=payload && previous===payload.days.at(-1).delivery_day && next.days.at(-1).delivery_day!==previous;
      payload=next;
      const preferred=latestChanged?next.days.at(-1).delivery_day:previous || new URLSearchParams(location.search).get('day');
      $('live-day').replaceChildren();[...payload.days].reverse().forEach(d=>$('live-day').append(new Option(`${d.delivery_day} · ${d.status}`,d.delivery_day)));
      $('live-day').value=payload.days.some(d=>d.delivery_day===preferred)?preferred:payload.days.at(-1).delivery_day;
      $('live-day').disabled=false;$('live-zone').disabled=false;selectDay();
    } catch(error) { $('live-status').textContent=payload?'The live snapshot could not be refreshed. Showing the last loaded forecast.':'The daily forecast snapshot is not available yet. This tab needs the running daily service and an HTTP connection.'; }
    finally { $('live-refresh').disabled=false; }
  }
  $('live-day').addEventListener('change',selectDay);
  $('live-zone').addEventListener('change',()=>{zone=$('live-zone').value;render();});
  $('live-refresh').addEventListener('click',load);
  canvas.addEventListener('pointermove',event=>{if(!day)return;const r=canvas.getBoundingClientRect(),i=Math.round((event.clientX-r.left-54)/(r.width-70)*(day.hours.length-1));inspect(Math.max(0,Math.min(day.hours.length-1,i)));});
  canvas.addEventListener('keydown',event=>{if(!day||!['ArrowLeft','ArrowRight'].includes(event.key))return;event.preventDefault();inspect(Math.max(0,Math.min(day.hours.length-1,(hover<0?0:hover)+(event.key==='ArrowRight'?1:-1))));});
  window.addEventListener('resize',()=>{draw();if(day)renderGeography();});load();setInterval(load,60000);
})();

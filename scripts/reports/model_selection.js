/* A site-wide browser selection; changing it never mutates a forecasting service. */
'use strict';
(() => {
  const raw=document.getElementById('model-catalogue');if(!raw)return;
  const catalogue=JSON.parse(raw.textContent),byId=new Map(catalogue.models.map(m=>[m.id,m]));
  const select=document.getElementById('global-model'),link=document.getElementById('model-browser-link');
  const key='epgnn-browsed-model-v1',page=document.body.dataset.page;
  let stored;try{stored=localStorage.getItem(key);}catch{}
  const requested=new URLSearchParams(location.search).get('model');
  let current=byId.has(requested)?requested:byId.has(stored)?stored:catalogue.default_model;
  for(const family of [...new Set(catalogue.models.map(m=>m.family))]) {
    const group=document.createElement('optgroup');group.label=family;
    for(const model of catalogue.models.filter(m=>m.family===family))group.append(new Option(model.name,model.id));
    select.append(group);
  }
  function persist() {try{localStorage.setItem(key,current);}catch{}}
  function sync({updateURL=false}={}) {
    select.value=current;
    const url=new URL('models.html',location.href);url.searchParams.set('model',current);link.href=url.pathname+url.search;
    for(const anchor of document.querySelectorAll('nav a')) {
      const target=new URL(anchor.href,location.href);target.searchParams.set('model',current);anchor.href=target.pathname+target.search;
    }
    const context=document.getElementById('global-model-context');
    if(context) {
      context.hidden=['models','cutoff-audit','heat-experiments'].includes(page);
      const descriptions={index:'This overview summarizes the GAT adaptation studies.',latest:'Live curves belong to the deployed daily GAT checkpoint. The browser selection is for saved results and architecture.',updates:'This page compares training recipes within the GAT family.',augmentation:'This page documents the original GAT augmentation studies.',constraints:'This page documents GAT constraint experiments.', 'early-stopping':'This page documents the GAT epoch-selection experiment.',markets:'This page retains its named GAT-versus-ridge benchmark comparison.',methods:'These methods describe the original GAT experiments.','europe-map':'This map shows the shared bidding-zone topology.'};
      context.replaceChildren();
      const text=document.createElement('span');text.textContent=`Browsing ${byId.get(current).name}. ${descriptions[page]||''} `;
      const open=document.createElement('a');open.href=link.href;open.textContent='Open selected model';context.append(text,open);
    }
    if(updateURL&&location.protocol!=='file:') {
      const here=new URL(location.href);here.searchParams.set('model',current);here.searchParams.delete('layer');history.replaceState(null,'',here.pathname+here.search+here.hash);
    }
  }
  function set(id,{navigate=false}={}) {
    if(!byId.has(id))return;
    current=id;persist();sync({updateURL:true});
    if(navigate&&page!=='models'){location.assign(link.href);return;}
    window.dispatchEvent(new CustomEvent('model-selection',{detail:{id}}));
  }
  window.ModelSelection={get current(){return current;},set,models:catalogue.models};
  select.addEventListener('change',()=>set(select.value,{navigate:true}));
  window.addEventListener('storage',event=>{if(event.key===key&&byId.has(event.newValue)){current=event.newValue;sync();window.dispatchEvent(new CustomEvent('model-selection',{detail:{id:current}}));}});
  persist();sync();
})();

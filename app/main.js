import {routeSceneEdge} from './graph-routing.js';
import {walkthroughHtml,bindWalkthroughs} from './example-walkthrough.js';
import {setupInspectorResize} from './panel-resize.js';
import {createSourceTools} from './source-reader.js';
import {callPathsHtml,bindCallPaths} from './call-path.js';
const registry=await fetch(new URL('../features/registry.json',import.meta.url)).then(r=>r.json());
const feature=registry.find(f=>f.id===new URLSearchParams(location.search).get('feature'))||registry[0];
const atlasUrl=new URL('../features/'+feature.data.replace(/^\.\//,''),import.meta.url);
const atlas=await fetch(atlasUrl).then(r=>{if(!r.ok)throw Error('无法载入特性数据');return r.json()});
const sourceTools=createSourceTools({files:atlas.sourceFiles||{},baseUrl:atlasUrl});
let cleanupCallMap=()=>{};
const {nodes,scenes,manifest}=atlas, byId=new Map(nodes.map(n=>[n.id,n]));
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const list=items=>`<ol>${items.map(x=>`<li>${esc(x)}</li>`).join('')}</ol>`;
const logo='<svg viewBox="0 0 32 32"><rect x="3" y="3" width="10" height="10" rx="3"/><rect x="19" y="19" width="10" height="10" rx="3"/><path d="M13 8h11v11M8 13v11h11" fill="none" stroke="currentColor" stroke-width="2"/></svg>';
let state={scene:'overview',selected:null,trace:null,tab:'principle',backend:'ALLTOALL',zoom:1};
function restore(){const q=new URLSearchParams(location.hash.slice(1));for(const s of scenes){const alias=s.legacyViews?.[q.get('view')];if(alias){q.set('view',alias.view);if(alias.path&&!q.get('path'))q.set('path',alias.path);if(alias.node&&!q.get('path'))q.set('node',alias.node)}if(s.legacyPaths?.[q.get('path')])q.set('path',s.legacyPaths[q.get('path')]);const n=s.legacyNodes?.[q.get('node')];if(q.get('view')===s.id&&n){q.set('view',n.view);q.set('node',n.node)}}if(q.toString()!==location.hash.slice(1))history.replaceState(null,'','#'+q);if(scenes.some(s=>s.id===q.get('view')))state.scene=q.get('view');state.selected=byId.has(q.get('node'))?q.get('node'):null;state.trace=(atlas.transitionPaths||[]).some(p=>p.id===q.get('path'))?q.get('path'):null;if(['ALLTOALL','ALLGATHER','MC2','FUSED_MC2'].includes(q.get('backend')))state.backend=q.get('backend');if(state.trace){state.selected=null;const owner=scenes.flatMap(s=>[{scene:s.id,connectors:s.connectors||[]},...Object.entries(s.variants||{}).map(([backend,v])=>({scene:s.id,backend,connectors:v.connectors||[]}))]).find(o=>o.connectors.some(c=>c.path===state.trace));if(owner){state.scene=owner.scene;if(owner.backend)state.backend=owner.backend}state.tab='code'}if(['principle','tensor','code'].includes(q.get('tab')))state.tab=q.get('tab');}
restore();
if(state.selected||state.trace)document.body.classList.add('detail-open');
function scene(){const s=scenes.find(s=>s.id===state.scene)||scenes[0];return {...s,...s.variants?.[state.backend]};}
function urlState(){history.replaceState(null,'',`#view=${state.scene}${state.selected?'&node='+state.selected:''}${state.trace?'&path='+state.trace:''}${scene().variants?'&backend='+state.backend:''}${state.tab!=='principle'?'&tab='+state.tab:''}`)}
document.body.classList.toggle('dark',localStorage.getItem('feature-atlas-theme')==='dark');
document.querySelector('#app').innerHTML=`
<header class="topbar"><a class="brand" href="#view=overview">${logo}<span>Feature<span class="light">Atlas</span><small>读懂特性，沿着源码走</small></span></a><label class="feature-pick"><select aria-label="选择特性">${registry.map(f=>`<option value="${esc(f.id)}" ${f.id===feature.id?'selected':''}>${esc(f.label)}</option>`).join('')}</select></label><div class="versions">${Object.entries(manifest.versions).map(([key,v])=>`<a href="https://github.com/${v.repo}/tree/${v.sha}" target="_blank" rel="noreferrer">${key==='vllm'?'vLLM':'Ascend'} <code>${v.sha.slice(0,7)}</code></a>`).join('')}<span class="badge">MRv2</span></div><div class="header-actions"><button id="help">版本与核查</button><button id="theme" aria-label="切换明暗主题">◐</button><a href="https://github.com/ZYY-ing/feature-atlas" target="_blank" rel="noreferrer">GitHub</a></div></header>
<nav class="framework-nav" aria-label="框架索引">${scenes.filter(s=>!s.parent||s.parent==='overview').map(s=>`<button data-scene="${s.id}" class="${s.parent==='forward'?'nested':''}">${esc(s.navLabel||s.name.split('：')[0])}</button>`).join('')}</nav>
<div class="workspace"><main class="main-panel"><div class="page-heading"><div class="breadcrumbs" id="breadcrumbs"></div><div class="heading-row"><h1 id="scene-title"></h1><button id="guide">本框架导读</button></div><p id="scene-description"></p><nav id="subframework-nav" class="subframework-nav" aria-label="当前框架内部索引" hidden></nav></div>
<div class="graph-toolbar"><div><span class="repo-dot vllm"></span> vLLM <span class="repo-dot ascend"></span> Ascend <span id="node-count"></span></div><div class="graph-actions"><select id="backend" aria-label="通信后端阅读路径"></select><button id="zoom-out" aria-label="缩小画布">−</button><button id="fit">适应</button><button id="zoom-in" aria-label="放大画布">＋</button></div></div>
<div class="graph-stage" id="stage"><div id="feature-integration"></div><div id="canvas-wrap"><div id="canvas"></div></div></div><div class="graph-note" id="graph-note"></div><footer class="graph-footer"><span>点击节点读原理和源码 · 蓝色入口展开子流程</span><button id="show-detail">查看讲解</button></footer></main>
<div class="panel-resizer" role="separator" aria-label="调整右侧面板宽度" aria-orientation="vertical" aria-controls="detail" tabindex="0" title="左右拖动调整宽度；双击恢复默认；方向键微调"></div><aside class="inspector" aria-label="节点详情"><div class="inspector-heading"><span>阅读助手 <small>PRINCIPLE · TENSOR · SOURCE</small></span><button id="close-detail" aria-label="收起讲解">×</button></div><div id="detail"></div></aside></div>
<dialog id="info-dialog"><button class="dialog-close" aria-label="关闭版本说明">×</button><span class="eyebrow">FIXED SOURCE / ${esc(manifest.version)}</span><h2>版本与核查说明</h2><p>${esc(manifest.audit?.intro||manifest.coverage)}</p><table><tr><th>材料</th><th>版本</th></tr>${[...Object.entries(manifest.versions).map(([k,v])=>({label:'本站 '+k,sha:v.sha})),...(manifest.audit?.comparison||[])].map(v=>`<tr><td>${esc(v.label)}</td><td><code>${esc(v.sha)}</code></td></tr>`).join('')}</table><p>${esc(manifest.audit?.conclusion||manifest.coverage)}</p>${manifest.audit?.report?`<a href="${esc(manifest.audit.report)}" target="_blank" rel="noreferrer">阅读逐项核查与源码依据</a>`:''}<p>${manifest.audit?.reference?`<a href="${esc(manifest.audit.reference)}" target="_blank" rel="noreferrer">课程参考</a> · `:''}<a href="https://github.com/ZYY-ing/feature-atlas/blob/main/docs/adding-features.md" target="_blank" rel="noreferrer">开发者：扩展新特性</a></p></dialog>`;

document.querySelector('.header-actions').insertAdjacentHTML('afterbegin','<button id="notes-manager-button" class="notes-main-label">笔记<span>管理</span></button>');
document.querySelector('#app').insertAdjacentHTML('beforeend',`<dialog id="notes-dialog" aria-label="全站笔记管理"><button class="dialog-close" id="close-notes" aria-label="关闭笔记管理">×</button><h2>笔记管理</h2><p class="notes-count" data-notes-count></p>${sourceTools.controls()}</dialog>`);
sourceTools.bind(document.querySelector('#notes-dialog'));
document.querySelector('#notes-manager-button').onclick=()=>{sourceTools.flush(document);sourceTools.updateCounts();document.querySelector('#notes-dialog').showModal()};
document.querySelector('#close-notes').onclick=()=>document.querySelector('#notes-dialog').close();
document.querySelector('.brand').onclick=e=>{e.preventDefault();changeScene('overview')};
document.querySelector('.feature-pick select').onchange=e=>{location.href='?feature='+encodeURIComponent(e.target.value)};
document.querySelector('.framework-nav').onclick=e=>{const b=e.target.closest('[data-scene]');if(b)changeScene(b.dataset.scene)};
document.querySelector('#guide').onclick=()=>choose(null);
document.querySelector('#help').onclick=()=>document.querySelector('dialog').showModal();
document.querySelector('.dialog-close').onclick=()=>document.querySelector('dialog').close();
document.querySelector('#theme').onclick=()=>{document.body.classList.toggle('dark');localStorage.setItem('feature-atlas-theme',document.body.classList.contains('dark')?'dark':'light')};
document.querySelector('#close-detail').onclick=()=>{document.body.classList.remove('detail-open','trace-expanded');document.body.classList.add('inspector-hidden')};
document.querySelector('#show-detail').onclick=()=>{document.body.classList.remove('inspector-hidden');document.body.classList.add('detail-open')};
setupInspectorResize(document.querySelector('.workspace'),document.querySelector('.panel-resizer'));
document.querySelector('#zoom-in').onclick=()=>zoom(.1);document.querySelector('#zoom-out').onclick=()=>zoom(-.1);document.querySelector('#fit').onclick=fit;
document.querySelector('#backend').onchange=e=>{state.backend=e.target.value;state.selected=null;state.trace=null;state.tab='principle';render();urlState()};
window.addEventListener('hashchange',()=>{restore();render()});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!document.querySelector('dialog[open]'))document.body.classList.remove('detail-open')});
const stage=document.querySelector('#stage');let drag=null;
stage.onpointerdown=e=>{if(e.target.closest('button,a,select,summary'))return;drag={x:e.clientX,y:e.clientY,left:stage.scrollLeft,top:stage.scrollTop};stage.setPointerCapture(e.pointerId)};
stage.onpointermove=e=>{if(drag){stage.scrollLeft=drag.left-(e.clientX-drag.x);stage.scrollTop=drag.top-(e.clientY-drag.y)}};
stage.onpointerup=stage.onpointercancel=()=>{drag=null};
function changeScene(id){state.scene=id;state.selected=null;state.trace=null;state.tab='principle';state.zoom=1;document.body.classList.remove('trace-expanded');render();urlState();stage.scrollTop=0;}
function choose(id){state.selected=id;state.trace=null;state.tab='principle';document.body.classList.remove('inspector-hidden','trace-expanded');document.body.classList.add('detail-open');document.querySelectorAll('.graph-node').forEach(e=>e.classList.toggle('selected',e.dataset.id===id));document.querySelectorAll('[data-trace]').forEach(b=>b.classList.remove('selected'));renderDetail();urlState();}
function chooseTrace(id){state.trace=id;state.selected=null;state.tab='code';document.body.classList.remove('inspector-hidden','trace-expanded');document.body.classList.add('detail-open');document.querySelectorAll('.graph-node').forEach(e=>e.classList.remove('selected'));document.querySelectorAll('[data-trace]').forEach(b=>b.classList.toggle('selected',b.dataset.trace===id));renderDetail();urlState();}
function render(){
 const s=scene();
 document.querySelector('#feature-integration').innerHTML=integrationHtml(s.integration);
 document.querySelector('#scene-title').textContent=s.name;document.querySelector('#scene-description').textContent=s.desc;
 document.querySelector('.main-panel').classList.toggle('overview-panel',!!s.modules);
 document.querySelector('#node-count').textContent=`${s.ids.length} ${s.modules?'模块':'节点'}`;
 const parents=[];let cur=s;while(cur){parents.unshift(cur);cur=scenes.find(v=>v.id===cur.parent)}
 document.querySelector('#breadcrumbs').innerHTML=`<span>EP</span> / `+parents.map(p=>`<button data-crumb="${p.id}" ${p.id===s.id?'aria-current="page"':''}>${esc(p.id==='overview'?'总框架':p.navLabel||p.name.split('：')[0])}</button>`).join('<span>/</span>');
 document.querySelectorAll('[data-crumb]').forEach(b=>b.onclick=()=>changeScene(b.dataset.crumb));
 document.querySelectorAll('[data-scene]').forEach(b=>b.classList.toggle('active',b.dataset.scene===(parents.find(p=>p.id!=='overview')?.id||'overview')));
 const branch=parents.find(p=>p.id!=='overview'),sub=document.querySelector('#subframework-nav');
 const belongs=item=>{let cur=item;while(cur){if(cur.id===branch?.id)return true;cur=scenes.find(x=>x.id===cur.parent)}return false};
 const nested=branch?scenes.filter(item=>belongs(item)):[];sub.hidden=nested.length<2;
 sub.innerHTML=nested.map(item=>`<button data-subview="${esc(item.id)}" ${item.id===s.id?'aria-current="page"':''}>${esc(item.id===branch.id?'总流程':item.navLabel||item.name.split('：')[0])}</button>`).join('');
 sub.querySelectorAll('[data-subview]').forEach(b=>b.onclick=()=>changeScene(b.dataset.subview));
 const backend=document.querySelector('#backend');backend.hidden=!s.variants;if(s.variants)backend.innerHTML=Object.entries(s.variants).map(([key,v])=>`<option value="${key}" ${state.backend===key?'selected':''}>${v.label}</option>`).join('');
 const single=s.rows.every(r=>r.length===1),canvas=document.querySelector('#canvas');canvas.className=`${s.modules?'macro-map':'node-map'} ${single?'single-column':''}`;
 canvas.innerHTML=`<svg class="connections" aria-label="阶段与数据关系"><defs><marker id="end" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z"/></marker></defs><g id="edges"></g></svg><div class="flow-grid">${s.rows.map((row,i)=>row.map((id,col)=>{if(!id)return '';const n=byId.get(id),m=s.modules?.[id],drill=m?.view||s.drills?.[id];return `<article class="graph-node ${n.repo} ${state.selected===id?'selected':''} ${m?'module-card':''}" data-id="${id}" style="grid-row:${i+1};grid-column:${col+1}"><button class="node-select" data-select="${id}" ${m?'data-module="'+m.view+'"':''}><span class="node-meta"><span>${m?'FRAMEWORK':n.repo==='vllm'?'vLLM · 上游':'ASCEND · 适配'}</span><span>${String(s.ids.indexOf(id)+1).padStart(2,'0')}</span></span><strong>${esc(m?.title||n.title)}</strong><span class="node-subtitle">${esc(m?.subtitle||n.lesson.steps[0])}</span>${m?'':`<code>${esc(n.symbol)}</code>`}</button>${s.attachments?.[id]?`<div class="feature-inserts">${s.attachments[id].map(a=>`<span title="${esc(a.text)}">${esc(a.label)}</span>`).join('')}</div>`:''}${drill?`<button class="drill" data-drill="${drill}">展开${m?'框架':'子流程'} <span>＋</span></button>`:''}</article>`}).join('')).join('')}</div>`;
 canvas.classList.toggle('has-call-connectors',!!s.connectors?.length);
 canvas.classList.toggle('has-entry-connector',!!s.connectors?.some(c=>!c.from));
 canvas.insertAdjacentHTML('beforeend','<div id="call-connectors"></div>');
 canvas.querySelectorAll('[data-select]').forEach(b=>b.onclick=()=>b.dataset.module?changeScene(b.dataset.module):choose(b.dataset.select));
 canvas.querySelectorAll('[data-drill]').forEach(b=>b.onclick=()=>changeScene(b.dataset.drill));
 document.querySelector('#graph-note').innerHTML=(s.notes||[]).map(n=>`<p>${esc(n)}</p>`).join('');
 renderDetail();requestAnimationFrame(()=>{drawEdges();applyZoom()});
}
function drawEdges(){
 const s=scene(),canvas=document.querySelector('#canvas'),grid=canvas.querySelector('.flow-grid');
 const width=grid.offsetWidth,height=grid.offsetHeight;canvas.style.width=width+'px';canvas.style.height=height+'px';
 const svg=canvas.querySelector('svg');svg.setAttribute('viewBox',`0 0 ${width} ${height}`);svg.setAttribute('width',width);svg.setAttribute('height',height);
 const positions=new Map([...canvas.querySelectorAll('.graph-node')].map(el=>[el.dataset.id,{x:el.offsetLeft,y:el.offsetTop,w:el.offsetWidth,h:el.offsetHeight}]));
 const routes=new Map();
 document.querySelector('#edges').innerHTML=s.edges.map(([a,b,label,meta={}])=>{
  const p=positions.get(a),q=positions.get(b);if(!p||!q)return '';
  const connector=s.connectors?.find(c=>c.from===a&&c.to===b);
  const route=routeSceneEdge({from:p,to:q,positions,width,modules:!!s.modules,meta,side:connector?.side});routes.set(a+'>'+b,route);
  const tx=Math.max(12+label.length*5,Math.min(width-12-label.length*5,route.label.x));
  return `<g class="edge ${meta.kind==='compatibility'?'compatibility ':''}${route.feedback||/条件|分支|后续|依赖|注册|资格|选项|替代|差异|预期/.test(label)?'dashed':''}" data-edge-from="${a}" data-edge-to="${b}"><path d="${route.d}"/>${connector?'':`<text x="${tx}" y="${route.label.y}" text-anchor="middle">${esc(label)}</text>`}<title>${esc(byId.get(a).title+' → '+byId.get(b).title+'：'+label)}</title></g>`;
 }).join('');
 drawConnectors(s,positions,routes);
}
function drawConnectors(s,positions,routes){
 const extra=[];
 document.querySelector('#call-connectors').innerHTML=(s.connectors||[]).map(c=>{
  const target=positions.get(c.to),from=positions.get(c.from);if(!target)return '';
  const anchor=from?routes.get(c.from+'>'+c.to)?.anchor:{x:target.x+target.w/2,y:target.y-42};if(!anchor)return '';
  const {x,y}=anchor;
  if(!from)extra.push(`<g class="edge"><path d="M${x} ${y+10}V${target.y}"/></g>`);
  const title=(atlas.transitionPaths||[]).find(p=>p.id===c.path)?.title||c.caption;
  return `<button class="call-connector ${c.side?'side-connector':''} ${state.trace===c.path?'selected':''}" data-trace="${esc(c.path)}" data-edge-from="${esc(c.from||'')}" data-edge-to="${esc(c.to)}" style="left:${x}px;top:${y}px" aria-label="展开调用链：${esc(title)}" title="${esc(title)}"><span class="connector-dot"></span><span class="connector-caption">${esc(c.caption)}</span></button>`;
 }).join('');
 document.querySelector('#edges').insertAdjacentHTML('beforeend',extra.join(''));
 document.querySelectorAll('[data-trace]').forEach(b=>b.onclick=()=>chooseTrace(b.dataset.trace));
}
function applyZoom(){const c=document.querySelector('#canvas');c.style.transform=`scale(${state.zoom})`;document.querySelector('#canvas-wrap').style.width=c.offsetWidth*state.zoom+'px';document.querySelector('#canvas-wrap').style.height=c.offsetHeight*state.zoom+'px';}
function zoom(d){state.zoom=Math.max(.55,Math.min(1.4,state.zoom+d));applyZoom()}
function fit(){state.zoom=Math.min(1,(stage.clientWidth-24)/document.querySelector('#canvas').offsetWidth);applyZoom()}
function integrationHtml(v){if(!v)return '';return `<details class="integration-map" ${v.collapsed?'':'open'}><summary>${esc(v.title)}</summary><div class="integration-flow ${v.parallel?'parallel':''}" style="--integration-cols:${v.stages.length}">${v.stages.map(([title,text],i)=>`${i&&!v.parallel?'<span class="integration-arrow" aria-hidden="true">→</span>':''}<section><b>${esc(title)}</b><p>${esc(text)}</p></section>`).join('')}</div><p class="integration-caption">${esc(v.caption)}</p></details>`}
function exampleDetailsHtml(details=[]){return details.map(block=>{
 if(block.type==='window-walkthrough')return walkthroughHtml(block);
 if(block.type==='table')return `<div class="example-table-wrap"><table class="example-table"><caption>${esc(block.caption)}</caption><thead><tr>${block.headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${block.rows.map(row=>`<tr>${row.map(cell=>`<td>${esc(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
 if(block.type==='paragraph')return `<p>${esc(block.text)}</p>`;
 if(block.type==='note')return `<p class="example-note">${esc(block.text)}</p>`;
 if(block.type==='links')return `<div class="example-figure"><h4>${esc(block.caption)}</h4><ul>${block.items.map(item=>`<li><a href="${esc(item.url)}" target="_blank" rel="noopener noreferrer">${esc(item.label)}</a></li>`).join('')}</ul></div>`;
 if(block.type==='formula')return `<div class="formula example-formula">${esc(block.text)}</div>`;
 if(block.type==='flow')return `<div class="example-figure"><h4>${esc(block.caption)}</h4><div class="example-flow">${block.steps.map((step,i)=>`<div class="example-flow-step"><span class="example-step-number">${i+1}</span><div><strong>${esc(step.title)}</strong><p>${esc(step.text)}</p></div></div>`).join('')}</div></div>`;
 if(block.type==='ranks')return `<div class="example-figure"><h4>${esc(block.caption)}</h4><div class="example-ranks">${block.ranks.map((r,i)=>`<div class="example-rank example-rank-${i}"><b>global rank ${esc(r.global)}</b><span>EP rank ${esc(r.ep)}</span><div class="example-slots">${r.experts.map((e,j)=>`<div><small>槽位 ${j}</small><strong>E${esc(e)}</strong></div>`).join('')}</div></div>`).join('')}</div></div>`;
 if(block.type==='bars')return `<div class="example-figure"><h4>${esc(block.caption)}</h4>${block.rows.map((r,i)=>`<div class="example-bar-row"><span>${esc(r.label)}</span><div class="example-bar-track"><i class="example-fill-${i}" style="width:${Math.max(0,Math.min(100,r.value/block.max*100))}%"></i></div><b>${esc(r.value)}</b></div>`).join('')}</div>`;
 if(block.type==='token-path')return `<div class="example-figure example-token-path"><h4>${esc(block.caption)}</h4><div class="example-token-origin"><small>来源：${esc(block.source)}</small><strong>${esc(block.selection)}</strong></div><div class="example-token-branches">${block.branches.map(b=>`<div class="example-rank example-rank-${b.color}"><b>${esc(b.expert)} · 本地槽位 ${esc(b.slot)}</b><span>${esc(b.location)}</span><small>路由权重 ${esc(b.weight)}</small></div>`).join('')}</div><div class="example-token-return"><small>贡献回到 ${esc(block.source)}</small><div class="formula example-formula">${esc(block.result)}</div></div></div>`;
 return '';
 }).join('')}
function exampleContextHtml(context){if(!context)return '';return `<details class="example-context ${context.kind==='variant'?'variant':''}"><summary>${esc(context.title)}</summary><p>${esc(context.text)}</p><div class="example-metrics">${context.metrics.map(([label,value])=>`<span><b>${esc(value)}</b>${esc(label)}</span>`).join('')}</div>${context.reference?exampleDetailsHtml([{type:'table',caption:'同一 EP 组内的基准归属',headers:['global rank','EP rank','槽位 0','槽位 1'],rows:context.reference}]):''}</details>`}
function lessonHtml(l,tab){
 if(tab==='tensor')return `<h3>核心公式 / 数据契约</h3><div class="formula">${esc(l.formula)}</div>${exampleDetailsHtml(l.tensorDetails)}<h3>把符号代回例子</h3><p>${esc(l.example)}</p><h3>通用符号</h3><table class="symbols"><tr><td>T / T_global</td><td>当前布局的 Token 行数 / 全组有效 Token 数</td></tr><tr><td>H / E / k</td><td>隐藏维 / 逻辑路由专家总数 / 每 Token 选中专家数</td></tr><tr><td>P / Qᵣ</td><td>SP 的物理 TP 大小 / rank r 接收的专家任务数</td></tr><tr><td>α / Fₑ / S</td><td>路由系数 / 专家网络 / 可选共享专家</td></tr></table><div class="callout">${esc(l.trap||'公式帮助理解语义；实际 shape、量化格式与通信分支请以固定源码为准。')}</div>`;
 return `<h3>为什么需要这一步</h3><p>${esc(l.why)}</p>${exampleDetailsHtml(l.relatedFeatures)}<h3>输入与输出</h3>${ioHtml(l.io)}<h3>它具体做什么</h3>${list(l.steps)}<div class="example"><span>跟着一个小例子理解</span>${exampleContextHtml(l.exampleContext)}<p>${esc(l.example)}</p>${exampleDetailsHtml(l.exampleDetails)}</div><h3>沿源码怎么读</h3>${list(l.read)}${l.trap?`<div class="callout"><b>理解边界</b><p>${esc(l.trap)}</p></div>`:''}`;
}
function ioHtml(io){return io?`<div class="io-contract">${[['input','输入'],['output','输出']].map(([key,title])=>`<section><b>${title}：</b><span>${esc(io[key].meaning)}</span><div><small>样例数据</small><code>${esc(io[key].sample)}</code></div></section>`).join('')}</div><p class="io-boundary">这里说明本步骤读取、产生或更新的数据；初始化函数可能通过对象或全局组状态生效，不表示 Python 必有这些返回值。H/I 为隐藏维/专家中间维。</p>`:''}
function sourceHtml(n,s){return n?`<h3>本节点源码</h3><p>${esc(n.summary)}</p>${list(n.lesson.read)}${n.sources.map((e,i)=>n.sourceDisclosure?`<details class="source-function" ${i===0?'open':''}><summary>${esc(e.symbol)} · L${e.start}–${e.end}</summary>${sourceTools.render(e)}</details>`:sourceTools.render(e)).join('')}<p class="evidence-note">◇ 阅读提示 · ● 已有个人笔记 · 完整文件保留原始行号和版权声明。</p>${n.note?`<div class="callout">${esc(n.note)}</div>`:''}`:`<h3>本框架的源码入口</h3><p>选择节点阅读源码；模块之间的调用路径通过画布上的圆点展开。</p>${s.ids.map(id=>jump(id)).join('')}`}
function renderDetail(){
 cleanupCallMap();cleanupCallMap=()=>{};
 sourceTools.flush?.(document.querySelector('#detail'));sourceTools.reset();
 const trace=(atlas.transitionPaths||[]).find(p=>p.id===state.trace);
 if(trace){document.querySelector('#detail').innerHTML=`<div class="detail-top"><span class="eyebrow">模块之间 · 跨仓调用逻辑</span><h2>${esc(trace.title)}</h2><div class="trace-module-nav">${trace.boundary?.from?`<button data-trace-module="${esc(trace.boundary.from)}" data-trace-view="${esc(trace.boundary.fromView||'')}">← 上一模块：${esc(byId.get(trace.boundary.from).title)}</button>`:''}${trace.boundary?.to?`<button data-trace-module="${esc(trace.boundary.to)}" data-trace-view="${esc(trace.boundary.toView||'')}">下一模块：${esc(byId.get(trace.boundary.to).title)} →</button>`:''}</div></div><div class="detail-content trace-detail">${callPathsHtml([trace],sourceTools)}<div class="detail-bottom"><button id="trace-back">回到本框架导读</button></div></div>`;sourceTools.bind(document.querySelector('#detail'));cleanupCallMap=bindCallPaths(document.querySelector('#detail'),[trace],{flush:()=>sourceTools.flush(document.querySelector('#detail'))});document.querySelector('#trace-back').onclick=()=>choose(null);document.querySelectorAll('[data-trace-module]').forEach(b=>b.onclick=()=>{const id=b.dataset.traceModule,view=b.dataset.traceView;if(view&&view!==state.scene&&scenes.some(s=>s.id===view))changeScene(view);else if(!scene().ids.includes(id)){const target=scenes.find(s=>s.id!=="overview"&&s.ids.includes(id));if(target)changeScene(target.id)}choose(id)});return;}
 const s=scene(),n=byId.get(state.selected),l=s.nodeLessons?.[n?.id]||n?.lesson||s.lesson;
 const tabs=[['principle','原理'],['tensor','张量 / 公式'],['code','源码与笔记']];
 document.querySelector('#detail').innerHTML=`<div class="detail-top"><span class="eyebrow">${n?(n.repo==='vllm'?'vLLM · UPSTREAM':'ASCEND · ADAPTER'):'FRAMEWORK GUIDE'}</span><h2>${esc(n?.title||s.name)}</h2>${n?`<code class="detail-symbol">${esc(n.symbol)}</code>`:'<p>先理解目的与数据，再进入具体函数。</p>'}</div><div class="detail-tabs" role="tablist">${tabs.map(([id,title])=>`<button role="tab" aria-selected="${state.tab===id}" data-tab="${id}">${title}</button>`).join('')}</div><div class="detail-content">${['principle','tensor'].includes(state.tab)?lessonHtml(l,state.tab):sourceHtml(n,s)}<div class="detail-bottom"><button id="back-guide">回到本框架导读</button></div></div>`;
 if(state.tab==='code')sourceTools.bind(document.querySelector('#detail'));
 if(state.tab==='principle'||state.tab==='tensor')bindWalkthroughs(document.querySelector('#detail'),((state.tab==='principle'?l.exampleDetails:l.tensorDetails)||[]).filter(b=>b.type==='window-walkthrough'));
 document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{state.tab=b.dataset.tab;renderDetail();urlState()});
 document.querySelectorAll('[data-jump]').forEach(b=>b.onclick=()=>choose(b.dataset.jump));
 document.querySelector('#back-guide').onclick=()=>choose(null);
}
function jump(id,label=''){const n=byId.get(id);return `<button class="relation-node" data-jump="${id}">${label?`<small>${esc(label)}</small>`:''}<b>${esc(n.title)}</b><code>${esc(n.symbol)}</code></button>`}
let resizing;new ResizeObserver(()=>{clearTimeout(resizing);resizing=setTimeout(()=>{const c=document.querySelector('#canvas');if(c){c.style.width='';c.style.height='';drawEdges();applyZoom()}},60)}).observe(stage);
render();
document.fonts.ready.then(()=>{drawEdges();applyZoom()});

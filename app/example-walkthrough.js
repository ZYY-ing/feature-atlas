const walkEsc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function walkSource(s){return `<a href="https://github.com/${walkEsc(s.repo)}/blob/${walkEsc(s.sha)}/${walkEsc(s.file)}#L${s.start}-L${s.end}" target="_blank" rel="noopener">${s.repo.endsWith('vllm-ascend')?'Ascend':'vLLM'} · eplb_state.py L${s.start}–${s.end}</a>`}
function walkFrame(block,index){
 const f=block.frames[index],s=f.state;
 const row=(kind,title,cells,active)=>`<section class="walk-ring ${kind}"><h5>${walkEsc(title)}</h5><div class="walk-cells">${cells.map((text,i)=>`<div class="walk-cell ${active===i?'current':''}"><small>槽 ${i}</small><strong>${walkEsc(text)}</strong><span>${kind==='time'?`mask=${s.mask[i]} · ${s.slots[i]<0?'无数据':'→ 数据 '+s.slots[i]}`:'负载数据'}</span><div class="walk-pointers">${kind==='time'?`${s.start===i?'<b>start 最旧</b>':''}${s.write===i?'<b>write 待写</b>':''}`:s.p===i?'<b>p 待写</b>':''}</div></div>`).join('')}</div></section>`;
 return `<div class="walk-step-heading"><span>${index+1} / ${block.frames.length} · ${walkEsc(f.owner)}</span><h4>${walkEsc(f.title)}</h4><p>${walkEsc(f.note)}</p></div>
 <div class="walk-buffer"><span>本步 pass</span><b>${walkEsc(s.pass)}</b><small>时间槽占用 ${s.count} / ${block.capacity}</small></div>
 ${row('time','① Ascend 时间槽：只记有效性与索引',s.slots.map((p,i)=>s.mask[i]?(i===0?'本批 C':'历史样本'):'无样本'),f.activeTime)}
 <div class="walk-bridge" aria-hidden="true">时间槽的 slots[i] 指向下方数据槽 ↓</div>
 ${row('data','② 上游负载窗口：存真正的计数',s.data,f.activeData)}
 <div class="walk-clock"><span>重排时钟</span><div>${Array.from({length:block.interval},(_,i)=>`<i class="${i<s.tick?'filled':''}" aria-hidden="true"></i>`).join('')}</div><b>${s.tick} / ${block.interval}</b></div>
 <p class="walk-operation">${walkEsc(f.operation)}</p><div class="walk-source">对应源码：${walkSource(f.source)}${f.extraSource?'<br>'+walkSource(f.extraSource):''}</div>`;
}
export function walkthroughHtml(block){return `<section class="example-walkthrough" data-walkthrough><h4>${walkEsc(block.caption)}</h4><p class="walk-intro">${walkEsc(block.intro)}</p><div class="walk-controls"><button data-walk-prev disabled>上一步</button><span data-walk-count>1 / ${block.frames.length}</span><button data-walk-next>下一步</button><button data-walk-restart>重看</button></div><div class="walk-frame" aria-live="polite">${walkFrame(block,0)}</div><details class="walk-legend"><summary>变量名对照 / 其他条件</summary>${block.legend.map(([alias,name,meaning])=>`<div><b>${walkEsc(alias)}</b><code>${walkEsc(name)}</code><span>${walkEsc(meaning)}</span></div>`).join('')}<p>${walkEsc(block.boundary)}</p></details></section>`}
export function bindWalkthroughs(root,blocks){
 root.querySelectorAll('[data-walkthrough]').forEach((el,i)=>{const block=blocks[i];if(!block)return;let index=0;
 const draw=()=>{el.querySelector('.walk-frame').innerHTML=walkFrame(block,index);el.querySelector('[data-walk-prev]').disabled=index===0;el.querySelector('[data-walk-next]').disabled=index===block.frames.length-1;el.querySelector('[data-walk-count]').textContent=`${index+1} / ${block.frames.length}`};
 el.querySelector('[data-walk-prev]').onclick=()=>{index=Math.max(0,index-1);draw()};
 el.querySelector('[data-walk-next]').onclick=()=>{index=Math.min(block.frames.length-1,index+1);draw()};
 el.querySelector('[data-walk-restart]').onclick=()=>{index=0;draw()};
 });
}

// Data helpers shared by the runtime traces. The renderer still consumes the
// same repository-neutral node/edge/source protocol used by the startup maps.
export const F=(repo,file,symbol)=>({repo,file,symbol,scope:symbol,within:symbol.includes('.')?symbol.split('.')[0]:undefined,anchor:'def '+symbol.split('.').at(-1)+'(',lines:5,before:1});
export const A=(file,symbol)=>F('ascend',file,symbol);
export const V=(file,symbol)=>F('vllm',file,symbol);
export const C=(ref,anchor,lines=5,before=1,extra={})=>({...ref,anchor,lines,before,...extra});
export const S=(source,title='调用位置',role='callsite',extra={})=>({source,title,role,note:'此处给出当前步骤进入下一步骤或沿栈返回的固定源码依据。',...extra});
export const L=(source,title,role='resolution')=>S(source,title,role,{display:'link'});
export const K=(ref,purpose,out=[],options={})=>({ref,purpose,out,...options});
export function path(id,title,from,to,input,output,steps,options={}){
 const nodes=steps.map((s,i)=>({id:s.id||'n'+i,row:s.row??i,definition:s.ref,purpose:s.purpose,type:s.type||'function',sources:[s.ref],...(s.title?{title:s.title}:{}),...(s.slot?{slot:s.slot}:{})}));
 const edges=steps.slice(0,-1).map((s,i)=>edge(nodes[i].id,nodes[i+1].id,s.label||'调用',s.kind||'call',s.out,s.hint,s.callName));
 const terminal=steps.at(-1),n=nodes.at(-1);n.sources=terminal.out.length?terminal.out.map(s=>s.source):[terminal.ref];n.terminal={description:'本段到此模块结束；继续主图下一个圆点。',steps:(terminal.out.length?terminal.out:[S(terminal.ref,'本段终点','result')]).map(({source,...s},sourceIndex)=>({...s,sourceIndex}))};
 return {id,title,description:options.description||'沿关键调用位置阅读；返回、动态分发和数据依赖使用不同关系标识。',scope:options.scope,boundary:{from,to,input,output,...options.boundary},nodes,edges};
}
export function edge(from,to,label,kind,items,hint,callName){
 if(!items.length)throw Error('Missing call evidence: '+from+'>'+to);
 return {from,to,label,kind,sources:items.map(s=>s.source),reading:{summary:'当前步骤通过以下固定源码推进到下一步骤，关系类型区分调用、分发和返回。',steps:items.map(({source,...s},sourceIndex)=>({...s,sourceIndex})),...(hint?{hint}:{})},...(callName?{callName}:{})};
}

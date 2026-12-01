import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import crypto from 'node:crypto';
import {NotesStore,notesKey} from '../app/notes-store.js';
import {callPathsHtml} from '../app/call-path.js';
const a=JSON.parse(fs.readFileSync('features/ep/generated/atlas.json','utf8'));
const sha=s=>crypto.createHash('sha256').update(s).digest('hex');
function full(e){const m=a.sourceFiles[e.sourceKey];assert.ok(m,e.file);const f=JSON.parse(fs.readFileSync('features/ep/generated/'+m.url,'utf8'));assert.equal(sha(f.code),m.hash);return f.code.split('\n')}
function evidence(e){const lines=full(e);assert.equal(lines.slice(e.start-1,e.end).join('\n'),e.code,e.symbol);assert.equal(sha(e.code),e.hash);assert.ok(e.line>=e.start&&e.line<=e.end);assert.ok(lines[e.line-1].trim());}
test('every node/framework/backend/scene override has meaningful IO and worked data',()=>{
 const check=(l,label)=>{for(const k of ['input','output']){assert.ok(l.io?.[k]?.meaning.length>3,label);assert.ok(l.io[k].sample.length>12,label)}};
 for(const n of a.nodes)check(n.lesson,n.id);
 for(const s of a.scenes){check(s.lesson,s.id);for(const v of Object.values(s.variants||{}))check(v.lesson,v.label);for(const [id,l] of Object.entries(s.nodeLessons||{}))check(l,id)}
 assert.match(a.scenes.find(s=>s.id==='offload').nodeLessons.router.io.input.meaning,/单 worker/);
 assert.match(a.nodes.find(n=>n.id==='placement').lesson.io.output.sample,/local_num_experts=2/);
});
test('every excerpt and call edge can be recovered from the bundled immutable full file',()=>{
 for(const n of a.nodes)for(const e of n.sources)evidence(e);
 for(const p of a.callPaths)for(const g of p.groups)for(const e of g.edges){for(const ref of [e.from,e.to,e.site,...e.support])evidence(ref);assert.equal(e.from.file,e.site.file);assert.equal(e.from.repo,e.site.repo);assert.ok(e.description.length>10);assert.ok(['call','dispatch','conditional','return','continuation','inheritance','construct','callback','registration'].includes(e.kind));}
});
test('EP construction returns to orchestrator; factory is reached through model construction and Ascend binding',()=>{
 const edges=a.callPaths[0].groups.flatMap(g=>g.edges);
 assert.ok(!edges.some(e=>e.from.symbol==='initialize_model_parallel'&&e.to.symbol.includes('FusedMoE')));
 assert.ok(edges.some(e=>e.from.symbol==='initialize_model_parallel'&&e.kind==='return'&&e.to.symbol==='WorkerProc.__init__'));
 assert.ok(edges.some(e=>e.kind==='registration'&&e.from.symbol==='DeepseekV2MoE.__init__'&&e.to.symbol==='_ascend_FusedMoE'&&e.support.some(s=>s.code.includes('_fused_moe_layer.FusedMoEFactory = _ascend_FusedMoE'))));
 assert.ok(edges.some(e=>e.kind==='inheritance'&&e.from.file.includes('worker/v2/')&&e.to.file.includes('worker/gpu/')));
 for(const e of edges.filter(e=>e.kind==='call'))assert.ok(!/^\s*def /.test(full(e.site)[e.site.line-1]));
});
test('every startup connector has repository frames and recoverable evidence',()=>{
 const scene=a.scenes.find(s=>s.id==='init');assert.equal(scene.connectors.length,6);
 assert.ok(scene.connectors.some(c=>!c.from&&c.to==='registration'));
 assert.ok(scene.connectors.some(c=>c.from==='groups'&&c.to==='factory'));
 for(const c of scene.connectors){
  const p=a.transitionPaths.find(p=>p.id===c.path);assert.ok(p);
  const ids=new Set(p.nodes.map(n=>n.id));assert.equal(ids.size,p.nodes.length);
  const symbols=p.nodes.filter(n=>n.type==='function').map(n=>n.definition.symbol);assert.equal(new Set(symbols).size,symbols.length);
  for(const n of p.nodes){evidence(n.definition);for(const e of n.sources)evidence(e);assert.ok(n.row>=0);}
  for(const e of p.edges){assert.ok(ids.has(e.from)&&ids.has(e.to));assert.ok(e.sources.length);for(const s of e.sources)evidence(s);}
  const html=callPathsHtml([p],{render:()=>'<div>source</div>'});
  assert.equal((html.match(/class="repo-frame /g)||[]).length,2);
  assert.equal((html.match(/class="map-code"/g)||[]).length,p.nodes.length);
  assert.ok(html.includes('收起全部源码'));assert.ok(!html.includes('trace-arrow'));
 }
});
test('key decisions remain visible and registration is not mislabeled as a runtime call',()=>{
 const before=a.transitionPaths.find(p=>p.id==='registration-groups'),after=a.transitionPaths.find(p=>p.id==='groups-factory');
 assert.equal(before.edges.filter(e=>e.from==='ready?').length,2);
 for(const id of ['encoder?','elastic?','given?','dense','router?','class?'])assert.ok(!after.nodes.some(n=>n.id===id),id);
 assert.ok(a.transitionPaths.find(p=>p.id==='startup-registration').nodes.some(n=>n.type==='binding'&&n.id==='binding'));
 assert.equal(after.edges.find(e=>e.from==='moe'&&e.to==='ascend-factory').kind,'registration');
 assert.equal(after.edges.find(e=>e.from==='ep'&&e.to==='npu-init').kind,'return');
 const originalCall=after.edges.find(e=>e.from==='ascend-factory'&&e.to==='factory');assert.equal(originalCall.kind,'call');assert.equal(originalCall.callName,'_original_FusedMoE');assert.ok(originalCall.sources.some(s=>s.code.includes('runner = _original_FusedMoE(')));
 assert.ok(!after.nodes.some(n=>n.definition.symbol==='determine_expert_map'));
 assert.ok(a.transitionPaths.find(p=>p.id==='factory-placement').nodes.some(n=>n.definition.symbol==='determine_expert_map'));
 assert.ok(!after.edges.some(e=>e.from==='ep'&&e.to==='factory'));
 assert.equal(after.edges.find(e=>e.from==='model-adapter'&&e.to==='backbone').callName,'_original_deepseek_v2_model_init');
});
test('direct call edges include their target call name in pinned call-site evidence',()=>{
 for(const p of a.transitionPaths)for(const e of p.edges.filter(e=>e.kind==='call')){
  const target=p.nodes.find(n=>n.id===e.to);if(target.type!=='function')continue;
  const parts=target.definition.symbol.split('.'),name=e.callName||(parts.at(-1)==='__init__'?parts.at(-2):parts.at(-1));
  assert.ok(e.sources.some(s=>s.code.includes(name+'(')),`${p.id}: ${e.from} → ${e.to}`);
 }
});
test('startup boundaries cover each adjacent module once in source lifetime order',()=>{
 const scene=a.scenes.find(s=>s.id==='init');
 assert.deepEqual(scene.ids,['registration','groups','factory','placement','setup','weights']);
 assert.equal(scene.connectors.length,scene.ids.length);
 for(const [i,c] of scene.connectors.entries()){
  assert.equal(c.from||null,i?scene.ids[i-1]:null);assert.equal(c.to,scene.ids[i]);
  const p=a.transitionPaths.find(p=>p.id===c.path);assert.equal(p.boundary.from,c.from||null);assert.equal(p.boundary.to,c.to);assert.ok(p.boundary.input&&p.boundary.output);
  // The visual key path must be connected from the first visible node.
  const reached=new Set([p.nodes[0].id]);for(let j=0;j<p.nodes.length;j++)for(const e of p.edges)if(reached.has(e.from))reached.add(e.to);
  assert.equal(reached.size,p.nodes.length,p.id+': disconnected logic');
 }
});
test('mapping, storage allocation and checkpoint write remain distinct with real callbacks',()=>{
 const path=id=>a.transitionPaths.find(p=>p.id===id);
 assert.ok(path('startup-registration').edges.some(e=>e.kind==='flow'&&e.sources.some(s=>s.code.includes('import vllm_ascend.patch.platform.patch_fused_moe'))));
 assert.ok(path('registration-groups').nodes.some(n=>n.id==='ascend-groups'&&n.sources.some(s=>s.code.includes('group_name="mc2"'))));
 assert.ok(path('factory-placement').nodes.some(n=>n.definition.symbol==='FusedMoEParallelConfig.make'&&n.sources.some(s=>s.code.includes('ep_rank = tp_rank'))));
 assert.ok(path('placement-setup').edges.find(e=>e.from==='upstream-experts'&&e.to==='resume').sources.some(s=>s.code.includes('"weight_loader": self.weight_loader')&&s.code.includes('self.quant_method.create_weights')));
 assert.ok(path('setup-weights').edges.some(e=>e.kind==='callback'&&e.sources.some(s=>s.code.includes('success = weight_loader('))));
 assert.equal(path('setup-weights').nodes.find(n=>n.id==='weight-loader').definition.line,704);
 assert.ok(path('setup-weights').nodes.find(n=>n.id==='write').sources.some(s=>s.code.includes('copy_weight_(expert_data, loaded_weight)')));
});
test('source panels explain outgoing edges, not an unrelated node evidence bundle',()=>{
 for(const p of a.transitionPaths){
  for(const e of p.edges){
   assert.ok(e.reading.summary.length>12,p.id+e.from);
   assert.equal(e.reading.steps.length,e.sources.length);
   for(const step of e.reading.steps){assert.ok(step.title&&step.note.length>8&&step.role);assert.ok(e.sources[step.sourceIndex]);if(step.role==='callsite')assert.ok(!full(e.sources[step.sourceIndex])[e.sources[step.sourceIndex].line-1].trimStart().startsWith('def '),p.id+':'+e.from);}
  }
  const copy={...p,nodes:p.nodes.map(n=>!n.inspection&&p.edges.some(e=>e.from===n.id)?{...n,sources:[{symbol:'UNRELATED_NODE_SOURCE_BUNDLE'}]}:n)};
  const html=callPathsHtml([copy],{render:e=>'<source-probe>'+e.symbol+'</source-probe>'});
  assert.ok(!html.includes('UNRELATED_NODE_SOURCE_BUNDLE'));
  assert.equal((html.match(/class="map-step-connection"/g)||[]).length,p.edges.filter(e=>!p.nodes.find(n=>n.id===e.from).inspection).length);
  for(const n of p.nodes.filter(n=>!p.edges.some(e=>e.from===n.id))){assert.ok(n.terminal.description);for(const step of n.terminal.steps)assert.ok(n.sources[step.sourceIndex]);}
 }
});
test('worker construction shows resolution then instantiation, with prior config folded separately',()=>{
 const p=a.transitionPaths.find(p=>p.id==='startup-registration'),e=p.edges.find(e=>e.from==='wrapper'&&e.to==='ctor');
 const current=e.reading.steps.filter(s=>s.role!=='prior').map(s=>e.sources[s.sourceIndex]);
 assert.deepEqual(current.map(s=>s.line),[329,119,382]);assert.ok(current[1].code.includes('getattr(module, obj_name)'));assert.ok(current[2].code.includes('self.worker = worker_class(**kwargs)'));
 const html=callPathsHtml([p],{render:e=>'<source-probe>'+e.symbol+'</source-probe>'});
 assert.ok(html.includes('map-prior-evidence'));assert.ok(html.includes('查看源码'));
 const simple=p.edges.find(e=>e.from==='proc'&&e.to==='wrapper');assert.equal(simple.reading.hint,undefined);
 const endpoint=p.nodes.find(n=>n.id==='oot');assert.ok(endpoint.sources.every(s=>s.file==='vllm/model_executor/custom_op.py'&&s.symbol==='CustomOp.register_oot'));
 assert.ok(endpoint.sources.some(s=>s.code.includes('return decorator(_decorated_op_cls)')));assert.ok(endpoint.sources.some(s=>s.code.includes('op_registry_oot[reg_name] = op_cls')));
});
test('group setup keeps predicate, branch work and MC2 creation in separate source panels',()=>{
 const p=a.transitionPaths.find(p=>p.id==='registration-groups'),ready=p.nodes.find(n=>n.id==='ready?');
 assert.ok(ready.inspection);assert.ok(ready.sources.some(s=>s.code.includes('return _TP is not None and _PP is not None')));
 assert.ok(ready.sources.every(s=>!s.code.includes('initialize_model_parallel(')&&!s.code.includes('assert ')));
 const shown=[];callPathsHtml([p],{render:e=>{shown.push(e);return '<source-probe/>'}});
 assert.equal(shown.filter(s=>s.code.includes('init_ascend_model_parallel(')).length,1);
 assert.equal(shown.filter(s=>s.code.includes('group_name="mc2"')).length,1);
 assert.ok(!p.nodes.some(n=>n.id==='mc2-ready'));
 const terminal=p.nodes.find(n=>n.id==='ascend-groups');assert.ok(terminal.terminal);
 assert.ok(!terminal.sources[0].code.includes('dynamic_eplb'));
});
test('later transitions keep each operation in its owner and reuse shared code by reference',()=>{
 const path=id=>a.transitionPaths.find(p=>p.id===id),shown=p=>{const refs=[];callPathsHtml([p],{render:e=>{refs.push(e);return '<source-probe/>'}});return refs;};
 const factory=path('groups-factory'),setup=path('placement-setup'),weights=path('setup-weights');
 assert.equal(shown(factory).filter(s=>s.code.includes('self.worker.load_model()')).length,1);
 assert.equal(shown(factory).filter(s=>s.code.includes('model_loader.load_model(')).length,1);
 assert.ok(!path('factory-placement').nodes.some(n=>n.id==='map'));
 assert.ok(!setup.nodes.some(n=>n.id==='parameters'));
 assert.equal(shown(setup).filter(s=>s.code.includes('"weight_loader": self.weight_loader')).length,1);
 assert.equal(shown(setup).filter(s=>s.code.includes('setup_moe_comm_method(self.moe_config)')).length,1);
 assert.equal(shown(setup).filter(s=>s.symbol==='PluggableLayer.__new__').length,1);
 assert.ok(setup.edges.find(e=>e.from==='resume'&&e.to==='ascend-runner').reading.steps.some(s=>s.display==='link'));
 const predicate=weights.nodes.find(n=>n.id==='local?');assert.ok(predicate.inspection);
 assert.ok(predicate.sources.every(s=>!s.code.includes('return False')&&!s.code.includes('expert_data =')));
 assert.equal(shown(weights).filter(s=>s.code.includes('expert_id = self._map_global_expert_id_to_local_expert_id')).length,1);
 assert.equal(shown(weights).filter(s=>s.code.includes('expert_data = param.data if full_load')).length,1);
 const loadingReturn=weights.edges.find(e=>e.from==='setup'&&e.to==='returned');assert.ok(loadingReturn.sources.every(s=>!s.code.includes('self.load_weights(model, model_config)')));
});
const memory=()=>{const m=new Map();return {getItem:k=>m.get(k)||null,setItem:(k,v)=>m.set(k,v)}};
const meta=Object.values(a.sourceFiles)[0];const code=JSON.parse(fs.readFileSync('features/ep/generated/'+meta.url,'utf8')).code.split('\n');
test('notes persist separately from source, survive reload, export/import, and delete cleanly',()=>{
 const storage=memory(),s=new NotesStore(storage,a.sourceFiles),before=code[0];s.save(meta,1,code[0],'这行的解释 <script>');assert.equal(new NotesStore(storage,a.sourceFiles).get(meta,1),'这行的解释 <script>');assert.equal(code[0],before);
 const restored=new NotesStore(memory(),a.sourceFiles);assert.equal(restored.import(s.export()),1);assert.equal(restored.get(meta,1),'这行的解释 <script>');restored.save(meta,1,code[0],'');assert.equal(restored.get(meta,1),'');
});

test('batch starts at deployment return and joins a separate executor RPC entry',()=>{
 const s=a.scenes.find(s=>s.id==='batch');assert.equal(s.connectors.length,5);
 const p=a.transitionPaths.find(p=>p.id===s.connectors[0].path);
 assert.equal(p.boundary.from,'weights');assert.equal(p.boundary.to,'context');assert.equal(s.connectors[0].from,undefined);
 assert.ok(a.scenes.find(s=>s.id==='init').ids.includes(p.boundary.from));
 assert.deepEqual(p.entries,['loaded','executor']);
 const reached=new Set(p.entries);for(let i=0;i<p.nodes.length;i++)for(const e of p.edges)if(reached.has(e.from))reached.add(e.to);
 assert.equal(reached.size,p.nodes.length);
 const send=p.edges.find(e=>e.from==='send'&&e.to==='busy');assert.equal(send.kind,'dispatch');
 assert.ok(send.sources.some(s=>s.code.includes('.enqueue(')));assert.ok(send.sources.some(s=>s.code.includes('.dequeue(')));
 assert.ok(!p.edges.some(e=>e.from==='loaded'&&['worker','gpu','executor'].includes(e.to)));
 assert.ok(!p.edges.some(e=>e.from==='busy'&&e.to==='executor'));
 assert.ok(p.edges.find(e=>e.from==='rpc'&&e.to==='wrapper').sources.some(s=>s.code.includes('getattr(self.worker, method)')));
 assert.ok(p.edges.find(e=>e.from==='gpu'&&e.to==='dispatch').sources.some(s=>s.code.includes('dispatch_cg_and_sync_dp(')));
 assert.ok(p.edges.find(e=>e.from==='context'&&e.to==='dp-meta').sources.some(s=>s.code.includes('DPMetadata.make(')));
});

test('batch context activation connects to model while layer binding lives only in the MoE child',()=>{
 const p=id=>a.transitionPaths.find(p=>p.id===id),selection=p('context-select'),consume=p('select-context-active');
 assert.equal(selection.boundary.from,'context');assert.equal(selection.boundary.to,'select');
 assert.ok(selection.edges.find(e=>e.to==='select').sources.some(s=>s.code.includes('select_moe_comm_method(')&&s.code.includes('max_tokens_across_dp')));
 const predicate=consume.nodes.find(n=>n.id==='policy?');assert.ok(predicate.inspection);assert.ok(predicate.sources.every(s=>!s.code.includes('moe_comm_type =')));
 const policy=consume.edges.find(e=>e.from==='policy');assert.ok(policy.sources.some(s=>s.code.includes('_MOE_COMM_SELECTORS[moe_comm_policy](')));
 assert.equal(policy.reading.steps.filter(s=>s.display==='link').length,5);
 const installed=consume.edges.find(e=>e.from==='override');assert.equal(installed.kind,'flow');assert.ok(installed.sources.some(s=>s.code.includes('_forward_context = forward_context')&&s.code.includes('yield')));
 assert.equal(consume.boundary.to,'context-active');assert.ok(consume.nodes.every(n=>!n.definition.symbol.includes('forward_impl')));
 const model=p('context-model-call');assert.equal(model.boundary.from,'context-active');assert.ok(model.nodes.at(-1).sources.some(s=>s.code.includes('model_output = self.model(**model_inputs)')));
 const entry=p('context-moe-entry');assert.equal(entry.boundary.from,'batch-model');assert.equal(entry.boundary.fromView,'batch');assert.ok(entry.nodes.some(n=>n.definition.symbol==='DeepseekV2DecoderLayer.forward'));
 const layer=p('routed-prepare-entry');assert.ok(layer.edges.some(e=>e.sources.some(s=>s.code.includes('get_moe_comm_method(_EXTRA_CTX.moe_comm_type, self.moe_config)')&&s.code.includes('_EXTRA_CTX.moe_comm_method = moe_comm_method'))));
 const resumed=p('moe-model-resume');assert.ok(resumed.nodes.some(n=>n.definition.symbol==='DeepseekV2MoE.forward'));assert.ok(resumed.nodes.some(n=>n.definition.symbol==='DeepseekV2DecoderLayer.forward'));
 const exit=p('model-context-exit');assert.ok(exit.edges.some(e=>e.sources.some(s=>s.code.includes('_forward_context = prev_context'))));
 for(const id of ['context-select','select-context-active','context-model-call','context-moe-entry','moe-model-resume','model-context-exit']){
  const graph=p(id),seen=new Set([graph.nodes[0].id]);for(let i=0;i<graph.nodes.length;i++)for(const e of graph.edges)if(seen.has(e.from))seen.add(e.to);
  assert.equal(seen.size,graph.nodes.length);
 }
});

test('one note import restores annotations for different module source files',()=>{
 const metas=['groups','factory'].map(id=>a.sourceFiles[a.nodes.find(n=>n.id===id).evidence.sourceKey]);
 const s=new NotesStore(memory(),a.sourceFiles);for(const [i,f] of metas.entries()){const lines=JSON.parse(fs.readFileSync('features/ep/generated/'+f.url,'utf8')).code.split('\n');s.save(f,1,lines[0],'模块笔记 '+i)}
 const restored=new NotesStore(memory(),a.sourceFiles);assert.equal(restored.import(s.export()),2);
 assert.equal(restored.get(metas[0],1),'模块笔记 0');assert.equal(restored.get(metas[1],1),'模块笔记 1');
});
test('a mismatched note import is rejected before any existing note is changed',()=>{
 const s=new NotesStore(memory(),a.sourceFiles);s.save(meta,1,code[0],'原有笔记');const good=JSON.parse(s.export()).notes[0];const bad={...good,sha:'0'.repeat(40)};
 assert.throws(()=>s.import(JSON.stringify({version:1,notes:[{...good,text:'不应写入'},bad]})));assert.equal(s.get(meta,1),'原有笔记');
 assert.throws(()=>s.import(JSON.stringify({version:1,notes:[{...good,line:meta.lineCount+1}]})));
});
test('saving from two open readers does not overwrite notes on other lines',()=>{
 const storage=memory(),one=new NotesStore(storage,a.sourceFiles),two=new NotesStore(storage,a.sourceFiles);
 one.save(meta,1,code[0],'第一窗口');two.save(meta,2,code[1],'第二窗口');
 const fresh=new NotesStore(storage,a.sourceFiles);assert.equal(fresh.get(meta,1),'第一窗口');assert.equal(fresh.get(meta,2),'第二窗口');
 one.save(meta,1,code[0],'');assert.equal(new NotesStore(storage,a.sourceFiles).get(meta,2),'第二窗口');
});
test('notes for another pinned version are preserved; blocked browser storage still allows export',()=>{
 const storage=memory(),foreign={repo:meta.repo,sha:'0'.repeat(40),file:meta.file,line:1,text:'旧版'};storage.setItem(notesKey,JSON.stringify({version:1,notes:[foreign]}));const s=new NotesStore(storage,a.sourceFiles);s.save(meta,1,code[0],'新版');assert.equal(JSON.parse(storage.getItem(notesKey)).notes.length,2);
 const blocked=new NotesStore({getItem(){throw Error()},setItem(){throw Error()}},a.sourceFiles);assert.equal(blocked.save(meta,1,code[0],'可导出'),false);assert.equal(JSON.parse(blocked.export()).notes[0].text,'可导出');
});

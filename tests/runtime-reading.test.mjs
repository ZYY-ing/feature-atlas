import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {callPathsHtml} from '../app/call-path.js';
const a=JSON.parse(fs.readFileSync('features/ep/generated/atlas.json','utf8'));
const graph=id=>a.transitionPaths.find(p=>p.id===id);
const scene=id=>a.scenes.find(s=>s.id===id);
const startIds=new Set(['startup-registration','registration-groups','groups-factory','factory-placement','placement-setup','setup-weights','weights-batch-context','context-select','select-context-active']);

test('STAIR module exposes the layer algorithm between planner entry and plan return',()=>{
 const n=a.nodes.find(n=>n.id==='policy'),incoming=graph('eplb-worker-policy'),outgoing=graph('eplb-policy-transfer');
 assert.equal(n.symbol,'StairEplbPolicy.plan_layer');
 assert.equal(incoming.nodes.at(-1).definition.symbol,n.symbol);
 assert.equal(outgoing.nodes[0].definition.symbol,n.symbol);
 assert.ok(incoming.edges.some(e=>e.sources.some(s=>s.code.includes('layer_plan = cls.plan_layer('))));
 assert.match(n.evidence.code,/cls\.incremental_replica_candidates\(/);
 assert.match(n.evidence.code,/cls\.lpt_placement\(/);
 assert.match(n.evidence.code,/predicted_imbalance\.p95_ratio > current_imbalance\.p95_ratio/);
 assert.ok(n.sources.some(s=>s.code.includes('candidate[receiver] += 1')&&s.code.includes('candidate[donor] -= 1')));
 assert.ok(n.sources.some(s=>s.code.includes('updated_risks = updated_means + z_score * np.sqrt(updated_variances)')));
 assert.ok(n.sources.some(s=>s.code.includes('return PlacementPlan(placement, sources, source_slots)')));
 assert.ok(outgoing.edges.some(e=>e.sources.some(s=>s.code.includes('return StairPlan('))));
});
test('all runtime scene edges have source-backed circles and reachable call maps',()=>{
 for(const id of ['forward','routed','routing','comm','eplb','offload']){
  const s=scene(id);
  for(const view of s.variants?Object.values(s.variants):[s]){
   assert.ok(view.connectors.some(c=>!c.from&&c.to===view.ids[0]),id);
   for(const [from,to] of view.edges)assert.ok(view.connectors.some(c=>c.from===from&&c.to===to),id+': missing '+from+'>'+to);
   for(const c of view.connectors){const p=graph(c.path);assert.ok(p);assert.equal(p.boundary.to,c.to);if(c.from)assert.equal(p.boundary.from,c.from);assert.ok(p.scope.includes('MRv2'));
    const reached=new Set([p.nodes[0].id]);for(let i=0;i<p.nodes.length;i++)for(const e of p.edges)if(reached.has(e.from))reached.add(e.to);assert.equal(reached.size,p.nodes.length,p.id);
   }
  }
 }
});
test('new runtime source windows reuse references instead of repeating previous call bodies',()=>{
 for(const p of a.transitionPaths.filter(p=>!startIds.has(p.id))){
  const shown=[];callPathsHtml([p],{render:e=>{shown.push(e);return ''}});
  for(let i=0;i<shown.length;i++)for(let j=i+1;j<shown.length;j++){
   const x=shown[i],y=shown[j];if(x.sourceKey===y.sourceKey)assert.ok(Math.min(x.end,y.end)-Math.max(x.start,y.start)+1<3,p.id+': overlapping source windows');
  }
 }
});
test('router re-enters the upstream template and uses Ascend mapping without rebuilding deployment',()=>{
 const top=graph('router-topk-entry');assert.ok(top.nodes.some(n=>n.definition.symbol==='BaseRouter._select_experts'));assert.ok(top.nodes.some(n=>n.definition.symbol==='AscendFusedTopKRouter._compute_routing'));assert.ok(top.nodes.some(n=>n.definition.symbol==='AscendGroupedTopKRouter._compute_routing'));
 const mapping=graph('router-eplb-mapping');assert.ok(mapping.edges.some(e=>e.sources.some(s=>s.code.includes('MethodType(_ascend_apply_eplb_mapping'))));
 assert.equal(mapping.nodes.filter(n=>n.inspection).length,2);
 const view=scene('routing');assert.ok(!view.ids.includes('placement'));assert.equal(view.ids.at(-1),'route-target');
 const target=graph('physical-id-dispatch');assert.equal(target.nodes.length,3);
 assert.ok(target.nodes.every(n=>!['AscendUnquantizedFusedMoEMethod.apply','MoECommMethod.fused_experts','TokenDispatcherWithAll2AllV._preprocess'].includes(n.definition.symbol)));
 const call=target.nodes.at(-1).sources.find(s=>s.code.includes('self.quant_method.apply('));assert.ok(call);assert.match(call.file,/routed_experts.py$/);assert.match(target.description,/同|接续/);
 const entry=graph('router-quant').edges.flatMap(e=>e.sources).find(s=>s.code.includes('self.quant_method.apply('));assert.equal(call.sourceKey,entry.sourceKey);assert.ok(call.start<=640&&call.end>=640);
 const next=graph('quant-comm');assert.equal(next.nodes[0].definition.symbol,'AscendUnquantizedFusedMoEMethod.apply');assert.match(next.description,/:640/);assert.ok(next.edges.flatMap(e=>e.sources).some(s=>s.code.includes('return moe_comm_method.fused_experts(')));
});
test('communication children start inside fused_experts and backend preparation/restoration remain on the trunk',()=>{
 for(const [key,b] of Object.entries(scene('comm').variants).filter(([key])=>key!=='FUSED_MC2')){
  assert.equal(b.ids[0],'comm');assert.equal(b.ids.at(-1),'comm-result');assert.ok(!b.ids.some(id=>['prepare','allgather','mc2','router','finalize'].includes(id)));
  const entry=graph(b.connectors[0].path);assert.equal(entry.nodes[0].definition.symbol,'MoECommMethod.fused_experts');assert.equal(entry.boundary.fromView,'routed');
  const p=graph(b.connectors[1].path),refs=p.edges.flatMap(e=>e.sources);assert.ok(refs.some(s=>s.code.includes('self.token_dispatcher.token_dispatch(')),key);
  for(const c of b.connectors)assert.ok(graph(c.path).nodes.every(n=>!['AscendRoutedExperts.forward_impl','AscendUnquantizedFusedMoEMethod.apply','MoECommMethod.prepare','MoECommMethod.finalize'].includes(n.definition.symbol)),c.path);
  const trunk=scene('routed').variants[key];const prep=graph(trunk.connectors[0].path),fin=graph(trunk.connectors.find(c=>c.from==='load'&&c.to==='finalize').path);
  assert.ok(prep.edges.some(e=>e.sources.some(s=>s.code.includes('moe_comm_method.prepare('))));assert.ok(fin.edges.some(e=>e.sources.some(s=>s.code.includes('moe_comm_method.finalize('))));
  assert.ok(graph(b.connectors.at(-1).path).edges.some(e=>e.sources.some(s=>s.code.includes('return FusedExpertsResult('))));
  const mlp=graph(b.connectors[3].path);assert.ok(mlp.nodes.some(n=>n.definition.symbol==='AscendUnquantizedFusedMoEMethod.apply_gmm1'));assert.ok(mlp.nodes.some(n=>n.definition.symbol==='AscendUnquantizedFusedMoEMethod.apply_gmm2'));assert.ok(mlp.edges.some(e=>e.sources.some(s=>s.code.includes('combine_metadata=token_dispatch_output.combine_metadata'))));
 }
 assert.ok(!scene('routed').drills.prepare&&!scene('routed').drills.finalize);assert.ok(!a.scenes.some(s=>['comm-prepare','comm-finalize'].includes(s.id)));
 for(const [key,b] of Object.entries(scene('routed').variants)){assert.deepEqual(b.ids,['prepare','router','quant','comm','load','finalize']);const skip=graph(b.connectors.find(c=>c.from==='comm'&&c.to==='finalize').path);assert.equal(skip.boundary.from,'comm');assert.ok(skip.nodes.every(n=>n.definition.symbol!=='AscendEplbLayerState.record_load'));}
 assert.ok(graph('allgather-prepare-entry').nodes.some(n=>n.definition.symbol==='_maybe_all_gather_and_maybe_unpad_impl'));
 assert.ok(graph('allgather-combine-finalize').nodes.some(n=>n.definition.symbol==='_maybe_pad_and_reduce_impl'));
 for(const b of Object.values(scene('routed').variants)){
  const prep=graph(b.connectors[0].path),fin=graph(b.connectors.find(c=>c.from==='load'&&c.to==='finalize').path);
  for(const p of [prep,fin]){assert.ok(p.nodes.some(n=>n.type==='decision'),p.id);assert.ok(p.edges.some(e=>e.kind==='conditional'),p.id);}
 }
});
test('fusion and shared work keep their conditional, non-sequential contracts',()=>{
 const b=scene('comm').variants.FUSED_MC2;assert.ok(!b.ids.includes('mlp'));assert.equal(b.connectors.length,2);
 for(const c of b.connectors)assert.ok(graph(c.path).nodes.every(n=>n.definition.symbol!=='apply_moe_mlp'));
 const fused=graph('fused-mc2-finalize');assert.ok(fused.nodes.some(n=>n.title==='dispatch_ffn_combine'));assert.ok(fused.nodes.some(n=>n.definition.symbol==='FusedMC2CommImpl._apply_cann_mega_moe'));
 const shared=graph('runner-shared-entry');assert.ok(graph('input-forward-entry').nodes.some(n=>n.sources.some(s=>s.code.includes('ascend_moe_forward_shared_sp'))));assert.ok([...shared.edges.flatMap(e=>e.sources),...shared.nodes.flatMap(n=>n.sources)].some(s=>s.code.includes('milestones.routed_combine_start')));
 const skip=graph('comm-finalize-no-eplb');assert.ok(skip.nodes.every(n=>n.definition.symbol!=='AscendEplbLayerState.record_load'));
});
test('overview connects layout, feedback and the mutually exclusive offload alternative',()=>{
 const overview=scene('overview');
 for(const [from,to] of [['runner','control'],['control','runner'],['offload-check','runner']])assert.ok(overview.edges.some(e=>e[0]===from&&e[1]===to));
 assert.match(overview.edges.find(e=>e[0]==='offload-check')[2],/EP1/);
 const text=JSON.stringify(overview.lesson.relatedFeatures);assert.match(text,/Prepare\/Finalize/);assert.match(text,/record_load/);assert.match(text,/互斥/);
});

test('deployment remains independent and execution hierarchy has one per-layer entry',()=>{
 assert.equal(scene('init').connectors.length,6);assert.equal(scene('batch').parent,'overview');
 assert.equal(scene('forward').parent,'batch');assert.equal(scene('routed').parent,'forward');
 for(const id of ['routing','comm'])assert.equal(scene(id).parent,'routed');
 assert.ok(!scene('batch').ids.includes('routed'));assert.equal(scene('forward').ids.filter(id=>id==='routed').length,1);
 assert.equal(scene('batch').drills['batch-model'],'forward');
 assert.equal(scene('batch').connectors[0].path,'weights-batch-context');
 for(const [from,to] of scene('batch').edges){const c=scene('batch').connectors.find(c=>c.from===from&&c.to===to);assert.ok(c);assert.equal(graph(c.path).boundary.to,to);}
});
test('optional feature insertion points preserve layout, feedback and configuration boundaries',()=>{
 assert.match(JSON.stringify(scene('batch').attachments),/模型前设置采样资格/);
 assert.match(JSON.stringify(scene('routed').attachments.prepare),/AllGather 在 Router 前/);
 assert.match(JSON.stringify(scene('routed').attachments.router),/已提交物理副本/);
 assert.match(JSON.stringify(scene('routed').attachments.finalize),/避免重复/);
 const bridge=graph('weights-batch-context');assert.ok(bridge.edges.some(e=>e.sources.some(s=>s.code.includes('self.eplb.prepare_forward('))));
 assert.ok(!scene('batch').ids.some(id=>['rebalance','transfer','commit','residency'].includes(id)));
 assert.ok(!scene('routed').ids.includes('residency'));
});

test('SP uses the decoder RS path and metadata never chunks hidden states again',()=>{
 assert.ok(!a.scenes.some(s=>s.id==='sp'));const entry=graph('context-moe-entry');const refs=entry.edges.flatMap(e=>e.sources);assert.ok(entry.nodes.some(n=>n.type==='decision'&&n.title.includes('SP')));
 assert.ok(refs.some(s=>s.code.includes('tensor_model_parallel_reduce_scatter(hidden_states, 0)')));
 assert.ok(refs.some(s=>s.code.includes('sequence_parallel_chunk(residual)')));
 const meta=graph('forward-entry-routed');assert.ok(meta.nodes.some(n=>n.definition.symbol==='DPMetadata.sp_local_sizes'));
 assert.ok(entry.edges.some(e=>e.sources.some(s=>s.code.includes('already_sequence_parallel=True'))));assert.ok(meta.nodes.some(n=>n.title==='存在 DPMetadata？'));assert.ok(meta.edges.some(e=>e.sources.some(s=>s.code.includes('else nullcontext()'))));
 assert.ok(graph('allgather-prepare-entry').nodes.some(n=>n.definition.symbol==='_maybe_all_gather_and_maybe_unpad_impl'));
 assert.ok(graph('allgather-combine-finalize').nodes.some(n=>n.definition.symbol==='_maybe_pad_and_reduce_impl'));
});
test('EPLB distinguishes layer recording, later stage hooks, events and the real commit mismatch',()=>{
 const after=graph('eplb-record-step');assert.ok(after.edges.some(e=>e.kind==='callback'));assert.ok(after.nodes.some(n=>n.definition.symbol==='EPLBController.step'));
 const publish=graph('eplb-rearrange-worker');assert.ok(publish.edges.some(e=>e.kind==='flow'&&e.sources.some(s=>s.code.includes('rearrange_event.record()'))));
 const mismatch=graph('eplb-transfer-commit');assert.ok(mismatch.nodes.some(n=>n.definition.symbol==='EplbModelState._move_to_workspace'));
 assert.ok(mismatch.edges.some(e=>e.kind==='compatibility'));
 const upstream=Object.values(a.sourceFiles).find(s=>s.repo==='vllm-project/vllm'&&s.file==='vllm/distributed/eplb/eplb_state.py');
 const code=JSON.parse(fs.readFileSync('features/ep/generated/'+upstream.url)).code;assert.ok(!/^def _move_to_workspace\(/m.test(code));assert.match(code,/    def _move_to_workspace\(/);
 const refresh=graph('eplb-commit-lookup');assert.ok(refresh.edges.some(e=>e.kind==='compatibility'));assert.ok(refresh.nodes.some(n=>n.definition.symbol==='AscendEplbLayerState.refresh_expert_replica_routing_table'));
});
test('Offload has a real construction binding and distinct resident and full-pool paths',()=>{
 const bind=graph('offload-check-attach');assert.ok(bind.nodes.some(n=>n.definition.symbol==='expert_offload_weights'));
 const get=graph('offload-router-residency');assert.ok(get.nodes.some(n=>n.definition.symbol==='ExpertOffloadMoEMethod.apply'));
 const execute=graph('offload-residency-exec');assert.ok(execute.nodes.some(n=>n.definition.symbol==='FullExpertPool.load_layer'));assert.ok(execute.nodes.some(n=>n.definition.symbol==='AscendFusedMoEMethod.apply'));
 assert.ok(execute.nodes.every(n=>n.definition.symbol!=='AscendUnquantizedFusedMoEMethod.apply'));
 const restore=graph('offload-exec-restore');assert.ok(restore.edges.some(e=>e.sources.some(s=>s.code.includes('_EXTRA_CTX.moe_comm_method = original_comm'))));
 const execution=a.nodes.find(n=>n.id==='offload-exec'),finalize=a.nodes.find(n=>n.id==='offload-restore');
 const executionEntry=execute.nodes.find(n=>n.terminal);
 assert.equal(executionEntry.definition.symbol,execution.symbol);assert.equal(restore.nodes[0].definition.symbol,execution.symbol);
 assert.match(execution.evidence.code,/return self\.quant_method\.apply\(/);assert.ok(!executionEntry.sources.some(s=>s.code.includes('return self.quant_method.apply(')));
 assert.equal(restore.nodes.at(-1).definition.symbol,finalize.symbol);assert.equal(finalize.symbol,'MoECommMethod.finalize');
 assert.match(finalize.evidence.code,/self\.prepare_finalize\.finalize\(/);
 const cleanup=restore.nodes.findIndex(n=>n.definition.symbol==='ExpertOffloadMoEMethod.apply'),caller=restore.nodes.findIndex(n=>n.definition.symbol==='AscendRoutedExperts.forward_impl');assert.ok(cleanup>0&&caller>cleanup&&caller<restore.nodes.length-1);
});
test('each feature relation map locates its MoE hook without claiming a serial all-feature run',()=>{
 for(const id of ['eplb','offload']){assert.ok(scene(id).integration.stages.length>=4);assert.ok(scene(id).integration.caption);}
 assert.ok(scene('forward').integration.parallel);assert.match(scene('offload').integration.caption,/不能叠加/);
 assert.match(scene('eplb').integration.stages.flat().join(' '),/挂点存在差异/);
});

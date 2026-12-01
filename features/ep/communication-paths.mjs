import {A,C,S,L,K,path,edge} from './trace-kit.mjs';
import {files as f,refs as r,runtimeScope} from './forward-paths.mjs';
const P=(id,title,from,to,input,output,steps,opt={})=>path(id,title,from,to,input,output,steps,{scope:runtimeScope,...opt});
const collective=A('vllm_ascend/ops/fused_moe/moe_utils.py','async_all_to_all');
const gatherImpl=A('vllm_ascend/ops/register_custom_ops.py','_maybe_all_gather_and_maybe_unpad_impl');
const reduceImpl=A('vllm_ascend/ops/register_custom_ops.py','_maybe_pad_and_reduce_impl');
const staged=[
 {key:'ALLTOALL',label:'All-to-All',prepare:'prepare',dispatch:'alltoall',combine:'combine',cls:'AlltoAllCommImpl',pf:'PrepareAndFinalizeWithAll2All',dp:'TokenDispatcherWithAll2AllV'},
 {key:'ALLGATHER',label:'AllGather',prepare:'allgather',dispatch:'ag-dispatch',combine:'ag-combine',cls:'AllGatherCommImpl',pf:'PrepareAndFinalizeWithAllGather',dp:'TokenDispatcherWithAllGather'},
 {key:'MC2',label:'MC2',prepare:'mc2',dispatch:'mc2-dispatch',combine:'mc2-combine',cls:'MC2CommImpl',pf:'PrepareAndFinalizeWithMC2',dp:'TokenDispatcherWithMC2'}
];
const paths=[],connectors={},prepareConnectors={},finalizeConnectors={};
const resultType=A(f.comm,'FusedExpertsResult');
const resultContract={...resultType,scope:undefined,within:undefined,anchor:'class FusedExpertsResult:',lines:12,before:0};
const resultTerminal=()=>K(resultContract,'本段在执行结果返回处结束；父图继续可选负载记录，再进入 Finalize。',[S(resultContract,'返回的数据契约','result'),L(C(r.routed,'fused_experts_results: FusedExpertsResult = self.quant_method.apply(',8,0),'父图接收同一次 apply 返回值的位置','resume')],{type:'state',title:'返回父图：FusedExpertsResult'});
const result=C(r.fused,'return FusedExpertsResult(',12,0);
const finalCall=C(r.routed,'routed_out = _EXTRA_CTX.moe_comm_method.finalize(',5,1);
const finalInterface=K(r.finalize,'分发到创建实例时保存的 Prepare/Finalize 对象。',[S(C(r.finalize,'hidden_states = self.prepare_finalize.finalize(',2,1))],{kind:'dispatch'});
const mlpEntry=K(r.mlp,'通信返回后，按接收的专家行分组执行 MLP。',[S(C(r.mlp,'if quant_method.supports_fused_activation(',8,0),'MLP 方案分发','result')]);
function pfTerminal(b){
 const ref=A(f.pf,b.pf+'.prepare');
 if(b.key==='ALLGATHER')return K(ref,'SP 使用 EP 收集；非 SP 走 DP 路径。',[S(C(ref,'if self._use_ep_sequence_parallel():',4,0),'后端准备入口','result'),L(A(f.pf,b.pf+'._prepare_with_dp_group'),'非 SP 的 DP 分支')]);
 if(b.key==='MC2')return K(ref,'SP 输入只补本地 shard 并保持有效 mask，不二次切片。',[S(C(ref,'if self.replace_allreduce:',12,1),'SP 局部 padding/mask','implementation'),S(C(ref,'return MoEPrepareOutput(',7,0),'准备结果','result')]);
 return K(ref,'SP 输入已由模型分片，跳过普通路径的再切分。',[S(C(ref,'self.replace_allreduce = replace_allreduce',6,0),'SP 布局标志','implementation'),S(C(ref,'return MoEPrepareOutput(',7,0),'准备结果','result')]);
}
function prepareEnd(b){
 if(b.key!=='ALLGATHER')return [pfTerminal(b)];
 const ref=A(f.pf,b.pf+'.prepare'),ep=A(f.pf,b.pf+'._prepare_with_ep_group');
 return [K(ref,'SP 使用 EP 准备分支；非 SP 入口单独提供固定源码链接。',[S(C(ref,'return self._prepare_with_ep_group(',1,1)),L(A(f.pf,b.pf+'._prepare_with_dp_group'),'非 SP 准备路径')]),
 K(ep,'X 与 logits 各调用同一 EP 收集算子，返回聚合输入。',[S(C(ep,'hidden_states = torch.ops.vllm.maybe_all_gather_and_maybe_unpad(',2,0)),L({repo:'ascend',file:'vllm_ascend/ops/register_custom_ops.py',symbol:'SP gather operator registration',anchor:'op_func=_maybe_all_gather_and_maybe_unpad_impl,',lines:3,before:1},'注册到平台实现','prior')],{kind:'dispatch'}),
 K(gatherImpl,'按本批 SP 来源尺寸 pad、EP AllGather 并去除补齐；本例四个 rank 的有效行组成 a～d。',[S(C(gatherImpl,'x = ep_group.all_gather(x, 0)',14,2),'EP 收集与来源边界','implementation'),S(C(gatherImpl,'return x',1,0),'返回聚合输入','result')])];
}
for(const b of staged){
 const key=b.key.toLowerCase(),dispatch=A(f.dispatch,b.dp+'.token_dispatch'),combine=A(f.dispatch,b.dp+'.token_combine');
 const pf=A(f.pf,b.pf+'.prepare'),pfFinal=A(f.pf,b.pf+'.finalize');
 const registered=L(A(f.comm,b.cls+'._get_token_dispatcher'),'初始化时创建的 Dispatcher','prior');
 const pfRegistered=L(A(f.comm,b.cls+'._get_prepare_finalize'),'初始化时创建的 Prepare/Finalize','prior');
 const startId=key+'-prepare-entry';
 paths.push(P(startId,'RoutedExperts → '+b.label+' Prepare','routed','prepare','本地 X/logits 与本批已绑定通信实例','后端 Prepare 返回；父图接着执行 Router / Top-K',[
  K(r.routed,'Prepare 发生在 Top-K 和专家执行之前。',[S(C(r.routed,'prepare_output = moe_comm_method.prepare(',8,1))]),
  K(r.prepare,'通过实例保存的 prepare_finalize 分发。',[S(C(r.prepare,'return self.prepare_finalize.prepare(',6,0)),pfRegistered],{kind:'dispatch'}),...prepareEnd(b)
 ],{boundary:{fromView:'forward'},description:'主干的 Prepare 阶段，发生在 Top-K 和 fused_experts 之前。准备结果返回后，沿父图继续 Router；这里不是从专家执行入口倒回 Prepare。'}));
 prepareConnectors[b.key]=[{path:startId,to:'prepare',caption:'父图 Prepare 的后端实现'}];
 const entryId=key+'-execution-entry';
 paths.push(P(entryId,'承接父图 → '+b.label+' 执行入口','comm','comm','父图已经通过 apply 进入的同一次 fused_experts','当前后端的 Dispatch / MLP / Combine 编排',[
  K(r.fused,'已到达父图中的同一个 fused_experts；下一圆点进入本后端 Dispatcher。',[S(C(r.fused,'def fused_experts(',6,0),'本段执行入口','result'),L(C(r.apply,'return moe_comm_method.fused_experts(',19,0),'父图已展示的调用点','prior')])
 ],{boundary:{fromView:'routed'},description:'接续“专家计算方法 → 通信与专家执行”到达的同一次 MoECommMethod.fused_experts。Prepare 与 Top-K 已完成，不在本子图重放。'}));
 const dispatchId=key+'-execution-dispatch';
 const beforeDispatch=[
  K(r.fused,'typed 路由输入进入具体 Dispatcher。',[S(C(r.fused,'token_dispatch_output = self.token_dispatcher.token_dispatch(',1,3)),registered],{kind:'dispatch'}),
  K(dispatch,'进入当前后端的 Token 分发。',[S(dispatch,'Dispatcher 入口','result')])
 ];
 paths.push(P(dispatchId,b.label+' 执行入口 → Dispatch','comm',b.dispatch,'已准备的 X、Top-K 与专家执行输入','当前后端的 Token 分发入口',beforeDispatch,{description:'从 fused_experts 的 token_dispatch 调用点继续；Dispatcher 对象在部署时已按后端绑定。'}));
 const dispatchMlpId=key+'-dispatch-mlp';
 let middle;
 if(b.key==='ALLTOALL'){
  const pre=A(f.dispatch,b.dp+'._dispatch_preprocess'),post=A(f.dispatch,b.dp+'._dispatch_postprocess');
  middle=[
   K(dispatch,'先按目的专家整理输入和收发数量。',[S(C(dispatch,') = self._dispatch_preprocess(hidden_states, topk_ids)',1,9))]),
   K(pre,'先排 Token，再等待本次 split 元数据就绪；随后返回。',[S(C(pre,'permutated_local_input_tokens, reversed_local_input_permutation_mapping = torch_npu.npu_moe_token_permute(',5,0),'Token 排列','implementation'),S(C(pre,'splits_copy_done.synchronize()',7,0),'等待 split 并保留本次副本','implementation'),L(A(f.dispatch,b.dp+'._preprocess'),'各 rank/专家收发计数')],{kind:'return',label:'返回 token_dispatch'}),
   K(C(dispatch,'_, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(',3,0),'主 Token 数据按 output_splits / input_splits 交换。',[S(C(dispatch,'_, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(',3,0))],{type:'state',title:'Dispatch：交换本批 Token'}),
   K(collective,'调用分组的异步 all_to_all_single。',[S(C(collective,'handle = dist.all_to_all_single(',9,0,{occurrence:'last'}),'collective 与 handle','implementation')],{kind:'return',label:'返回 handle'}),
   K(C(dispatch,'permute1_ep_all_to_all_handle.wait()',2,0),'等待本次交换完成，进入接收后排序。',[S(C(dispatch,'permute1_ep_all_to_all_handle.wait()',2,0),'等待完成','implementation'),S(C(dispatch,'self._dispatch_postprocess(',7,0))],{type:'state',title:'Dispatch：接收后处理'}),
   K(post,'收到的行按本地专家重排，再返回原来的执行器。',[S(C(post,'global_input_tokens, reversed_global_input_permutation_mapping = torch_npu.npu_moe_token_permute(',3,1),'接收行按本地专家重排','implementation'),S(C(post,'return global_input_tokens, dynamic_scale_after_all2all, reversed_global_input_permutation_mapping',1,0),'返回排序结果','result')],{kind:'return',label:'经 Dispatcher 返回执行器'})
  ];
 }else if(b.key==='MC2'){
  const kwargs=A(f.dispatch,b.dp+'.get_dispatch_mc2_kwargs');
  middle=[K(dispatch,'构造设备 MoE 分发算子的关键参数。',[S(C(dispatch,'kwargs_mc2 = self.get_dispatch_mc2_kwargs(',1,1))]),
   K(kwargs,'携带 EP 组、world size、rank、mask 与量化契约。',[S(C(kwargs,'"group_ep": self.moe_all_to_all_group_name,',4,1),'EP 元数据','implementation'),S(C(kwargs,'return kwargs_mc2',1,0),'返回参数','result')],{kind:'return'}),
   K(C(dispatch,'output = torch_npu.npu_moe_distribute_dispatch_v2(',1,0),'设备算子返回展开后的行、本地分组计数和配对 Combine 元数据。',[S(C(dispatch,'output = torch_npu.npu_moe_distribute_dispatch_v2(',12,0),'设备算子与返回布局','implementation'),S(C(dispatch,'return MoETokenDispatchOutput(',6,1),'交回分组结果','result')],{type:'operation',title:'MC2 Dispatch 设备算子',kind:'return'})];
 }else{
  middle=[K(dispatch,'聚合输入只挑本地专家的任务，并在本卡按专家组织；此处不再跨卡 AllGather。',[
   S(C(dispatch,'if expert_map is not None:',6,0),'本地专家 mask 与区间','implementation'),
   S(C(dispatch,'sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale = DeviceOperator.npu_moe_init_routing(',14,0),'本地专家重排','implementation'),
   S(C(dispatch,'return MoETokenDispatchOutput(',6,1),'返回本地专家分组','result')
  ],{kind:'return',label:'返回执行器'})];
 }
 paths.push(P(dispatchMlpId,b.label+' Dispatch → Grouped MLP',b.dispatch,'mlp','路由任务与配对通信输入','按本地专家分组的 MoEMlpComputeInput',[
  ...middle,
  K(C(r.fused,'mlp_compute_input = build_mlp_compute_input(',6,0),'使用同次 Dispatch 的 group_list、scale 和 metadata。',[
   S(C(r.fused,'mlp_compute_input = build_mlp_compute_input(',6,0),'构造本次 MLP 输入','implementation'),
   S(C(r.fused,'mlp_output, before_gmm2_evt = apply_moe_mlp(',1,1))
  ],{type:'state',title:'回到 fused_experts：调用 MLP'}),mlpEntry
 ]));
 const gmm1=A(f.routed,'AscendUnquantizedFusedMoEMethod.apply_gmm1'),gmm2=A(f.routed,'AscendUnquantizedFusedMoEMethod.apply_gmm2');
 const act=A(f.mlp,'_unified_apply_activation'),actQuant=A(f.routed,'AscendUnquantizedFusedMoEMethod.apply_act_quant');
 const mlpCombineId=key+'-mlp-combine';
 paths.push(P(mlpCombineId,b.label+' MLP → Combine','mlp',b.combine,'分组输入、专家权重、分组计数','本地专家输出交给同后端的 Combine',[
  K(r.mlp,'未量化方法 supports_fused_activation=False，使用分开的 GMM/激活。',[S(C(r.mlp,'hidden_states = quant_method.apply_gmm1(',1,1)),L(A(f.routed,'AscendUnquantizedFusedMoEMethod.supports_fused_activation'),'示例的能力标记','prior')],{kind:'dispatch'}),
  K(gmm1,'GMM1 一次计算 Gate/Up。',[S(C(gmm1,'gate_up_out = torch_npu.npu_grouped_matmul(',10,0),'GMM1 算子','implementation'),S(C(gmm1,'return gate_up_out',1,0),'返回 Gate/Up','result')],{kind:'return'}),
  K(C(r.mlp,'hidden_states = _unified_apply_activation(',1,0),'回到 MLP 编排，执行激活。',[S(C(r.mlp,'hidden_states = _unified_apply_activation(',1,0))],{type:'state',title:'GMM1 返回：激活'}),
  K(act,'示例使用 SwiGLU；其他 activation 走本函数相应分支。',[S(C(act,'hidden_states = torch_npu.npu_swiglu(hidden_states)',3,0),'SwiGLU 与返回','result')],{kind:'return'}),
  K(C(r.mlp,'hidden_states, act_out_scale = quant_method.apply_act_quant(',1,0),'激活后调用对应方法的缩放/量化 hook。',[S(C(r.mlp,'hidden_states, act_out_scale = quant_method.apply_act_quant(',1,0))],{type:'state',title:'激活后处理',kind:'dispatch'}),
  K(actQuant,'此未量化示例保留激活 dtype；有 topk_scales 时应用缩放。',[S(C(actQuant,'if mlp_compute_input.topk_scales is not None:',3,1),'缩放并返回','result')],{kind:'return'}),
  K(C(r.mlp,'hidden_states = quant_method.apply_gmm2(',2,1),'记录可选里程碑后执行 Down。',[S(C(r.mlp,'hidden_states = quant_method.apply_gmm2(',2,1))],{type:'state',title:'调用 GMM2',kind:'dispatch'}),
  K(gmm2,'GMM2 计算本地专家输出。',[S(C(gmm2,'hidden_states = torch_npu.npu_grouped_matmul(',10,0),'GMM2 算子','implementation'),S(C(gmm2,'return hidden_states',1,0),'返回输出','result')],{kind:'return',label:'经 apply_moe_mlp 返回'}),
  K(C(r.fused,'routed_out = self.token_dispatcher.token_combine(',4,1),'同次 Dispatch 的 combine_metadata 必须配对使用。',[S(C(r.fused,'routed_out = self.token_dispatcher.token_combine(',4,1)),registered],{type:'state',title:'回到 fused_experts：Combine',kind:'dispatch'}),
  K(combine,'进入该后端的回程 / 还原。',[S(combine,'Combine 入口','result')])
 ]));
 const combineFinalId=key+'-combine-finalize';
 let combineSteps;
 if(b.key==='ALLTOALL'){
  const post=A(f.dispatch,b.dp+'._combine_postprocess');
  combineSteps=[K(combine,'撤销接收端排列，再用交换方向相反的 split 归还来源。',[S(C(combine,'hidden_states = self._combine_preprocess(',1,1),'回程预处理','implementation'),L(A(f.dispatch,b.dp+'._combine_preprocess'),'预处理实现'),S(C(combine,'_, permutated_local_input_tokens, handle = async_all_to_all(',6,0))]),
   K(collective,'回程发送本地专家输出。',[S(C(collective,'handle = dist.all_to_all_single(',9,0,{occurrence:'last'}),'交换并返回 handle','result')],{kind:'return'}),
   K(C(combine,'handle.wait()',2,0),'等待回程并恢复来源 Token。',[S(C(combine,'handle.wait()',2,0),'等待回程','implementation'),S(C(combine,'output = self._combine_postprocess(',1,1))],{type:'state',title:'Combine：来源顺序恢复'}),
   K(post,'按本批恢复索引和 Top-K 权重合并。',[S(C(post,'output = torch_npu.npu_moe_token_unpermute(',6,0),'按恢复索引与路由权重合并','implementation'),S(C(post,'return output',1,1),'返回来源输出','result')],{kind:'return',label:'经 Dispatcher 返回'})];
 }else if(b.key==='MC2'){
  combineSteps=[K(combine,'读取 Dispatch 配对的接收计数、assist info、Top-K 和 mask。',[S(C(combine,'kwargs_mc2 = self.get_combine_mc_kwargs(',5,0),'MC2 Combine 算子与返回','result'),L(A(f.dispatch,b.dp+'.get_combine_mc_kwargs'),'算子元数据构造')],{kind:'return'})];
 }else combineSteps=[K(combine,'先在本卡撤销专家排列，得到本卡对聚合 Token 的贡献。',[S(C(combine,'final_hidden_states = DeviceOperator.npu_moe_token_unpermute(',6,0),'本卡 unpermute','implementation'),S(C(combine,'return final_hidden_states',1,1),'返回本卡贡献','result')],{kind:'return'})];
 const finalSteps=[K(r.routed,'专家执行已经返回，有 MRv2 state 时记录负载；随后调用同一实例的 Finalize。',[L(C(r.routed,'eplb_state.record_load(',9,0),'此前可选的负载记录','prior'),S(finalCall)]),finalInterface];
 let endSteps;
 if(b.key==='ALLGATHER')endSteps=[K(pfFinal,'SP 后端经 EP 方向归约并重新分片。',[S(C(pfFinal,'if self._use_ep_sequence_parallel():',4,0),'分支','implementation'),S(C(pfFinal,'return self._finalize_with_ep_group(hidden_states)',1,0))]),
  K(A(f.pf,b.pf+'._finalize_with_ep_group'),'调用注册的 SP 归约算子。',[S(C(A(f.pf,b.pf+'._finalize_with_ep_group'),'hidden_states = torch.ops.vllm.maybe_pad_and_reduce(',3,0)),L(reduceImpl,'EP ReduceScatter 实现')],{kind:'dispatch'}),
  K(reduceImpl,'对同一 Token 的各卡贡献求和，再按 Token 行分片。',[S(C(reduceImpl,'return ep_group.reduce_scatter(x, 0)',1,4,{occurrence:'first'}),'EP 归约算子边界','result')])];
 else if(b.key==='MC2')endSteps=[K(pfFinal,'SP 输入恢复原本地有效行；非 SP 委托 All2All 的 TP 恢复路径。',[S(C(pfFinal,'if self.replace_allreduce:',4,0),'配对恢复','result'),L(A(f.pf,'PrepareAndFinalizeWithAll2All.finalize'),'非 SP 的父类恢复路径')])];
 else endSteps=[K(pfFinal,'SP 跳过第二次 TP gather；非 SP 按保存的尺寸 gather 并去 pad。',[S(C(pfFinal,'if not self.replace_allreduce:',22,0),'条件恢复与返回','result')])];
 paths.push(P(combineFinalId,'执行结果返回后 → '+b.label+' Finalize','load','finalize','父图中已完成专家执行和可选记录的结果','按模型 / SP 契约恢复的 routed_out', [...finalSteps,...endSteps],{boundary:{fromView:'routed'},description:'接续父图 Finalize：fused_experts 已经返回，先经过可选负载记录，再执行后端恢复。Finalize 不属于 fused_experts 内部。'}));
 finalizeConnectors[b.key]=[{path:combineFinalId,to:'finalize',caption:'父图 Finalize 的后端实现'}];
 const combineReturnId=key+'-combine-return';
 paths.push(P(combineReturnId,b.label+' Combine → 返回执行结果',b.combine,'comm-result','本次专家输出与 Dispatch 配对的回程元数据','FusedExpertsResult；返回父图的可选负载记录 / Finalize',[
  ...combineSteps,K(r.fused,'Combine 返回后打包结果、计数和事件，沿 apply 返回调用者。',[S(result,'fused_experts 返回位置','result')],{kind:'return',label:'返回执行结果'}),resultTerminal()
 ],{description:'只展开 Combine 到 fused_experts 返回。本段结束后回到路由主线；不会在这里调用 Prepare 或重新进入 Router。'}));
 connectors[b.key]=[
  {path:entryId,to:'comm',caption:'承接父图 fused_experts'},
  {path:dispatchId,from:'comm',to:b.dispatch,caption:'执行入口到分发'},
  {path:dispatchMlpId,from:b.dispatch,to:'mlp',caption:'分发到专家计算'},
  {path:mlpCombineId,from:'mlp',to:b.combine,caption:'专家计算到回程'},
  {path:combineReturnId,from:b.combine,to:'comm-result',caption:'回程后返回父图'}
 ];
}
// FUSED_MC2 has its own override. Never route it through an ordinary MLP node.
const fusedStart=P('fused-mc2-entry','承接父图 → FUSED_MC2 执行入口','comm','fused','父图已通过 apply 进入的同一次 FusedMC2CommImpl.fused_experts','融合执行方法入口',[
 K(r.fusedMC2,'当前实例使用覆盖实现；Prepare 与 Top-K 已在父图完成。',[S(C(r.fusedMC2,'if self.enable_fused_mc2 == 1:',7,0),'融合后端入口','result'),L(C(r.apply,'return moe_comm_method.fused_experts(',19,0),'父图已展示的实例分发位置','prior')])
 ],{boundary:{fromView:'routed'},description:'接续父图的 FUSED_MC2 覆盖实现；本子图不回到 RoutedExperts 重放 Prepare 或 Router。'});
const mega=A(f.comm,'FusedMC2CommImpl._apply_cann_mega_moe');
const fusedFinal=P('fused-mc2-finalize','FUSED_MC2 → 返回执行结果','fused','comm-result','融合后端支持的权重格式与本批 Top-K','FusedExpertsResult；回到父图继续可选负载记录 / Finalize',[
 K(r.fusedMC2,'use_mega_moe 为真进入 CANN MegaMoE，否则进入 dispatch_ffn_combine。',[S(C(r.fusedMC2,'out, expert_tokens = self._apply_cann_mega_moe(',3,0),'MegaMoE 分支')]),
 K(mega,'融合算子内部完成通信和专家计算。',[S(C(mega,'out, expert_tokens = self.mega_moe(',15,0),'CANN 算子边界','implementation')],{kind:'return'}),
 K(C(r.fusedMC2,'return FusedExpertsResult(',4,0),'两种融合实现返回同一结果契约。',[S(C(r.fusedMC2,'return FusedExpertsResult(',4,0),'融合执行结果','result')],{type:'state',title:'融合方法返回',kind:'return',label:'返回执行结果'}),
 resultTerminal()
 ],{description:'融合实现内部完成 Dispatch / FFN / Combine 后返回结果；可选采样与配对 Finalize 仍在父图执行。'});
fusedFinal.nodes.push({id:'dispatch-ffn',row:1,slot:[4,3],definition:C(r.fusedMC2,'torch.ops._C_ascend.dispatch_ffn_combine(',18,0),purpose:'另一融合实现：设备内完成 Dispatch、FFN 与 Combine，不调用 apply_moe_mlp。',type:'operation',title:'dispatch_ffn_combine',sources:[r.fusedMC2]});
fusedFinal.nodes[1].slot=[1,3];
fusedFinal.edges[0].kind='conditional';fusedFinal.edges[0].label='use_mega_moe';
fusedFinal.edges.push(edge('n0','dispatch-ffn','另一融合分支','conditional',[S(C(r.fusedMC2,'if _EXTRA_CTX.use_mega_moe:',1,0),'融合方式判断','branch')]));
fusedFinal.edges.push(edge('dispatch-ffn','n2','返回融合结果','return',[S(C(r.fusedMC2,'torch.ops._C_ascend.dispatch_ffn_combine(',18,0),'融合算子','implementation')]));
paths.push(fusedStart,fusedFinal);
connectors.FUSED_MC2=[{path:'fused-mc2-entry',to:'fused',caption:'承接父图覆盖实现'},{path:'fused-mc2-finalize',from:'fused',to:'comm-result',caption:'融合结果返回父图'}];
// FUSED_MC2 uses the same MC2 Prepare/Finalize pair, outside its override.
for(const [table,key,id,title] of [[prepareConnectors,'MC2','fused-mc2-prepare-entry','RoutedExperts → FUSED_MC2 Prepare'],[finalizeConnectors,'MC2','fused-mc2-layout-finalize','执行结果返回后 → FUSED_MC2 Finalize']]){
 const original=paths.find(p=>p.id===table[key][0].path);
 paths.push({...original,id,title});table.FUSED_MC2=[{...table[key][0],path:id}];
}
const noLoadConnectors={};
for(const [backend,items] of Object.entries(finalizeConnectors)){
 const p=structuredClone(paths.find(p=>p.id===items[0].path));
 p.id=backend.toLowerCase().replaceAll('_','-')+'-finalize-no-eplb';
 p.title=backend+'：跳过负载记录 → Finalize';p.boundary.from='comm';
 p.description='专家结果已返回；未启用 EPLB 时跳过 record_load，直接进入同一后端的 Finalize。';
 p.nodes[0].purpose='没有 MRv2 state 时跳过采样，执行同一次 Finalize。';
 p.edges[0]=edge('n0','n1','跳过采样后调用','call',[S(C(r.routed,'eplb_state = self.router.eplb_state',2,0),'采样条件','implementation'),S(finalCall)]);
 paths.push(p);noLoadConnectors[backend]=[{path:p.id,from:'comm',to:'finalize',caption:'跳过采样，直接恢复',side:'left'}];
}
export const finalizeNoLoadConnectors=noLoadConnectors;
export const communicationPaths=paths;
export const communicationConnectors=connectors;
export const prepareBackendConnectors=prepareConnectors;
export const finalizeBackendConnectors=finalizeConnectors;

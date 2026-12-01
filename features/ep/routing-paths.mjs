import {A,V,C,S,L,K,path,edge} from './trace-kit.mjs';
import {files as f,refs as r,runtimeScope} from './forward-paths.mjs';
const base=V('vllm/model_executor/layers/fused_moe/router/base_router.py','BaseRouter._select_experts');
const fast=A('vllm_ascend/ops/fused_moe/router/fused_topk_router.py','AscendFusedTopKRouter._compute_routing');
const native=A('vllm_ascend/ops/fused_moe/router/grouped_topk_router.py','AscendGroupedTopKRouter._compute_routing');
const patch='vllm_ascend/patch/platform/patch_fused_moe.py';
const mapping=A(patch,'_ascend_apply_eplb_mapping');
const mapFile='vllm_ascend/ops/fused_moe/eplb.py';
const mapOp=A(mapFile,'map_to_physical_for_ascend');
const scope=runtimeScope+' Router 主路展示普通 softmax/sigmoid Top-K 和分组回退；vision/hash 特殊模型不展开。MRv2 使用 Router 副本表，不以 legacy log2phy 作为主路径。';
const P=(id,title,from,to,input,output,steps,opt={})=>path(id,title,from,to,input,output,steps,{scope,...opt});
const inherit=[L({repo:'ascend',file:fast.file,symbol:'AscendFusedTopKRouter inheritance',anchor:'class AscendFusedTopKRouter(',lines:2,before:0},'融合 Router 继承分组 Router','prior'),L({repo:'ascend',file:native.file,symbol:'AscendGroupedTopKRouter inheritance',anchor:'class AscendGroupedTopKRouter(',lines:2,before:0},'分组 Router 继承 BaseRouter','prior')];
const topk=P('router-topk-entry','准备后的输入 → Router Top-K','prepare','router','准备后的 hidden_states / router_logits','计算出的 Top-K weights / IDs（映射前，或融合核已映射）',[
 K(r.select,'self.router 沿继承链使用 BaseRouter 的选择模板。',[S(C(r.select,'topk_weights, topk_ids = self.router._select_experts(',5,1)),...inherit],{kind:'inheritance'}),
 K(base,'模板调用 Router 子类的 _compute_routing。',[S(C(base,'topk_weights, topk_ids = self._compute_routing(',3,1))],{kind:'dispatch'}),
 K(fast,'融合能力不满足时回退父类；普通支持路径使用 NPU gating Top-K。',[S(C(fast,'topk_weights, topk_ids, _ = torch_npu.npu_moe_gating_top_k(',14,0),'NPU Top-K 调用')],{kind:'flow',label:'普通融合 Top-K'}),
 K(C(fast,'return topk_weights, topk_ids',1,1,{occurrence:'last'}),'普通 Top-K 返回 weights 与 IDs。',[S(C(fast,'return topk_weights, topk_ids',1,1,{occurrence:'last'}),'返回本次选择结果','result')],{type:'operation',title:'NPU Top-K 返回'}),
 K(C(base,'topk_weights, topk_ids = self._compute_routing(',3,1),'结果回到 BaseRouter，下一步才进入映射钩子。',[L(C(base,'topk_weights, topk_ids = self._compute_routing(',3,0),'模板接收 Top-K（调用点见前一节点）','result')],{type:'state',title:'Top-K 结果交给映射阶段'})
 ],{boundary:{fromView:'routed'},description:'调用跨仓顺序是 AscendRoutedExperts → 上游 BaseRouter 模板 → Ascend Router 实现。主图保留普通融合算子与分组回退，设备算子内部不作为 Python 函数展开。'});
// Return edges are explicit; the device operation does not call BaseRouter.
topk.edges[3].kind='return';topk.edges[3].label='返回模板';
topk.nodes.push({id:'fallback',row:3,slot:[4,3],definition:native,purpose:'回退实现按 scoring 计算分数；需要分组时先选组，再 Top-K 和归一化。',type:'function',sources:[native]});
topk.nodes[3].slot=[1,3];
topk.edges.push(edge('n2','fallback','不支持融合：super','inheritance',[S(C(fast,'return super()._compute_routing(',6,1),'分组 Router 回退位置')]));
topk.edges.push(edge('fallback','n4','返回模板','return',[
 S(C(native,'if self.use_grouped_topk:',10,0),'分组选择','implementation'),
 L(A(native.file,'AscendGroupedTopKRouter._native_grouped_topk'),'组选择实现'),
 S(C(native,'topk_weights, topk_ids = topk_weights.topk(self.top_k, dim=-1)',8,0),'非分组选择及归一化','result')
]));

const pred1=C(mapping,'if getattr(self, "_use_gating_top_k_with_map", False):',1,0);
const pred2=C(mapping,'if eplb_state is None:',1,0);
const mapped=P('router-eplb-mapping','Top-K → MRv2 物理副本映射','router','mapping','Top-K IDs 与 Router 当前已提交副本表','未启用时保持 ID；启用时得到同一逻辑专家的物理副本 ID',[
 K(base,'调用实例上的映射钩子；启用 Ascend EPLB 时已替换绑定。',[S(C(base,'topk_ids = self._apply_eplb_mapping(topk_ids)',1,1)),L(C(A(patch,'_adapt_eplb_router'),'router._apply_eplb_mapping = MethodType(',2,1),'此前已替换实例映射方法','prior')],{kind:'dispatch'}),
 K(pred1,'Top-K 算子已完成物理映射时，保持结果。',[S(pred1,'是否已由 Top-K 算子映射','implementation')],{type:'decision',title:'Top-K 已返回物理 ID？',kind:'conditional',label:'否'}),
 K(pred2,'未启用 EPLB 时保持逻辑 ID；基础无冗余布局下也等于物理 ID。',[S(pred2,'是否存在 MRv2 state','implementation')],{type:'decision',title:'存在 EPLB state？',kind:'conditional',label:'是'}),
 K(C(mapping,'expert_replica_routing_table = eplb_state.expert_replica_routing_table',5,0),'读取当前已提交的设备表；AG 特定路径取 allgather 表。',[S(C(mapping,'return torch.ops.vllm.ascend_eplb_map_to_physical(',4,1)),L({repo:'ascend',file:mapFile,symbol:'mapping operator registration',anchor:'op_func=map_to_physical_for_ascend,',lines:3,before:1},'自定义算子绑定','prior')],{type:'operation',title:'读取设备表并调用映射算子',kind:'dispatch'}),
 K(mapOp,'NPU 路径调用 Triton 映射；CPU 实现仅作算子兼容路径。',[S(C(mapOp,'if topk_ids.device.type != "cpu":',5,0),'NPU 算子边界','result')])
 ]);
for(const [i,pred] of [[1,pred1],[2,pred2]]){mapped.nodes[i].sources=[pred];mapped.nodes[i].inspection={steps:[{sourceIndex:0,title:'判断条件',role:'implementation',note:'判断只显示条件；分支执行在后续节点中显示。'}]};}
const keepRef=C(mapping,'return topk_ids',1,0,{occurrence:'first'});
mapped.nodes.push({id:'keep',row:5,definition:keepRef,purpose:'已有物理 ID 或未启用 EPLB，都保持本次选择不变。',title:'保持原 ID',type:'state',sources:[keepRef],terminal:{description:'本分支不再做副本映射。',steps:[{sourceIndex:0,title:'直接返回原 ID',note:'未启用 EPLB 或算子已完成映射时保持原始结果。',role:'result'}]}});
mapped.edges.push(edge('n1','keep','是：不重复映射','conditional',[S(keepRef,'已映射分支','branch')]));
mapped.edges.push(edge('n2','keep','否：保持原 ID','conditional',[S(C(mapping,'return topk_ids',1,0,{occurrence:'last'}),'未启用分支','branch')]));

// Keep the path ID for existing URLs; execution internals belong to the routed view.
const executionCall=C(r.routed,'fused_experts_results: FusedExpertsResult = self.quant_method.apply(',8,1);
const routedTarget=P('physical-id-dispatch','物理 ID → 返回专家执行入口','mapping','route-target','Router 返回的物理 Top-K IDs 与 weights','RoutedExperts 调用 quant_method.apply；接续路由主线的执行方法',[
 K(base,'映射返回后转换索引类型，并把选择结果交还调用者。',[S(C(base,'topk_ids = self._convert_indices_dtype(',3,0),'返回选择结果','result')],{kind:'return',label:'经 Router 返回'}),
 K(r.select,'普通 MRv2 路径保留 Router 给出的 ID，不在此重新部署专家。',[S(C(r.select,'return topk_weights, topk_ids',1,1),'返回 RoutedExperts','result'),L(C(r.routed,'topk_weights, topk_ids = self._select_experts(',7,0),'回到 forward_impl 的接收点','resume')],{kind:'return',label:'返回 forward_impl'}),
 K(executionCall,'Router 结果已返回；此处将同一批 IDs/weights 交给执行方法。',[S(executionCall,'交给执行方法的调用点','callsite')],{type:'state',title:'交给 quant_method.apply'})
 ],{description:'映射结果沿原调用栈返回，到 RoutedExperts 的 apply 调用点为止。接续“路由主线 → 执行方法 → 通信与专家执行”，不再执行一次 Router 或 apply。'});
export const routingPaths=[topk,mapped,routedTarget];

import {A,V,C,S,L,K,path,edge} from './trace-kit.mjs';
export const files={run:'vllm_ascend/ops/fused_moe/fused_moe.py',upRun:'vllm/model_executor/layers/fused_moe/runner/moe_runner.py',routed:'vllm_ascend/ops/fused_moe/routed_experts.py',comm:'vllm_ascend/ops/fused_moe/moe_comm_method.py',pf:'vllm_ascend/ops/fused_moe/prepare_finalize.py',dispatch:'vllm_ascend/ops/fused_moe/token_dispatcher.py',mlp:'vllm_ascend/ops/fused_moe/moe_mlp.py',shared:'vllm_ascend/ops/fused_moe/shared_experts.py'};
const f=files;
export const refs={run:A(f.run,'AscendMoERunner.forward'),impl:A(f.run,'AscendMoERunner._forward_impl'),routed:A(f.routed,'AscendRoutedExperts.forward_impl'),select:A(f.routed,'AscendRoutedExperts._select_experts'),apply:A(f.routed,'AscendUnquantizedFusedMoEMethod.apply'),fused:A(f.comm,'MoECommMethod.fused_experts'),fusedMC2:A(f.comm,'FusedMC2CommImpl.fused_experts'),prepare:A(f.comm,'MoECommMethod.prepare'),finalize:A(f.comm,'MoECommMethod.finalize'),mlp:A(f.mlp,'apply_moe_mlp')};
const r=refs;
export const runtimeScope='MRv2 固定阅读快照；沿用 DP2/PP2/物理 TP2/PCP1、当前 stage EP4、E8/Top2、linear；SP 分片沿用前面的示例。普通 eager 前向，无 LoRA、无强制/随机平衡、无 legacy dynamic_eplb。共享专家与 MRv2 EPLB 是明确标出的可选分支。分阶段 MLP 以未量化 SwiGLU 方法走读；量化模型使用各自 apply/hooks；融合路径按其实际支持的格式阅读。Python 算子调用处是设备内核边界，图不是 NPU 运行轨迹。';
const P=(id,title,from,to,input,output,steps,opt={})=>path(id,title,from,to,input,output,steps,{scope:runtimeScope,...opt});
const op=V(f.upRun,'_moe_forward'),sharedOp=V(f.upRun,'_moe_forward_shared');
const transform=A(f.run,'AscendMoERunner.apply_routed_input_transform');
const upTransform=V(f.upRun,'MoERunner.apply_routed_input_transform');
const gpu=V('vllm/v1/worker/gpu/model_runner.py','GPUModelRunner.execute_model');
const causal=V('vllm/model_executor/models/deepseek_v2.py','DeepseekV2ForCausalLM.forward');
const backbone=A('vllm_ascend/patch/worker/patch_deepseek_v2.py','_patched_forward');
const decoder=V('vllm/model_executor/models/deepseek_v2.py','DeepseekV2DecoderLayer.forward');
const moe=V('vllm/model_executor/models/deepseek_v2.py','DeepseekV2MoE.forward');
const inputCall=C(r.run,'hidden_states, shared_experts_input = self.apply_routed_input_transform(hidden_states)',1,2);
const entryCall=C(r.run,'result = self._forward_entry(',8,1);
const selectCall=C(r.routed,'topk_weights, topk_ids = self._select_experts(',7,1);
const applyCall=C(r.routed,'fused_experts_results: FusedExpertsResult = self.quant_method.apply(',8,2);
const finalizeCall=C(r.routed,'routed_out = _EXTRA_CTX.moe_comm_method.finalize(',5,1);
const routerRead=C(r.select,'topk_weights, topk_ids = self.router._select_experts(',5,1);
const eplbState=A('vllm_ascend/distributed/eplb/eplb_state.py','AscendEplbLayerState.record_load');
const prepareTerminal=K(r.prepare,'使用已绑定后端的 Prepare/Finalize 实例。',[S(C(r.prepare,'return self.prepare_finalize.prepare(',6,0),'Prepare 接口分发','result'),L(A(f.comm,'AlltoAllCommImpl._get_prepare_finalize'),'A2A 的具体 Prepare 对象','prior'),L(A(f.comm,'AllGatherCommImpl._get_prepare_finalize'),'AllGather 的具体 Prepare 对象','prior'),L(A(f.comm,'MC2CommImpl._get_prepare_finalize'),'MC2 的具体 Prepare 对象','prior')]);
const routedTerminal=K(r.routed,'本层已取得通信实例，随后开始 Prepare。',[S(C(r.routed,'moe_comm_method = get_moe_comm_method(_EXTRA_CTX.moe_comm_type, self.moe_config)',3,1),'本层实例绑定','result')]);
const forwardEntry=P('context-moe-entry','模型调用 → 当前层 MoE Runner','batch-model','runner','已启用的 ForwardContext 与模型输入','本层 AscendMoERunner.forward 入参',[
 K(gpu,'eager 分支在 Context 内调用已加载模型。',[S(C(gpu,'model_output = self.model(**model_inputs)',1,2))],{kind:'dispatch'}),
 K(causal,'进入当前 PP stage 的模型主干。',[S(C(causal,'hidden_states = self.model(',4,1)),L({repo:'ascend',file:backbone.file,symbol:'DeepseekV2Model.forward binding',anchor:'DeepseekV2Model.forward = _patched_forward',lines:1,before:0},'启动时已绑定主干 forward','prior')],{kind:'dispatch',hint:'self.model 的 forward 已由 Ascend 包装。'}),
 K(backbone,'只循环本 PP stage 的层。',[S(C(backbone,'hidden_states, residual = layer(',1,3))],{kind:'dispatch'}),
 K(decoder,'本例当前层为 MoE。',[S(C(decoder,'hidden_states = self.mlp(',4,1,{occurrence:'first'}))],{kind:'dispatch'}),
 K(moe,'必要的模型侧 SP 分片后，调用工厂返回的 Runner。',[S(C(moe,'final_hidden_states = self.experts(',3,3))],{kind:'dispatch',hint:'self.experts 是部署阶段 FusedMoEFactory 返回的 AscendMoERunner。'}),
 K(r.run,'进入同一次模型前向的 MoE Runner。',[S(inputCall,'Runner 的第一处输入处理','result')])
 ],{boundary:{fromView:'batch'},description:'接续批次总图的模型调用：当前 PP stage 的层循环 → 当前 MoE 层 → 工厂返回的 Runner。每层按此入口执行；返回后继续模型层循环。'});
const runnerTransform=P('runner-input-transform','Runner → 输入变换','runner','transform','hidden_states；可选已准备的 shared_experts_input','routed/shared 两路输入',[
 K(r.run,'调用平台输入变换。',[S(inputCall)]),
 K(transform,'Ascend 包装可准备 SP 共享输入，再委托上游变换。',[S(C(transform,'routed_input, shared_input = super().apply_routed_input_transform(hidden_states)',1,2))],{kind:'inheritance',label:'super'}),
 K(upTransform,'上游执行可选 routed_input_transform，保留共享输入。',[S(C(upTransform,'if self.routed_input_transform is not None:',13,1),'上游变换契约','result')])
 ]);
const transformRouted=P('input-forward-entry','输入就绪 → 本层执行实现','transform','forward-entry','变换后的 routed 输入、logits 与可选共享输入','同一个 AscendMoERunner._forward_impl 入口',[
 K(transform,'输入变换返回 Runner。',[S(C(transform,'return routed_input, shared_input',1,3),'返回两路输入','result')],{kind:'return',label:'返回 Runner'}),
 K(r.run,'执行初始化时选定的自定义算子入口。',[S(entryCall)],{kind:'dispatch'}),
 K(op,'无共享：按 layer_name 取回同一个 Runner。',[S(C(op,'layer = get_layer_from_name(',10,0))],{kind:'dispatch'}),
 K(r.impl,'自定义算子进入 Ascend 覆盖实现；此处统一协调 routed 与可选 shared。',[S(C(r.impl,'with self._sequence_parallel_context():',3,0),'同一层执行入口','result'),L(V(f.upRun,'MoERunner._sequence_parallel_context'),'SP 尺寸上下文')])
 ]);
const forwardBindings=[L(C(V(f.upRun,'MoERunner._select_forward'),'            torch.ops.vllm.moe_forward',4,1),'按共享配置选择算子','prior'),L({repo:'vllm',file:f.upRun,symbol:'moe_forward registration',anchor:'op_func=_moe_forward,',lines:5,before:2},'无共享算子绑定','prior'),L({repo:'vllm',file:f.upRun,symbol:'moe_forward_shared registration',anchor:'op_func=_moe_forward_shared,',lines:3,before:1},'共享算子绑定','prior'),L(C(A(f.run,'AscendMoERunner.__init__'),'self._forward_entry = torch.ops.vllm.ascend_moe_forward_shared_sp',1,1),'SP shared 专用别名','prior'),L({repo:'ascend',file:f.run,symbol:'SP shared operator registration',anchor:'op_func=_moe_forward_shared,',lines:3,before:1},'SP 别名仍绑定上游共享包装','prior')];
transformRouted.nodes[1].sources=[entryCall,...forwardBindings.map(x=>x.source)];
transformRouted.nodes[1].inspection={steps:[{sourceIndex:0,title:'调用 _forward_entry',role:'callsite',note:'同一个调用点；初始化时按共享配置绑定到不同包装算子。'},...forwardBindings.map(({source,...item},i)=>({...item,sourceIndex:i+1}))]};
transformRouted.edges[1]=edge('n1','n2','无共享','dispatch',[L(entryCall,'同一入口调用点')]);
transformRouted.nodes[2].slot=[1,3];
const sharedOpCall=C(sharedOp,'layer._forward_impl(',6,3);
transformRouted.nodes.push({id:'shared-op',row:2,slot:[4,3],definition:sharedOp,purpose:'有共享：同样取回 Runner，调用同一个覆盖实现。',type:'function',sources:[sharedOp]});
transformRouted.edges.push(edge('n1','shared-op','有共享','dispatch',[L(entryCall,'同一入口调用点')]));
transformRouted.edges.push(edge('shared-op','n3','调用覆盖实现','dispatch',[S(sharedOpCall)]));
const plainRouted=C(r.impl,'return self.routed_experts.forward_impl(',5,2);
const sharedRouted=C(r.impl,'routed_out, milestones = self.routed_experts.forward_impl(',5,0);
const sharedPrepare=C(r.impl,'router_logits, shared_input_ready, router_output_ready, submitted_gate_up = (',7,0);
const implRouted=P('forward-entry-routed','本层执行实现 → 路由专家','forward-entry','routed','同一层的特征、logits 与共享配置','路由输出；有共享时也返回事件里程碑',[
 K(r.impl,'有无共享都执行路由专家；区别是输入准备和返回契约。',[S(C(r.impl,'if self.ascend_shared_experts is None:',1,0))]),routedTerminal
 ]);
implRouted.nodes[0].type='decision';implRouted.nodes[0].title='本层配置了共享组件？';implRouted.nodes[0].sources=[C(r.impl,'if self.ascend_shared_experts is None:',1,0)];implRouted.nodes[0].inspection={steps:[{sourceIndex:0,title:'共享配置判断',role:'implementation',note:'这里只展示判断；两种情况下都要执行路由专家。'}]};implRouted.nodes[1].row=2;
implRouted.nodes.push({id:'plain',row:1,slot:[1,3],type:'operation',title:'无共享：直接执行',definition:plainRouted,purpose:'返回 routed tensor。',sources:[plainRouted]},{id:'with-shared',row:1,slot:[4,3],type:'operation',title:'有共享：准备事件后执行',definition:sharedRouted,purpose:'仍调用同一个 routed 入口，额外接回里程碑供共享流协调。',sources:[sharedRouted]});
implRouted.edges=[edge('n0','plain','否','conditional',[L(plainRouted,'无共享分支','branch')]),edge('n0','with-shared','是','conditional',[L(sharedRouted,'有共享分支','branch')]),edge('plain','n1','调用','call',[S(plainRouted)]),edge('with-shared','n1','调用','call',[S(sharedPrepare,'准备共享与路由里程碑','implementation'),S(sharedRouted)])];
const sharedForward=A(f.shared,'AscendSharedExperts.forward');
const sharedFinish=A(f.shared,'AscendSharedExperts._finish_shared_mlp');
const sharedLinear=A(f.shared,'AscendSharedExperts._finish_linear_wrapped_mlp');
const runnerShared=P('runner-shared-entry','本层执行实现 → 可选共享专家','forward-entry','shared','本层已配置共享组件；共享输入与路由里程碑','独立共享计算或 MegaMoE 已融合的共享贡献',[
 K(r.impl,'先准备共享输入和事件，再执行路由专家；部分 Gate-Up 可提前提交。',[S(C(r.impl,'router_logits, shared_input_ready, router_output_ready, submitted_gate_up = (',7,1),'准备与提交里程碑','implementation'),L(A(f.run,'AscendMoERunner._prepare_router_and_milestones'),'Gate-Up 提前提交入口'),L(sharedRouted,'同一次路由调用提供 milestones','resume'),S(C(r.impl,'shared_out = self.ascend_shared_experts.forward(',5,1,{occurrence:'first'}),'尚未提前提交 Gate-Up 的分支','branch'),S(C(r.impl,'shared_out = self.ascend_shared_experts.forward(',6,1,{occurrence:'last'}),'已有 Gate-Up 提交结果的分支','branch')],{kind:'dispatch',hint:'MegaMoE 已融合共享时 shared_out=None；其余分支调用 AscendSharedExperts.forward。'}),
 K(sharedForward,'按配置在当前流或共享流完成 MLP；使用路由里程碑协调。',[S(C(sharedForward,'shared_out = self._finish_shared_mlp(submitted_gate_up, milestones)',1,2))]),
 K(sharedFinish,'按共享量化格式选择实现。',[S(C(sharedFinish,'return self._finish_linear_wrapped_mlp(',1,4),'通用 Linear wrapper 分支','callsite')]),
 K(sharedLinear,'激活与 Down 分别等待路由里程碑；不是等路由全部结束才开始共享。',[S(C(sharedLinear,'shared_act = self.apply_activation(',3,1),'共享激活','implementation'),S(C(sharedLinear,'return self.part2(',1,5),'等待 Combine 里程碑后 Down','result'),L(A(f.shared,'AscendSharedExperts.part1'),'Gate-Up'),L(A(f.shared,'AscendSharedExperts.apply_activation'),'激活'),L(A(f.shared,'AscendSharedExperts.part2'),'Down')])
 ],{description:'共享专家是可选分支。图展开通用 Linear wrapper 的关键接入；INT8/MXFP 专用分支和 MegaMoE 融合判断保留源码入口。里程碑是事件依赖，不是另一次 MoE 前向。'});
const outTerminal=K(C(r.run,'if shared_output is not None:',6,2),'得到共享/路由两路贡献，进入合并及条件归约。',[S(C(r.run,'if shared_output is not None:',6,2),'合并位置','result')],{type:'state',title:'回到 Runner：合并输出'});
function resultPath(id,from,shared){return P(id,(shared?'共享贡献':'路由贡献')+' → Runner 合并',from,'output','本层专家输出及可选里程碑','Runner 中布局匹配的 fused_output / shared_output',[
 K(shared?sharedForward:r.routed,'本分支返回到 AscendMoERunner._forward_impl。',[S(shared?C(sharedForward,'return shared_out',1,2):C(r.routed,'if self.return_with_event:',7,1),'返回本分支结果','result')],{kind:'return',label:'沿执行栈返回'}),
 K(r.impl,'有共享时返回 shared_out/routed_out；无共享直接返回 routed tensor。',[S(C(r.impl,'return shared_out, routed_out',1,2),'共享分支返回','result'),L(C(r.impl,'return self.routed_experts.forward_impl(',5,0),'无共享分支的返回位置','resume')],{kind:'return',label:'经自定义算子返回'}),
 K(r.run,'_unpack 后按契约处理缩放、归约和输出变换。',[S(C(r.run,'shared_output, fused_output = _unpack(result)',1,1),'拆包','implementation'),S(C(r.run,'fused_output, fused_output_is_reduced = self._maybe_reduce_routed_output_before_transform(',11,0),'变换前归约与共享归约','implementation'),L(A(f.run,'AscendMoERunner._maybe_reduce_routed_output_before_transform'),'routed 归约规则'),L(A(f.run,'AscendMoERunner._maybe_reduce_shared_expert_output'),'shared 归约规则'),S(C(r.run,'shared_output, fused_output = self._maybe_apply_routed_scale_to_output(',4,0),'缩放及输出变换','implementation')],{kind:'flow',label:'进入合并'}),
 outTerminal
 ]);}
const zero=V(f.upRun,'MoERunner._maybe_add_zero_expert_output');
const finalReduction=A(f.run,'AscendMoERunner._maybe_reduce_final_output');
const outputReturn=P('moe-output-return','合并完成 → 返回模型','output','return','已合并的结果及维度/归约契约','该 MoE 层输出',[
 K(r.run,'shared_output 存在时相加，否则直接使用 routed 输出。',[S(C(r.run,'if shared_output is not None:',6,0),'共享贡献合并','implementation'),S(C(r.run,'result = self._maybe_reduce_final_output(',1,1))]),
 K(finalReduction,'SP 或已提前归约的路径跳过重复求和；需要时执行 TP 归约。',[S(C(finalReduction,'if not self.moe_config.is_sequence_parallel',6,0),'条件归约及裁剪','implementation'),L(A('vllm_ascend/ops/register_custom_ops.py','_maybe_all_reduce_tensor_model_parallel_impl'),'条件归约算子的 Python 实现'),L(A('vllm_ascend/ops/register_custom_ops.py','_routed_output_is_reduced'),'后端已经归约时跳过重复求和')],{kind:'return',label:'返回 Runner'}),
 K(C(r.run,'return self._maybe_add_zero_expert_output(result)',1,0),'最后调用继承的条件钩子。',[S(C(r.run,'return self._maybe_add_zero_expert_output(result)',1,0))],{type:'state',title:'返回前的上游钩子'}),
 K(zero,'普通模型直接返回；ZeroExpertRouter 才补充特定贡献。',[S(C(zero,'if isinstance(self.router, ZeroExpertRouter):',6,0),'返回模型调用者','result')])
 ]);

const prepareEntry=P('routed-prepare-entry','路由专家入口 → Prepare','routed','prepare','本地 Token、logits、本批 Context','匹配后端的 Prepare 入口',[
 K(r.routed,'按本层配置绑定通信实例。',[S(C(r.routed,'moe_comm_method = get_moe_comm_method(',3,1),'本层绑定','implementation'),S(C(r.routed,'prepare_output = moe_comm_method.prepare(',8,1))]),prepareTerminal
 ],{boundary:{fromView:'forward'}});
const prepareRouter=P('prepare-router','Prepare 返回 → Top-K','prepare','router','MoEPrepareOutput：X、logits、mask、scale','AscendRoutedExperts._select_experts 入参',[
 K(r.prepare,'具体后端准备完成后返回同一调用方。',[S(C(r.prepare,'return self.prepare_finalize.prepare(',6,0),'返回 Prepare 结果','resume')],{kind:'return',label:'返回 RoutedExperts'}),
 K(r.routed,'先拆出准备后的输入，再选专家。',[S(C(r.routed,'hidden_states = prepare_output.hidden_states',5,0),'拆包','implementation'),S(selectCall)]),
 K(r.select,'具体 Router 采用继承的上游模板流程。',[S(routerRead,'Router 选择入口','result')])
 ]);
const routerQuant=P('router-quant','Top-K 返回 → 专家执行方法','router','quant','准备后的 X；Top-K IDs / weights','本层 quant_method.apply 入参',[
 K(r.select,'返回 IDs / weights；普通 MRv2 不走 legacy log2phy 和强制平衡。',[S(C(r.select,'return topk_weights, topk_ids',1,1),'返回 Top-K','result')],{kind:'return',label:'返回 forward_impl'}),
 K(r.routed,'保存本次 scale/mask，调用本层执行方法。',[S(applyCall)],{kind:'dispatch',hint:'这里以 AscendUnquantizedFusedMoEMethod.apply 为可回溯示例；量化层进入对应量化类的 apply。'}),
 K(r.apply,'将权重、Top-K 与 typed routing/quant 信息交给通信执行方法。',[S(C(r.apply,'moe_comm_method = _EXTRA_CTX.moe_comm_method',4,1),'执行方法入口','result')])
 ]);
const quantComm=P('quant-comm','执行方法 → 通信与专家执行','quant','comm','X、Top-K、权重与 scale/mask','已选实例的 fused_experts',[
 K(r.apply,'接续 RoutedExperts 的同一次 apply 调用；构造输入并传入 GMM hooks。',[S(C(r.apply,'return moe_comm_method.fused_experts(',19,0))],{kind:'dispatch',hint:'ALLGATHER / ALLTOALL / MC2 继承分阶段实现；FUSED_MC2 覆盖 fused_experts。'}),
 K(r.fused,'分阶段后端执行 Dispatch → apply_moe_mlp → Combine。',[S(C(r.fused,'token_dispatch_output = self.token_dispatcher.token_dispatch(',1,3),'分阶段入口','result'),L(r.fusedMC2,'FUSED_MC2 的覆盖实现')])
 ],{description:'承接 RoutedExperts.forward_impl 的 quant_method.apply（routed_experts.py:640）；未量化示例进入 AscendUnquantizedFusedMoEMethod.apply，再由 :164 分发 fused_experts。Router 视图止于同一个 :640 调用点，本段继续展开其内部。'});
const returnedResult=K(r.fused,'分阶段与融合实现都通过执行方法返回同一结果契约。',[S(C(r.fused,'return FusedExpertsResult(',12,0),'分阶段返回结果与计数','result'),L(C(r.fusedMC2,'return FusedExpertsResult(',4,0),'融合实现的返回位置','result')],{type:'state',title:'执行实现返回 FusedExpertsResult',kind:'return',label:'经 apply 返回 RoutedExperts'});
const recordCall=C(r.routed,'eplb_state.record_load(',9,0);
const commLoad=P('comm-load','专家执行完成 → 可选负载记录','comm','load','FusedExpertsResult 与当前物理 Top-K','MRv2 state 存在时的采样入口',[
 returnedResult,
 K(r.routed,'清理本次临时 scale/mask，再检查 Router 上的 MRv2 state。',[S(C(r.routed,'eplb_state = self.router.eplb_state',3,0),'MRv2 资格','implementation'),S(recordCall)],{kind:'conditional',label:'state 存在'}),
 K(eplbState,'按后端计数及有效来源掩码记录负载。',[S(eplbState,'记录入口','result')])
 ]);
const finalizeEntry=K(r.finalize,'由同一通信实例配对 Finalize。',[S(C(r.finalize,'hidden_states = self.prepare_finalize.finalize(',2,1),'分发 Finalize','result'),L(A(f.comm,'AlltoAllCommImpl._get_prepare_finalize'),'A2A 的配对恢复对象','prior'),L(A(f.comm,'AllGatherCommImpl._get_prepare_finalize'),'AllGather 的配对恢复对象','prior'),L(A(f.comm,'MC2CommImpl._get_prepare_finalize'),'MC2 的配对恢复对象','prior')]);
const loadFinalize=P('load-finalize','负载记录返回 → Finalize','load','finalize','完成本层负载记录的结果','配对的 Finalize 入口',[
 K(eplbState,'采样记录结束，返回 routed forward。',[L(eplbState,'记录方法的返回边界','resume')],{kind:'return',label:'返回 forward_impl'}),
 K(r.routed,'同一实例恢复输出布局。',[S(finalizeCall)]),finalizeEntry
 ]);
const noLoad=P('comm-finalize-no-eplb','未启用 EPLB → 直接 Finalize','comm','finalize','专家结果；router.eplb_state=None','不记录负载，进入同一 Finalize',[
 returnedResult,
 K(r.routed,'没有 MRv2 state 时跳过 record_load。',[S(C(r.routed,'eplb_state = self.router.eplb_state',2,0),'判断','implementation'),S(finalizeCall)]),finalizeEntry
 ]);

// Explicit runtime alternatives share one caller code window.
quantComm.nodes[0].sources=[C(r.apply,'return moe_comm_method.fused_experts(',19,0)];
quantComm.nodes[0].inspection={steps:[{sourceIndex:0,title:'按实例分发 fused_experts',role:'callsite',note:'同一调用位置，按本批已绑定实例进入下方不同实现。'}]};
quantComm.edges[0].label='ALLGATHER / ALLTOALL / MC2';
quantComm.nodes[1].slot=[1,3];
const fusionSource=C(r.fusedMC2,'if self.enable_fused_mc2 == 1:',7,0);
quantComm.nodes.push({id:'fusion',row:1,slot:[4,3],definition:r.fusedMC2,purpose:'FUSED_MC2 使用覆盖实现；设备融合分支在专家通信子图中展开。',type:'function',sources:[fusionSource],terminal:{description:'后续进入融合通信子图。',steps:[{sourceIndex:0,title:'融合实现入口',role:'result',note:'FUSED_MC2 的实现入口；不执行分阶段 fused_experts。'}]}});
quantComm.edges.push(edge('n0','fusion','FUSED_MC2','dispatch',[L(C(r.apply,'return moe_comm_method.fused_experts(',19,0),'同一实例分发位置')]));
runnerShared.edges[0].kind='conditional';runnerShared.edges[0].label='未融合共享';
runnerShared.nodes[1].slot=[1,3];
const sharedFusedSource=C(r.impl,'shared_out = None',1,1);
runnerShared.nodes.push({id:'shared-fused',row:1,slot:[4,3],definition:sharedFusedSource,purpose:'MegaMoE 内部已包含共享计算；shared_out=None，不再单独执行共享 MLP。',title:'MegaMoE 已融合共享',type:'state',sources:[sharedFusedSource],terminal:{description:'共享贡献包含在 routed_out 中，由路由结果路径返回。',steps:[{sourceIndex:0,title:'跳过独立共享输出',role:'result',note:'此分支不调用 AscendSharedExperts.forward。'}]}});
runnerShared.edges.push(edge('n0','shared-fused','已融合共享','conditional',[S(C(r.impl,'if self._megamoe_shared_expert_fused:',1,0),'融合条件','branch')]));
export const forwardPaths=[forwardEntry,runnerTransform,transformRouted,implRouted,runnerShared,resultPath('routed-output','routed',false),resultPath('shared-output','shared',true),outputReturn,prepareEntry,prepareRouter,routerQuant,quantComm,commLoad,loadFinalize,noLoad];

const modelResume=P('moe-model-resume','本层返回 → 继续模型层循环','return','model-resume','当前 MoE 层结果；仍生效的本批 Context','回到当前 PP stage 的模型层循环',[
 K(zero,'条件钩子返回本层结果。',[S(C(zero,'return result',1,0),'返回结果','result')],{kind:'return',label:'返回 Ascend Runner'}),
 K(C(r.run,'return self._maybe_add_zero_expert_output(result)',1,0),'Runner 将本层结果交回模型 MoE 包装。',[S(C(r.run,'return self._maybe_add_zero_expert_output(result)',1,0),'Runner 返回','result'),L(C(moe,'final_hidden_states = self.experts(',3,0),'模型包装中的接收位置','resume')],{type:'state',title:'Runner 返回模型包装',kind:'return',label:'沿调用栈返回'}),
 K(moe,'仅在包装自己执行了 SP chunk 时，配对 gather 并裁剪；调用者已分片时跳过。',[S(C(moe,'if self.is_sequence_parallel and not already_sequence_parallel:',7,0,{occurrence:'last'}),'配对恢复与返回','result')],{kind:'return',label:'返回 Decoder'}),
 K(decoder,'当前层返回 hidden_states 与 residual。',[S(C(decoder,'return hidden_states, residual',1,0),'返回本层输出','result'),L(C(backbone,'hidden_states, residual = layer(',1,3),'模型循环的接收位置','resume')],{kind:'return',label:'回到模型层循环'}),
 K(C(backbone,'hidden_states, residual = layer(',3,3),'继续当前 PP stage 的其余层；整个模型返回后才退出 Context。',[S(C(backbone,'hidden_states, residual = layer(',3,3),'层循环继续的位置','result')],{type:'state',title:'继续本 PP stage 的层循环'})
 ]);
forwardPaths.push(modelResume);

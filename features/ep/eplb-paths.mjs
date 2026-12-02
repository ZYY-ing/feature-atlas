import {A,V,C,S,L,K,path} from './trace-kit.mjs';
import {refs as r,files as f} from './forward-paths.mjs';
const stateFile='vllm_ascend/distributed/eplb/eplb_state.py',patchFile='vllm_ascend/patch/platform/patch_eplb.py';
const upStateFile='vllm/distributed/eplb/eplb_state.py',upAsyncFile='vllm/distributed/eplb/async_worker.py';
const controllerFile='vllm_ascend/worker/v2/eplb.py',utilFile='vllm/v1/worker/gpu/eplb_utils.py';
const policyFile='vllm_ascend/distributed/eplb/policy/stair.py';
const nested=(repo,file,symbol)=>({...((repo==='ascend'?A:V)(file,symbol)),within:undefined});
const control=A(controllerFile,'AscendEPLBController.prepare_forward');
const record=A(stateFile,'AscendEplbLayerState.record_load'),step=A(stateFile,'AscendEplbState.step');
const upStep=V(upStateFile,'EplbState.step'),rearrange=A(stateFile,'AscendEplbState.rearrange');
const publish=A(stateFile,'AscendEplbState.publish_async_load_stats');
const worker=nested('ascend',patchFile,'_wrap_async_worker._run');
const rebalance=nested('ascend',patchFile,'_wrap_async_rebalance._async_rebalance');
const transfer=nested('ascend',patchFile,'_wrap_async_transfer._async_transfer');
const stage=A('vllm_ascend/distributed/eplb/explicit_transfer.py','stage_explicit_layer_transfer');
const policy=A(policyFile,'StairEplbPolicy.rebalance_experts'),plan=A(policyFile,'StairEplbPolicy.plan_sharded_rebalance');
const commit=V(upStateFile,'EplbModelState._move_to_workspace');
const commitPatch=nested('ascend',patchFile,'_wrap_move_to_workspace._move_to_workspace');
const refresh=A(stateFile,'refresh_model_routing_tables'),table=A(stateFile,'AscendEplbLayerState.refresh_expert_replica_routing_table');
const mapping=A('vllm_ascend/patch/platform/patch_fused_moe.py','_ascend_apply_eplb_mapping');
const base=V('vllm/model_executor/layers/fused_moe/router/base_router.py','BaseRouter._select_experts');
const gpu=V('vllm/v1/worker/gpu/model_runner.py','GPUModelRunner.execute_model');
const scope='MRv2 EPLB，沿用 stage 0 EP4、逻辑 E8 + 冗余4的扩展。重点走 STAIR 异步自定义统计路径；default / 同步仅给分支入口。注意固定两份 SHA 的提交挂点不匹配：Ascend patch 读取模块级 _eplb_state._move_to_workspace，而本站上游将它定义为 EplbModelState 方法。橙色接口对照不是调用，不能据本图声称两份快照可直接组合运行。';
const P=(id,title,from,to,input,output,steps,opt={})=>path(id,title,from,to,input,output,steps,{scope,...opt});
const end=(ref,anchor,lines=4)=>K(ref,'本段到此结果；继续主图下一圆点。',[S(C(ref,anchor,lines,0),'本段结果','result')]);
const entry=P('batch-eplb-prepare','模型前 → EPLB 采样资格','batch-model','control','有效 Token 数、阶段、当前 EPLB state','本步采样资格与来源信息；尚未记录执行负载',[
 K(gpu,'模型调用前设置 EPLB 元数据。',[S(C(gpu,'self.eplb.prepare_forward(',3,0)),L(C(A('vllm_ascend/worker/v2/model_runner.py','NPUModelRunner.__init__'),'self.eplb = AscendEPLBController(',5,0),'此前构造 Ascend 控制器','prior')],{kind:'dispatch'}),
 end(control,'if state.should_record_tensor is not None:',8)
 ],{boundary:{fromView:'batch'}});
const toMapping=P('eplb-prepare-router','采样资格就绪 → 层内读取副本表','control','mapping','采样资格；模型层输入；已提交的当前副本表','同一逻辑专家的物理副本 ID',[
 K(control,'钩子返回，Context 内的模型才执行到各层 MoE。',[S(C(control,'state._should_collect_local_load = should_record',3,0),'设置本步资格','result'),L(C(gpu,'model_output = self.model(**model_inputs)',1,0),'后续模型调用位置')],{type:'state',title:'返回模型前准备：随后进入模型',kind:'flow',label:'同一模型内的 MoE 层'}),
 K(r.routed,'Prepare 后选专家；绑定 Router 的 EPLB state。',[S(C(r.routed,'topk_weights, topk_ids = self._select_experts(',7,0))]),
 K(r.select,'调用 Router 模板入口。',[S(C(r.select,'topk_weights, topk_ids = self.router._select_experts(',5,0))],{kind:'dispatch'}),
 K(base,'完成逻辑 Top-K 后进入映射钩子。',[S(C(base,'topk_ids = self._apply_eplb_mapping(',3,0)),L({repo:'ascend',file:mapping.file,symbol:'MRv2 mapping binding',anchor:'MethodType(_ascend_apply_eplb_mapping',lines:2,before:1},'实例方法替换','prior')],{kind:'dispatch'}),
 end(mapping,'eplb_state = self.eplb_state',10)
 ]);
const mappingLoad=P('eplb-router-record','物理副本 ID → 专家执行后记录','mapping','load','本次物理 Top-K；专家权重与后端','有效任务计数写入本层 load view',[
 K(mapping,'映射结果沿 Router 返回同一次 routed forward。',[L(C(base,'topk_ids = self._apply_eplb_mapping(',3,0),'模板中的映射接收位置','resume'),L(C(r.select,'return topk_weights, topk_ids',1,0),'返回 routed forward','resume')],{type:'state',title:'物理 Top-K 沿原调用栈返回',kind:'return',label:'返回 RoutedExperts'}),
 K(r.routed,'先执行专家方法，返回后才调用 record_load。',[S(C(r.routed,'fused_experts_results: FusedExpertsResult = self.quant_method.apply(',8,0),'先执行专家','implementation'),L(r.fused,'分阶段 Dispatch / MLP / Combine'),L(r.fusedMC2,'融合实现'),S(C(r.routed,'eplb_state.record_load(',9,0),'专家完成后记录')]),
 end(record,'torch.ops.vllm.ascend_eplb_record_expert_tokens(',7)
 ],{description:'这段不重新执行 Router。任务计数来自专家执行结果；AllGather 还会按来源有效掩码重计数，内部入口保留在模块源码。'});
const after=nested('vllm',utilFile,'step_eplb_after.decorator.wrapper');
const sample=V(gpu.file,'GPUModelRunner.sample_tokens');
const controllerStep=V(utilFile,'EPLBController.step');
const recordStep=P('eplb-record-step','层内记录 → 后续批次阶段推进','load','step','本层已经写入的 load view；后续正常采样阶段','窗口索引和异步状态推进',[
 K(record,'record_load 本身不调用 step；层内还要 Finalize、返回模型。',[L(C(r.routed,'routed_out = _EXTRA_CTX.moe_comm_method.finalize(',5,0),'层内先完成 Finalize','resume')],{type:'state',title:'本层记录结束：模型继续',kind:'flow',label:'后续采样任务（非直调）'}),
 K(sample,'当前快照在 sample_tokens 成功返回后由装饰器推进 EPLB。',[L(C(sample,'def sample_tokens(',3,2),'装饰器声明','binding'),S(C(after,'result = fn(self, *args, **kwargs)',4,0),'成功返回后的尾部钩子','resolution')],{kind:'callback',label:'装饰器尾部钩子'}),
 K(controllerStep,'继承的 controller.step 检查启用、抑制和已注册模型。',[S(C(controllerStep,'self.state.step(is_dummy, is_profile, log_stats=log_stats)',1,1)),L(C(A(controllerFile,'AscendEPLBController.prepare_load'),'self.state = AscendEplbState(',1,1),'此前 state 的实际类型','prior')],{kind:'dispatch'}),
 end(step,'super().step(',5)
 ],{description:'不是每层 record_load 都立即触发一次重排。普通生成路径经后续 sample_tokens 成功返回推进；pool / dummy 的钩子另有范围，本图不把 execute_model 与 sample_tokens 伪装成直接函数调用。'});
const stepRearrange=P('eplb-step-rearrange','窗口推进 → 条件满足才请求重排','step','rebalance','采样窗口、重排周期、是否已有事务','进入 Ascend rearrange；条件不满足则本次跳过',[
 K(step,'维护 Ascend 采样时间轴后委托上游状态机。',[S(C(step,'super().step(',5,0))],{kind:'inheritance',label:'super.step'}),
 K(upStep,'只有到周期且没有进行中的异步重排才调用；这里展示该分支。',[S(C(upStep,'if self.expert_rearrangement_step >= self.expert_rearrangement_step_interval:',15,0),'周期 / 在途事务判断','implementation')],{kind:'dispatch',hint:'self 仍是 AscendEplbState，所以 self.rearrange() 落到 Ascend 覆盖。'}),
 end(rearrange,'if use_custom_async_stats:',10)
 ]);
const toAsync=P('eplb-rearrange-worker','请求重排 → 发布统计并唤醒后台','rebalance','async','本轮逻辑需求统计','后台通过事件接收本轮请求',[
 K(rearrange,'STAIR 自定义异步统计路径不调用 super().rearrange。',[S(C(rearrange,'global_load_stats = self.collect_global_load_stats()',4,0)),L(A(stateFile,'AscendEplbState.collect_global_load_stats'),'聚合逻辑需求'),L(C(rearrange,'result = super().rearrange(',4,0),'其他策略 / 模式的分支')]),
 K(publish,'发布统计快照并 record 事件。',[S(C(publish,'model_state._policy_load_stats = load_stats',9,1),'发布统计','implementation'),S(C(publish,'self.rearrange_event.record()',1,2),'通知后台','result'),L(C(V(upStateFile,'EplbState.start_async_loop'),'self.async_worker = start_async_worker(',4,0),'此前启动线程','prior'),L(C(V(upAsyncFile,'start_async_worker'),'transfer_run_periodically(',5,0),'线程 target 的调用','prior'),L(C(A(patchFile,'_patch_changed_layer_transfer'),'_async_worker.transfer_run_periodically =',1,1),'此前替换后台循环','prior')],{kind:'flow',label:'事件唤醒（非普通调用）'}),
 end(worker,'while state.wait_for_rearrangement(stream):',9)
 ]);
const subprocess=A(policyFile,'StairEplbPolicy._plan_in_subprocess');
const processFile='vllm_ascend/distributed/eplb/policy/_stair_process.py';
const serve=A(processFile,'_serve'),algorithm=A(policyFile,'StairEplbPolicy.plan_rebalance');
const layerPlan=A(policyFile,'StairEplbPolicy.plan_layer');
const workerPolicy=P('eplb-worker-policy','后台循环 → STAIR 规划','async','policy','同一统计快照、当前布局和拓扑','CPU 规划得到副本、位置与来源方案',[
 K(worker,'后台循环请求布局规划。',[S(C(worker,'new_mapping = _async_worker.run_rebalance_experts(',1,0)),L(C(A(patchFile,'_patch_explicit_transfer_execution'),'_async_worker.run_rebalance_experts =',1,1),'此前包装 rebalance 函数','prior')],{kind:'dispatch'}),
 K(rebalance,'自定义统计存在时直接调用 STAIR 旧式多参数入口。',[S(C(rebalance,'target = eplb_state.policy.rebalance_experts(',10,0)),L(A('vllm_ascend/distributed/eplb/policy/factory.py','create_eplb_policy'),'此前 policy 选择','prior')],{kind:'dispatch'}),
 K(policy,'先把统计和当前 placement 变成规划输入。',[S(C(policy,'plan = self.plan_sharded_rebalance(',9,0))]),
 K(plan,'各 EP rank 规划自己的层分片。',[S(C(plan,'local_plan = self._plan_in_subprocess(',8,0))]),
 K(subprocess,'向持久 CPU 子进程发送规划请求，等待响应。',[S(C(subprocess,'send_planner_request(',12,0),'发送与接收位置','implementation'),L(A(processFile,'send_planner_request'),'IPC 序列化入口'),L(C(A(policyFile,'StairEplbPolicy._start_planner_process'),'process = subprocess.Popen(',8,0),'此前子进程入口','prior')],{kind:'flow',label:'进程消息（非直调）'}),
 K(serve,'子进程接收请求后执行核心规划。',[S(C(serve,'request = _receive_planner_request(connection)',2,0),'接收请求','implementation'),S(C(serve,'plan = StairEplbPolicy.plan_rebalance(',9,0))]),
 K(algorithm,'按负载门槛筛层、排序后，调用本层核心规划。',[S(C(algorithm,'gated_imbalance = cls.gated_layer_imbalance(',10,0),'筛选待调整层','implementation'),S(C(algorithm,'for _, _, layer_id in sorted(layer_priority_keys):',4,0),'按优先级进入 plan_layer')]),
 K(layerPlan,'进入层内策略；副本候选、放置和验收在当前模块展开。',[S(C(layerPlan,'def plan_layer(',8,0),'层内核心入口','result')])
 ],{description:'本圆点负责后台 → IPC → 筛层 → plan_layer 入口。下一模块展开核心策略；这里不提前返回 StairPlan。default 的上游策略接口已发生版本变化，不硬接到 STAIR 多参数方法。'});
const policyTransfer=P('eplb-policy-transfer','规划返回 → 逐层搬运权重','policy','transfer','CPU placement 与 source rank/slot 计划','新权重写入接收工作区；尚未发布路由表',[
 K(layerPlan,'本层无可用变化返回 None；选中方案则返回 selected_plan。',[S(C(layerPlan,'if np.array_equal(selected_plan.placement.rank_expert_ids, current_placement):',3,0),'本层返回','result'),L(C(algorithm,'layer_plan = cls.plan_layer(',6,0),'调用方接收；None 则跳过本层','resume')],{kind:'return',label:'返回外层规划'}),
 K(algorithm,'汇总各层目标与来源，再经 IPC 返回并汇总层分片。',[S(C(algorithm,'return StairPlan(',7,0),'汇总策略结果','result'),L(C(serve,'_send_planner_response(connection, response)',1,0),'子进程发送响应','resume'),L(C(subprocess,'return StairPlan(*plan_fields)',1,0),'父进程接回计划','resume'),L(C(plan,'return plan',1,0),'层分片汇总校验后返回','resume')],{type:'state',title:'汇总 StairPlan：沿原路径返回',kind:'return',label:'返回策略入口'}),
 K(policy,'把迁移来源和预测值附在 target 上。',[S(C(policy,'target.source_rank_ids = plan.source_rank_ids',4,0),'携带来源计划','result')],{kind:'return',label:'返回后台 rebalance 包装'}),
 K(rebalance,'将显式来源 target 挂在 communicator，返回后台循环。',[S(C(rebalance,'if _has_explicit_sources(target):',3,0),'暂存迁移计划','result')],{kind:'return',label:'后台逐层执行'}),
 K(worker,'只对 changed_layers 构造对应层的迁移参数。',[S(C(worker,'transfer_kwargs = {',11,0),'同层权重和缓冲','implementation'),S(C(worker,'metadata = _async_worker.transfer_layer(**transfer_kwargs)',1,0)),L(C(A(patchFile,'_patch_explicit_transfer_execution'),'_async_worker.transfer_layer =',1,1),'此前包装 transfer_layer','prior')],{kind:'dispatch'}),
 K(transfer,'显式来源计划存在且非 profile / rank_mapping 分支。',[S(C(transfer,'return stage_explicit_layer_transfer(',12,0))]),
 end(stage,'communicator.execute()',9)
 ]);
const transferCommit=P('eplb-transfer-commit','后台结果就绪 → 前台提交接口核对','transfer','commit','接收区的新权重、pending_result','上游实际提交方法；Ascend 预期挂点存在差异',[
 K(stage,'搬运只写工作区，返回 TransferMetadata。',[S(C(stage,'return TransferMetadata(',8,0),'搬运元数据','result')],{kind:'return',label:'返回后台循环'}),
 K(worker,'同步后发布 pending_result，等待前台消费确认。',[S(C(worker,'model_state.pending_result = _AscendAsyncLayerResult(',11,0,{occurrence:'last'}),'发布就绪结果并等待','result')],{kind:'flow',label:'后续前台轮询（非直调）'}),
 K(upStep,'后续 step 在各 rank 均就绪时调用模型状态方法。',[S(C(upStep,'if eplb_model_state.rebalanced and self._all_ranks_result_ready(',4,0))]),
 K(commit,'当前上游实际是 EplbModelState 的方法。',[S(C(commit,'move_from_buffer(',12,0),'安装权重并提交映射','implementation'),L(C(commit,'result.consumed_event.record()',1,2),'确认消费','result')],{kind:'compatibility',label:'接口对照：不是调用'}),
 K(A(patchFile,'_patch_async_move_to_workspace'),'Ascend b54afa6 读取模块级函数，本站 vLLM 6ed3615 仅有类方法；官方验证配对 c410543 的模块级入口可匹配。',[S(C(A(patchFile,'_patch_async_move_to_workspace'),'original_move = _eplb_state._move_to_workspace',3,0),'预期挂点与本站上游不同','result')],{type:'compatibility',title:'已核对：当前快照提交入口不匹配'})
 ],{description:'本站保留 vLLM 6ed3615 / Ascend b54afa6，橙线为接口差异。Ascend 的官方验证文件指定 vLLM c410543，其模块级提交入口名称与参数可匹配；依据见“前台提交”模块原理页。'});
const commitLookup=P('eplb-commit-lookup','Ascend 提交包装设计 → 刷新当前副本表','commit','lookup','Ascend 预期提交包装内已安装的权重 / 映射','路由表原位刷新，然后才放行接收区复用',[
 K(A(patchFile,'_patch_async_move_to_workspace'),'本图展开插件设计；c410543 具备对应入口，本站 6ed3615 不匹配，保持原快照。',[L(C(A(patchFile,'_patch_async_move_to_workspace'),'_eplb_state._move_to_workspace =',1,0),'插件预期注册位置','binding')],{type:'compatibility',title:'仅展开插件设计：当前配对未挂接',kind:'compatibility',label:'预期包装关系（非运行调用）'}),
 K(commitPatch,'安装权重后调用刷新；消费确认被延后。',[S(C(commitPatch,'refresh_model_routing_tables(model_state, layer_idx)',1,1)),L(C(commitPatch,'deferred_event.flush()',1,1),'刷新完成后才确认消费','resume')]),
 K(refresh,'只刷新已提交层的状态。',[S(C(refresh,'layer_state.refresh_expert_replica_routing_table()',1,2))]),
 end(table,'self.expert_replica_routing_table.copy_(',4)
 ]);
const lookupRouter=P('eplb-lookup-next-router','已提交表 → 后续 MoE 路由','lookup','mapping','保持地址稳定的当前副本表','后续 Top-K 使用同一逻辑专家的有效副本',[
 K(table,'原位更新当前表；它不会调用 Router。',[S(C(table,'self.expert_replica_routing_table.copy_(',4,0),'更新共享数据','result')],{kind:'flow',label:'后续前向读表（数据关系）'}),
 K(base,'下一次层内 Top-K 经过相同映射钩子。',[S(C(base,'topk_ids = self._apply_eplb_mapping(',3,0)),L({repo:'ascend',file:mapping.file,symbol:'MRv2 mapping binding',anchor:'MethodType(_ascend_apply_eplb_mapping',lines:2,before:1},'此前实例方法绑定','prior')],{kind:'dispatch'}),
 end(mapping,'expert_replica_routing_table = eplb_state.expert_replica_routing_table',9)
 ]);
export const eplbPaths=[entry,toMapping,mappingLoad,recordStep,stepRearrange,toAsync,workerPolicy,policyTransfer,transferCommit,commitLookup,lookupRouter];

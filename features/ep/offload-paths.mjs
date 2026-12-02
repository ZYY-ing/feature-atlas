import {A,V,C,S,L,K,path,edge} from './trace-kit.mjs';
import {refs as r,files as f} from './forward-paths.mjs';
const config=A('vllm_ascend/ascend_config.py','AscendConfig.derive_and_validate');
const check=A('vllm_ascend/distributed/expert_transfer/expert_offload_config.py','validate_expert_offload_config');
const utils='vllm_ascend/distributed/expert_transfer/expert_offload_utils.py';
const manager='vllm_ascend/distributed/expert_transfer/expert_offload_manager.py';
const method='vllm_ascend/distributed/expert_transfer/expert_offload_method.py';
const attach=A(utils,'expert_offload_weights'),initialize=A(utils,'initialize'),prepBatch=A(utils,'prepare_batch');
const load=A('vllm_ascend/worker/v2/model_runner.py','NPUModelRunner.load_model');
const binding=A(manager,'LayerOffloadBinding.prepare'),getComm=A(manager,'ExpertOffloadManager.get_comm');
const wrapper=A(method,'ExpertOffloadMoEMethod.apply'),native=A('vllm_ascend/quantization/method_adapters.py','AscendFusedMoEMethod.apply');
const factory=V('vllm/model_executor/layers/fused_moe/layer.py','FusedMoEFactory');
const scope='固定 MRv2 快照的 Offload 独立配置：950，单 worker，TP/DP/PP/PCP/DCP=1，不启用 EP/EPLB/SP；使用支持的 W4A8-MXFP 或 W8A8-MXFP，普通 eager、无共享基础示例。保持同一逻辑 E8/Top2 和 a～d，但不沿用 EP4 进程归属。';
const P=(id,title,from,to,input,output,steps,opt={})=>path(id,title,from,to,input,output,steps,{scope,...opt});
const terminal=(ref,anchor,lines=4)=>K(ref,'到此接口继续主图；源码仍保留完整文件。',[S(C(ref,anchor,lines,0),'本段结果','result')]);
const entry=P('offload-config-entry','部署配置 → Offload 支持检查',null,'offload-check','Offload 配置、硬件与并行参数','通过校验或抛出明确错误',[
 K(config,'Ascend 配置初始化调用专用校验。',[S(C(config,'validate_expert_offload_config(self.expert_offload_config, vc, self)',1,1))]),
 terminal(check,'parallel_config = vllm_config.parallel_config',18)
 ],{boundary:{fromView:'init'},description:'Offload 在部署时先校验；这个入口不是在每层 MoE 前重复执行配置检查。'});
const toAttach=P('offload-check-attach','配置通过 → 模型构造时挂载 Offload','offload-check','offload-attach','已通过校验的配置；模型构造阶段','专家参数保存在主机，执行方法与 Binding 已挂载',[
 K(check,'校验结束后，部署流程继续构造模型；不是校验函数直接调用工厂。',[L(C(check,'conflicts = {',8,0),'配置约束已检查','prior')],{type:'state',title:'配置已通过：接续模型构造',kind:'flow',label:'部署生命周期'}),
 K(factory,'复用部署部分的专家类分发。',[S(C(factory,'routed_experts = routed_experts_cls(',12,0)),L({repo:'ascend',file:'vllm_ascend/utils.py',symbol:'RoutedExperts OOT binding',anchor:'"RoutedExperts": AscendRoutedExperts,',lines:2,before:1},'此前 OOT 绑定','prior')],{kind:'dispatch'}),
 K(A(f.routed,'AscendRoutedExperts.__init__'),'专家构造包在 Offload 权重上下文中。',[S(C(A(f.routed,'AscendRoutedExperts.__init__'),'with expert_offload_weights(self, get_ascend_config()):',2,0))]),
 terminal(attach,'layer.quant_method = ExpertOffloadMoEMethod(',2)
 ],{description:'阶段连接单独标识；模型 / 工厂到专家构造的完整路径已在部署与加载给出，这里只展开 Offload 挂载点。'});
const toRouter=P('offload-attach-router','挂载与加载完成 → 本层 Top-K','offload-attach','router','Offload 包装与主机权重；本批模型输入','逻辑 Top-K；尚未转成驻留槽位 ID',[
 K(attach,'挂载后 checkpoint 按原加载流程完成；本段接续其后的 runner 初始化。',[L(C(attach,'layer._expert_offload_binding = LayerOffloadBinding(',1,0),'构造时挂载 Binding','prior')],{type:'state',title:'接续权重加载完成',kind:'flow',label:'加载生命周期'}),
 K(load,'父类加载和量化后处理结束后，建立统一管理器。',[S(C(load,'expert_offload.initialize(self)',1,1)),L(A(method,'ExpertOffloadMoEMethod.process_weights_after_loading'),'加载后初始化主机 / 驻留存储','prior')]),
 K(initialize,'已启用才创建管理器。',[S(C(initialize,'initialize_expert_offload(runner)',1,0))]),
 K(A(manager,'initialize_expert_offload'),'把各层 Binding 与全层池接到 runner.model。',[S(C(A(manager,'initialize_expert_offload'),'expert_offload_manager.initialize(runner.model)',2,0))]),
 K(A(manager,'ExpertOffloadManager.initialize'),'部署初始化结束，之后各批次先更新阶段标记。',[S(C(A(manager,'ExpertOffloadManager.initialize'),'binding.manager = self',2,1),'绑定与全层池','result'),L(C(A(load.file,'NPUModelRunner.gather_batch_req_state'),'expert_offload.prepare_batch(self, batch_state)',1,0),'每批阶段准备的实际调用者')],{kind:'flow',label:'后续批次阶段'}),
 K(prepBatch,'has_prefill 供 LayerOffloadBinding.prepare 选择工作集。',[S(C(prepBatch,'expert_offload_manager.has_prefill =',1,1),'写本批阶段','result'),L(C(V('vllm/v1/worker/gpu/model_runner.py','GPUModelRunner.execute_model'),'model_output = self.model(**model_inputs)',1,0),'随后在本批 Context 内执行模型')],{kind:'flow',label:'模型内：路由专家'}),
 K(r.routed,'与普通 MoE 一样先 Prepare，再选逻辑专家。',[S(C(r.routed,'topk_weights, topk_ids = self._select_experts(',7,0))]),
 terminal(r.select,'topk_weights, topk_ids = self.router._select_experts(',5)
 ],{description:'从部署到批次是生命周期承接，不是管理器直接调用 Router。模型 → Runner → RoutedExperts 的公共路径沿用一次批次执行；图内保留实际模型入口。'});
const routerResidency=P('offload-router-residency','Top-K → Offload 驻留准备','router','residency','逻辑 Top-K、对应权重包装','进入 LayerOffloadBinding.prepare',[
 K(r.select,'同一 Top-K 返回 routed forward。',[S(C(r.select,'return topk_weights, topk_ids',1,0),'返回逻辑选择','result')],{kind:'return',label:'返回调用者'}),
 K(r.routed,'执行方法已在部署时换成 Offload 包装。',[S(C(r.routed,'fused_experts_results: FusedExpertsResult = self.quant_method.apply(',8,0)),L(C(attach,'layer.quant_method = ExpertOffloadMoEMethod(',2,0),'此前替换方法','prior')],{kind:'dispatch'}),
 K(wrapper,'在原量化执行前先准备本批权重。',[S(C(wrapper,'execution_layer, physical_topk_ids, execution_comm =',1,0))]),
 terminal(binding,'if not manager.has_prefill:',4)
 ]);
const returnViews=C(binding,'manager.get_comm(self, layer.moe_config, self.num_slots)',2,2,{occurrence:'last'});
const residencyExec=P('offload-residency-exec','驻留 / 全层池 → 原量化执行','residency','offload-exec','本批专家并集与工作集容量','一致的执行权重视图、槽位 ID 与执行方法',[
 K(binding,'eager：decode 且并集可容纳才走驻留槽；其余走全层池。',[S(C(binding,'if not manager.has_prefill:',4,0))]),
 K(C(binding,'slot_to_expert, expert_loads = self.plan_expert_loads(',2,0),'保留命中，补齐缺失后再更新映射。',[S(C(binding,'slot_to_expert, expert_loads = self.plan_expert_loads(',2,0),'计划并装入缺失','implementation'),L(A(manager,'LayerOffloadBinding.plan_expert_loads'),'缺失 / 可替换槽位'),L(A(manager,'LayerOffloadBinding.load_resident'),'复制完成后更新槽位表'),L(A('vllm_ascend/distributed/expert_transfer/expert_weight_transfer.py','TorchExpertTransfer.copy_experts'),'实际专家权重复制'),L(A(utils,'ExpertMapBuffer.remap'),'逻辑 ID 到驻留 ID'),S(returnViews,'返回驻留视图与匹配通信对象','result')],{type:'operation',title:'Decode 且 U≤slots：驻留槽',kind:'return',label:'返回执行视图'}),
 K(wrapper,'准备返回后临时安装执行通信实例。',[S(C(wrapper,'_EXTRA_CTX.moe_comm_method = execution_comm',9,0),'super 调用使用本批权重 / ID')],{kind:'inheritance',label:'super.apply'}),
 terminal(native,'def apply(',9)
 ],{description:'Offload 复用的是支持 MXFP 的原量化 scheme 接口，不接到未量化 GMM 示例。驻留 / 全层池都会给同一执行方法交付一致的权重视图。'});
residencyExec.nodes[0].sources=[C(binding,'if not manager.has_prefill:',4,0)];residencyExec.nodes[0].inspection={steps:[{sourceIndex:0,title:'工作集路径判断',role:'implementation',note:'仅展示阶段与容量判断，分支工作在下方节点。'}]};
residencyExec.nodes[1].slot=[1,3];
const pool=A(manager,'FullExpertPool.load_layer');
residencyExec.nodes.push({id:'full-pool',row:1,slot:[4,3],definition:pool,type:'function',purpose:'Prefill 或 U 超容量：装入该层全专家，Top-K 保持逻辑 ID。',sources:[pool]});
residencyExec.edges[0]=edge('n0','n1','decode 且可容纳','conditional',[L(C(binding,'slot_to_expert, expert_loads = self.plan_expert_loads(',2,0),'驻留分支','branch')]);
residencyExec.edges.push(edge('n0','full-pool','prefill / 超容量','conditional',[L(C(binding,'ExpertWeightView(layer, manager.full_pool.load_layer(self))',4,0),'全层池分支','branch')]));
residencyExec.edges.push(edge('full-pool','n2','返回全层视图','return',[S(C(pool,'TorchExpertTransfer.copy_experts(',7,0),'全层池装载','implementation'),L(C(binding,'ExpertWeightView(layer, manager.full_pool.load_layer(self))',4,0),'调用者接回权重、原 Top-K 与全层通信配置','resume')]));
const restore=P('offload-exec-restore','原量化返回 → 恢复上下文与输出','offload-exec','offload-restore','具体量化方案经 AscendFusedMoEMethod.apply 返回的专家结果','原 MoE 通信实例已恢复；进入本层 Finalize',[
 K(native,'具体量化方案返回后，沿 super().apply 返回 Offload 包装。',[L(C(native,'return self.quant_method.apply(',8,0),'具体量化方案的返回位置','result'),L(C(wrapper,'return super().apply(',8,0),'回到 Offload 包装的调用位置','resume')],{kind:'return',label:'返回 Offload 包装'}),
 K(wrapper,'正常 / 异常离开包装都恢复原通信对象。',[S(C(wrapper,'finally:',2,0),'恢复上下文','result')],{kind:'return',label:'正常返回 routed forward'}),
 K(r.routed,'Offload 包装正常返回后，使用恢复的原通信实例做 Finalize。',[S(C(r.routed,'routed_out = _EXTRA_CTX.moe_comm_method.finalize(',5,0)),L(C(r.routed,'fused_experts_results: FusedExpertsResult = self.quant_method.apply(',8,0),'包装返回至此调用者','resume')]),
 terminal(r.finalize,'def finalize(',6)
 ],{description:'接续上一模块的具体量化执行：返回父类 → Offload finally 恢复 original_comm → 正常返回 RoutedExperts → 进入原通信实例的 Finalize。异常同样执行 finally，但不会继续 Finalize。'});
export const offloadPaths=[entry,toAttach,toRouter,routerResidency,residencyExec,restore];

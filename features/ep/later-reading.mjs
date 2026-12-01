// Apply the same source ownership rules to the remaining four transitions.
// Every excerpt remains an immutable range of the pinned original file.
const moe='vllm/model_executor/layers/fused_moe/',worker='vllm_ascend/worker/worker.py';
const models='vllm/model_executor/models/',loaders='vllm/model_executor/model_loader/';
const R=(repo,file,symbol,anchor,lines=6,before=2)=>({repo,file,symbol,scope:symbol,within:symbol.includes('.')?symbol.split('.')[0]:undefined,anchor,lines,before,...(symbol==='RoutedExperts.weight_loader'?{scope:undefined,occurrence:'last'}:{})});
const V=(file,symbol,anchor,lines=6,before=2)=>R('vllm',file,symbol,anchor,lines,before);
const A=(file,symbol,anchor,lines=6,before=2)=>R('ascend',file,symbol,anchor,lines,before);
const item=(source,title,role='callsite',extra={})=>({source,title,role,note:'当前节点中说明此项调用或返回关系的关键源码。',...extra});
const link=(source,title,role='resolution')=>item(source,title,role,{display:'link'});
export function applyLaterReadingRules(paths){
 const path=id=>paths.find(p=>p.id===id),node=(p,id)=>p.nodes.find(n=>n.id===id);
 const get=(p,from,to)=>{const e=p.edges.find(e=>e.from===from&&e.to===to);if(!e)throw Error('Unknown source edge '+p.id+':'+from+'>'+to);return e};
 const prior=e=>e.reading.steps.filter(s=>s.role==='prior').map(s=>({...s,source:e.sources[s.sourceIndex]}));
 const write=(e,items,summary=e.reading?.summary,hint=e.reading?.hint)=>{
  e.sources=items.map(i=>i.source);e.reading={summary,steps:items.map(({source,sourceIndex,...i},idx)=>({...i,sourceIndex:idx})),...(hint?{hint}:{})};
 };
 const set=(p,from,to,items,summary,hint)=>write(get(p,from,to),items,summary,hint);
 const terminal=(n,items,description)=>{n.sources=items.map(i=>i.source);n.terminal={description,steps:items.map(({source,...i},idx)=>({...i,sourceIndex:idx}))};};
 const factory=path('groups-factory'),placement=path('factory-placement'),setup=path('placement-setup'),weights=path('setup-weights');
 // Return locations stop before the next node's new call.
 set(factory,'ep','npu-init',[
  item(A(worker,'NPUWorker._init_device','return device',1,6),'设备初始化返回','resume'),
  item(A(worker,'NPUWorker.init_device','self.device = self._init_device()',1,4),'返回 init_device','resume')]);
 set(factory,'workspace','make-runner',[item(A(worker,'NPUWorker._init_workspace_and_model_runner','self.model_runner = self._make_model_runner()',2,2),'创建并保存 model runner')]);
 set(factory,'make-runner','npu-runner',[item(A(worker,'NPUWorker._make_model_runner','model_runner = NPUModelRunner(',1,2),'导入并实例化 MRv2 Runner')]);
 set(factory,'npu-runner','proc',[item(A(worker,'NPUWorker._make_model_runner','return model_runner',1,4),'返回已创建的 Runner','resume')]);
 set(factory,'proc','wrapper-forward',[item(V('vllm/v1/executor/multiproc_executor.py','WorkerProc.__init__','self.worker.load_model()',2,1),'发起模型加载')]);
 // Resolve loader / model classes without repeating the later method bodies.
 const loaderEdge=get(factory,'upstream-load','loader-load');
 const loaderOld=loaderEdge.sources;
 set(factory,'upstream-load','loader-load',[
  item(V('vllm/v1/worker/gpu/model_runner.py','GPUModelRunner.load_model','model_loader = get_model_loader(',1,3),'选择加载器'),
  link(loaderOld[1],'默认加载器映射','prior'),
  link(loaderOld[2],'DefaultModelLoader 的继承关系','prior'),
  item(V('vllm/v1/worker/gpu/model_runner.py','GPUModelRunner.load_model','self.model = model or model_loader.load_model(',4,1),'调用继承的 load_model')]);
 set(factory,'loader-load','create',[item(V(loaders+'base_loader.py','BaseModelLoader.load_model','model = self.create_model(',5,2),'创建模型')]);
 const modelEdge=get(factory,'initialize','model'),modelPrior=prior(modelEdge);
 set(factory,'initialize','model',[
  item(V(loaders+'utils.py','initialize_model','model_class, _ = get_model_architecture(model_config)',2,1),'解析模型类'),
  link(V(loaders+'utils.py','get_model_architecture','model_cls_and_arch = _get_model_architecture(model_config)',3,3),'架构解析入口'),
  item(V(loaders+'utils.py','initialize_model','model = model_class(vllm_config=vllm_config, prefix=prefix)',3,3),'创建模型对象'),
  ...modelPrior]);
 set(factory,'backbone','layers',[item(V(models+'deepseek_v2.py','DeepseekV2Model.__init__','self.start_layer, self.end_layer, self.layers = make_layers(',10,2),'传入本地层构造回调')]);
 const layersEdge=get(factory,'layers','decoder'),lambdaSource=layersEdge.sources[1];
 set(factory,'layers','decoder',[
  item(V(models+'utils.py','make_layers','layer_fn(prefix=f"{prefix}.{idx}")',5,3),'调用 layer_fn','callsite'),
  link(lambdaSource,'layer_fn 对应的 lambda')]);
 // The mapping function already produces the map; a second result box adds no call.
 const determine=node(placement,'determine');
 terminal(determine,[
  item(V(moe+'expert_map_manager.py','determine_expert_map','base_experts = global_num_experts // ep_size',13,1),'计算本地数量与 linear 映射','implementation'),
  item(V(moe+'expert_map_manager.py','determine_expert_map','return (local_num_experts, expert_map, expert_mask)',1,0),'返回专家映射','result')
 ],'本段到专家归属计算完成。');
 determine.purpose='linear 分配本地 2 个槽；当前进程 E4→0、E5→1。';
 placement.edges=placement.edges.filter(e=>e.from!=='map'&&e.to!=='map');placement.nodes=placement.nodes.filter(n=>n.id!=='map');
 const configEdge=get(placement,'config','resume');
 write(configEdge,configEdge.reading.steps.filter(s=>s.sourceIndex!==2).map(s=>({...s,source:configEdge.sources[s.sourceIndex]})));
 // The factory passes the computed map into config and the expert owner.
 const expertEdge=get(setup,'factory','ascend-experts'),expertPrior=prior(expertEdge);
 const oot=V('vllm/model_executor/custom_op.py','PluggableLayer.__new__','if layer_class_name not in op_registry_oot:',11,0);
 set(setup,'factory','ascend-experts',[
  item(V(moe+'layer.py','FusedMoEFactory','moe_config = (moe_config_cls or FusedMoEConfig)(',14,0),'将本地专家数写入 MoE 配置','implementation'),
  item(V(moe+'layer.py','FusedMoEFactory','elif routed_experts_cls is None:',2,0),'选择默认专家类','implementation'),
  item(V(moe+'layer.py','FusedMoEFactory','routed_experts = routed_experts_cls(',6,0),'创建专家权重拥有者'),
  item(oot,'按 OOT 注册表解析类','resolution'),
  ...expertPrior]);
 // Allocation and its completed-state box describe the same constructor work.
 const allocation=V(moe+'routed_experts.py','RoutedExperts.__init__','self.quant_method.create_weights(layer=self, **moe_quant_params)',1,12);
 const returnEdge={...get(setup,'parameters','resume'),from:'upstream-experts',label:'专家构造返回',kind:'return'};
 write(returnEdge,[item(allocation,'绑定加载回调并分配本地参数','implementation')],'参数创建后，专家构造沿调用栈返回工厂。','参数创建后，专家构造沿栈返回工厂。');
 setup.edges=setup.edges.filter(e=>e.from!=='parameters'&&e.to!=='parameters');setup.edges.push(returnEdge);
 setup.nodes=setup.nodes.filter(n=>n.id!=='parameters');
 const runnerEdge=get(setup,'resume','ascend-runner'),runnerPrior=prior(runnerEdge);
 set(setup,'resume','ascend-runner',[
  item(V(moe+'layer.py','FusedMoEFactory','if runner_cls is None:',9,0),'选择并创建 Runner'),
  link(oot,'共用 OOT 类解析'),
  ...runnerPrior.map(s=>({...s,display:'link'}))]);
 set(setup,'upstream-runner','runner-resume',[
  item(V(moe+'runner/moe_runner.py','MoERunner.__init__','self.moe_config = moe_config',10,1),'保存配置与组件引用','implementation'),
  item(V(moe+'runner/moe_runner.py','MoERunner.__init__','register_layer_for_moe_forward_op(get_current_vllm_config(), self)',1,6),'父类构造末尾','resume')]);
 set(setup,'runner-resume','comm',[
  item(A('vllm_ascend/ops/fused_moe/fused_moe.py','AscendMoERunner.__init__','setup_moe_comm_method(self.moe_config)',4,0),'注册本层通信实例')]);
 // Keep only stack returns here. The subsequent node owns load_weights.
 const finish=get(weights,'setup','returned');
 write(finish,finish.reading.steps.filter(s=>[1,2,3].includes(s.sourceIndex)).map(s=>({...s,source:finish.sources[s.sourceIndex]})));
 set(weights,'returned','default',[
  item(V(loaders+'base_loader.py','BaseModelLoader.load_model','self.load_weights(model, model_config)',2,3),'调用 checkpoint 加载')]);
 set(weights,'default','causal',[
  item(V(loaders+'default_loader.py','DefaultModelLoader.load_weights','loaded_weights = model.load_weights(',5,2),'交给模型 load_weights')]);
 set(weights,'module','model',[
  item(V(models+'utils.py','AutoWeightsLoader._load_module','if child_prefix in child_modules:',4,0),'按 model 前缀递归','implementation'),
  item(V(models+'utils.py','AutoWeightsLoader._load_module','if module != self.module:',4,0),'调用子模块加载接口','resolution')]);
 const callback=get(weights,'model','weight-loader');
 write(callback,callback.reading.steps.map(s=>({...s,source:callback.sources[s.sourceIndex],...(s.role==='prior'?{display:'link'}:{})})));
 set(weights,'weight-loader','mapping',[
  item(V(moe+'routed_experts.py','RoutedExperts.weight_loader','expert_id = self._map_global_expert_id_to_local_expert_id(global_expert_id)',2,4),'全局专家 ID 转本地 ID')]);
 set(weights,'manager-map','local?',[
  item(V(moe+'expert_map_manager.py','ExpertMapManager.map_global_to_local','return self._expert_map[global_id].item()',1,3),'返回映射值','implementation')]);
 const local=node(weights,'local?');
 local.sources=[V(moe+'routed_experts.py','RoutedExperts.weight_loader','if expert_id == -1 and not use_global_sf:',1,5)];
 local.inspection={steps:[{sourceIndex:0,title:'本地性判断',note:'普通专家权重检查 local ID；分支操作由后续节点展示。',role:'implementation'}]};
 const skipped=node(weights,'skip');
 terminal(skipped,[item(V(moe+'routed_experts.py','RoutedExperts.weight_loader','if expert_id == -1 and not use_global_sf:',3,0),'非本地专家提前返回','result')],'本段在非本地专家跳过写入处结束。');
 // Remove overlap between the slot selection and later weight type branches.
 const writeNode=node(weights,'write');
 writeNode.sources[0]=V(moe+'routed_experts.py','RoutedExperts.weight_loader','expert_data = param.data if full_load else param.data[expert_id]',1,4);
 // Close visual gaps left by merged pure-state boxes; same-row pairs stay paired.
 for(const p of [placement,setup]){const rows=[...new Set(p.nodes.map(n=>n.row))].sort((a,b)=>a-b);for(const n of p.nodes)n.row=rows.indexOf(n.row);}
}

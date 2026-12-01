import {integrateSPPaths} from './sp-paths.mjs';
import {eplbPaths} from './eplb-paths.mjs';
import {offloadPaths} from './offload-paths.mjs';
import {applyEdgeReading} from './edge-reading.mjs';
import {callPath} from './call-path.mjs';
import {batchPaths} from './batch-paths.mjs';
import {forwardPaths} from './forward-paths.mjs';
import {routingPaths} from './routing-paths.mjs';
import {communicationPaths} from './communication-paths.mjs';
// Only the EP reading profile is rendered. Helpers needed to resolve the next
// call remain explicit; unrelated executor/model branches stay in source only.
const g=callPath.groups.map(s=>s.edges),worker='vllm_ascend/worker/worker.py';
const parallel='vllm/distributed/parallel_state.py',moe='vllm/model_executor/layers/fused_moe/';
const fn=(repo,file,symbol,lines=10)=>({repo,file,symbol,scope:symbol,within:symbol.includes('.')?symbol.split('.')[0]:undefined,anchor:'def '+symbol.split('.').at(-1)+'(',lines});
const at=(base,anchor,lines=8)=>({...base,anchor,lines});
const node=(id,row,definition,purpose,options={})=>({id,row,definition,purpose,type:'function',sources:[definition],...options});
const edge=(from,to,label,kind='call',sources=[],options={})=>({from,to,label,kind,sources,...options});
const proc=g[0][0].from,init=g[0][2].from,device=g[0][3].from,env=g[0][4].from,ensure=g[0][5].from,groups=g[0][5].to;
const scope=callPath.scope+' 本图只追 EP 主路径：新建模型、当前层为 MoE、普通 NPU worker、EP4/E8、无冗余、linear 放置。encoder-only、elastic scale-up、复用已有 model、Dense 层及通用子类适配分支不画出。常规函数返回省略；关键初始化返回和 OOT 绑定明确标注。';
const isReady=at(ensure,'if not model_parallel_is_initialized():',14),checks=at(ensure,'assert get_tensor_model_parallel_world_size()',24);
const start={
 id:'startup-groups',title:'WorkerProc → 建立 EP 通信组',scope,
 description:'只追 EP 建组：WorkerProc 初始化设备，经 Ascend worker 回到上游建组。保留“已有组只校验”这一相关判断；worker 创建细节在入口源码中。',
 nodes:[
  node('proc',0,proc,'init_worker 已创建真实 worker，再调用 init_device。',{sources:[at(proc,'wrapper.init_worker(all_kwargs)',5),g[0][0].site,fn('vllm','vllm/v1/worker/worker_base.py','WorkerWrapperBase.init_worker')]}),
  node('wrapper-device',1,g[0][0].to,'包装层转发给已经创建的 NPUWorker。',{sources:[g[0][1].site,...g[0][1].support]}),
  node('npu-init',1,init,'进入 NPU 初始化。',{sources:[g[0][2].site]}),
  node('device',2,device,'设置设备后进入分布式初始化。',{sources:[g[0][3].site]}),
  node('environment',3,env,'默认分布式环境就绪后，请求模型并行组。',{sources:[g[0][4].site]}),
  node('ensure',4,ensure,'未初始化则创建；已有组则检查尺寸。',{sources:[isReady,checks]}),
  node('ready?',5,isReady,'判断 _TP 与 _PP 是否已存在，不是根据专家数量判断。',{title:'模型并行组已初始化？',type:'decision'}),
  node('checks',6,checks,'只检查 TP/PP/PCP/DCP 大小，不重新建组。',{title:'校验已有组',type:'operation',slot:[4,3]}),
  node('initialize',7,groups,'本图只追 MoE 模型的 EP 创建部分。',{sources:[at(groups,'assert _EP is None, "expert parallel group is already initialized"',32)]}),
  node('members',8,at(groups,'assert _EP is None, "expert parallel group is already initialized"',16),'固定 PP，组合 DP×PCP×TP；统一示例得到 [0,1,4,5]。',{title:'计算 EP 成员',type:'operation'}),
  node('make-group',9,fn('vllm',parallel,'init_model_parallel_group'),'创建 GroupCoordinator。',{sources:[g[1][0].site,fn('vllm',parallel,'init_model_parallel_group')]}),
  node('ep',10,g[1][0].site,'保存 _EP；global 4 在本组中的 EP rank 为 2。',{title:'EP 通信组可用',type:'state'}),
 ],
 edges:[
  edge('proc','wrapper-device','init_device','call',[g[0][0].site]),edge('wrapper-device','npu-init','转发','dispatch',[g[0][1].site]),
  edge('npu-init','device','调用','call',[g[0][2].site]),edge('device','environment','调用','call',[g[0][3].site]),edge('environment','ensure','请求建组','call',[g[0][4].site]),
  edge('ensure','ready?','判断','flow',[isReady]),edge('ready?','checks','是','conditional',[checks]),edge('ready?','initialize','否','conditional',[g[0][5].site],{side:'left'}),
  edge('initialize','members','EP 分支','flow',[at(groups,'if config.model_config is None or config.model_config.is_moe:',12)]),edge('members','make-group','创建组','flow',[g[1][0].site]),edge('make-group','ep','保存 _EP','flow',[g[1][0].site]),
 ]
};
const ctorRunner=fn('ascend','vllm_ascend/worker/v2/model_runner.py','NPUModelRunner.__init__');
const load=g[2][0].from,npuLoad=g[2][0].to,gpuLoad=g[2][1].to,baseLoad=g[2][3].to,create=g[2][4].to,initialize=g[2][5].to;
const modelCtor=g[3][0].to,backbone=g[3][1].to,decoder=g[3][2].to,moeCtor=g[3][3].to,ascendFactory=g[4][0].from,factory=g[4][0].to;
const reg=fn('ascend','vllm_ascend/utils.py','register_ascend_customop'),ootSources=g[5][1].support;
const calc=fn('vllm',moe+'expert_map_manager.py','ExpertMapManager._calculate_expert_maps');
const determine=fn('vllm',moe+'expert_map_manager.py','determine_expert_map');
const after={
 id:'groups-factory',title:'EP 建组完成 → MoE 执行管线',scope,
 description:'只保留当前 MoE 层的 EP 主路径：初始化返回 → 加载/构造模型 → Ascend 工厂接入 → 专家归属、参数和通信管线。没有画出的通用分支可在源码中查看。',
 nodes:[
  node('ep',0,g[1][0].site,'上游 EP 与 Ascend 专用组已建立，分布式初始化返回 init_device。',{title:'建组阶段已完成',type:'state',sources:[g[1][0].site]}),
  node('npu-init',0,init,'建组返回后继续创建 runner。',{sources:[g[0][2].site,g[1][1].site]}),
  node('workspace',1,g[1][1].to,'保存后续 load_model 使用的 runner。',{sources:[g[1][2].site]}),
  node('make-runner',2,g[1][2].to,'本图普通分支选择 worker/v2 的 NPUModelRunner。',{sources:[g[1][3].site]}),
  node('npu-runner',3,ctorRunner,'构造 MRv2 runner，随后沿初始化栈返回。',{sources:[ctorRunner,g[1][3].site]}),
  node('proc',4,proc,'init_device 完整返回后继续 load_model。',{sources:[g[1][4].site,...g[1][4].support]}),
  node('wrapper-forward',5,fn('vllm','vllm/v1/worker/worker_base.py','WorkerWrapperBase.__getattr__'),'load_model 属性转发到真实 NPUWorker。'),
  node('worker-load',5,load,'委托保存的 model_runner。',{sources:[g[2][0].site]}),
  node('ascend-load',6,npuLoad,'Ascend 适配后委托上游 MRv2。',{sources:[g[2][1].site]}),
  node('upstream-load',7,gpuLoad,'取得默认 loader，进入继承的 load_model；不是切到 GPU。',{sources:[g[2][2].site,...g[2][2].support,g[2][2].to,g[2][3].site,...g[2][3].support]}),
  node('loader-load',8,baseLoad,'先 create_model，模型构造返回后再 load_weights。',{sources:[g[2][4].site,at(baseLoad,'self.load_weights(model, model_config)',5)]}),
  node('create',9,create,'调用公共模型构造入口。',{sources:[g[2][5].site]}),
  node('initialize',10,initialize,'本示例架构解析为 DeepseekV2ForCausalLM。',{sources:[g[3][0].site,fn('vllm','vllm/model_executor/model_loader/utils.py','get_model_architecture'),...g[3][0].support]}),
  node('model',11,modelCtor,'通过 model_cls 构造主干。',{sources:[g[3][1].site,...g[3][1].support]}),
  node('backbone',12,backbone,'按 PP 本地层范围创建层。',{sources:[g[3][2].site]}),
  node('layers',13,fn('vllm','vllm/model_executor/models/utils.py','make_layers'),'执行模型传入的 layer_fn 构造回调。',{sources:g[3][2].support}),
  node('decoder',14,decoder,'本图只跟踪 is_moe_layer 为真的当前层。',{sources:[at(decoder,'is_moe_layer = (',6),g[3][3].site]}),
  node('moe',15,moeCtor,'调用已被 Ascend 替换绑定的工厂名称。',{sources:[g[3][4].site]}),
  node('factory-binding',15,g[3][4].support[0],'启动时替换工厂绑定，不是每层重新打补丁。',{title:'工厂绑定（预先完成）',type:'binding'}),
  node('ascend-factory',16,ascendFactory,'准备 Router 和专家类，再调用保存的原始上游工厂。',{sources:[at(ascendFactory,'if router is None:',22),at(ascendFactory,'routed_experts_cls = _adapt_routed_experts_cls(',5),g[4][0].site,...g[4][0].support]}),
  node('factory',17,factory,'① 计算映射；② 创建权重拥有者；③ 创建 Runner。',{sources:[g[5][0].site,g[5][1].site,g[5][2].site]}),
 ],
 edges:[
  edge('ep','npu-init','沿栈返回','return',[g[0][2].site,g[1][1].site]),edge('npu-init','workspace','继续调用','call',[g[1][1].site]),edge('workspace','make-runner','调用','call',[g[1][2].site]),edge('make-runner','npu-runner','构造','call',[g[1][3].site]),
  edge('npu-runner','proc','初始化返回','return',[g[1][3].site,g[1][4].site]),edge('proc','wrapper-forward','load_model 转发','dispatch',[g[1][4].site,...g[1][4].support]),edge('wrapper-forward','worker-load','属性转发','dispatch',g[1][4].support),
  edge('worker-load','ascend-load','调用','call',[g[2][0].site]),edge('ascend-load','upstream-load','super 调用','inheritance',[g[2][1].site]),edge('upstream-load','loader-load','默认 loader','inheritance',[g[2][3].site,...g[2][3].support]),edge('loader-load','create','创建模型','call',[g[2][4].site]),edge('create','initialize','调用','call',[g[2][5].site]),
  edge('initialize','model','架构解析','dispatch',[g[3][0].site,...g[3][0].support]),edge('model','backbone','构造主干','dispatch',[g[3][1].site]),edge('backbone','layers','创建本地层','call',[g[3][2].site]),edge('layers','decoder','layer_fn 回调','callback',g[3][2].support),edge('decoder','moe','当前 MoE 层','conditional',[g[3][3].site]),
  edge('factory-binding','moe','启动时替换','binding',g[3][4].support),edge('moe','ascend-factory','替换后的调用','registration',[g[3][4].site,...g[3][4].support]),edge('ascend-factory','factory','原始工厂别名','call',[g[4][0].site,...g[4][0].support],{callName:'_original_FusedMoE'}),

 ]
};


// Boundaries follow execution time: register → groups → factory entry → map →
// parameter/runner construction → checkpoint loading. Returning is not calling.
const baseWorker='vllm/v1/worker/worker_base.py',utils='vllm_ascend/utils.py';
const workerCtor=fn('ascend',worker,'NPUWorker.__init__'),wrapperInit=fn('vllm',baseWorker,'WorkerWrapperBase.init_worker');
const patch='vllm_ascend/patch/platform/patch_fused_moe.py';
const raw=(repo,file,symbol,anchor,lines=8)=>({repo,file,symbol,anchor,lines});
const patchImport=raw('ascend','vllm_ascend/patch/worker/__init__.py','worker patch imports','import vllm_ascend.patch.worker.patch_fused_moe',3);
const reusePatch=raw('ascend','vllm_ascend/patch/worker/patch_fused_moe.py','reuse platform patch','import vllm_ascend.patch.platform.patch_fused_moe',3);
const factoryBinding=g[3][4].support[0];
const registry=at(reg,'CustomOp.register_oot(_decorated_op_cls=op_cls, name=name)',4);
const registered=at(reg,'"MoERunner": AscendMoERunner,',5);
const startup={id:'startup-registration',title:'启动 → Ascend 接入上游接口',scope,
 description:'WorkerProc 先创建真实 NPUWorker。其构造函数导入工厂补丁、注册 OOT 类；此时尚未建立 EP 组，也未分配专家。',boundary:{from:null,to:'registration',input:'WorkerProc 的 worker_cls 与配置',output:'工厂绑定和 OOT 类注册就绪'},
 nodes:[
 node('proc',0,proc,'先创建 worker 包装层，再调用 init_worker。',{sources:[at(proc,'wrapper.init_worker(all_kwargs)',4)]}),
 node('wrapper',1,wrapperInit,'解析 worker_cls，构造真实 NPUWorker。',{sources:[at(wrapperInit,'worker_class: type[WorkerBase] = resolve_obj_by_qualname(',6),at(wrapperInit,'self.worker = worker_class(**kwargs)',4)]}),
 node('ctor',1,workerCtor,'先 adapt_patch，再 register_ascend_customop。',{sources:[at(workerCtor,'adapt_patch()',3),at(workerCtor,'register_ascend_customop(vllm_config)',3)]}),
 node('adapt',2,fn('ascend',utils,'adapt_patch'),'普通 worker 导入补丁包。'),
 node('binding',3,patchImport,'worker 补丁复用 platform 中的工厂适配，避免重复包装。',{title:'导入工厂补丁并替换绑定',type:'binding',sources:[patchImport,reusePatch,factoryBinding,...g[4][0].support]}),
 node('resume',4,at(workerCtor,'register_ascend_customop(vllm_config)',3),'导入返回，继续 worker 构造函数。',{title:'回到 NPUWorker 构造',type:'state'}),
 node('register',5,reg,'建立 MoERunner / RoutedExperts 到 Ascend 类的对应关系。',{sources:[registered,registry]}),
 node('oot',5,fn('vllm','vllm/model_executor/custom_op.py','CustomOp.register_oot'),'将类写入 OOT 注册表，之后实例化时查询。',{sources:[fn('vllm','vllm/model_executor/custom_op.py','CustomOp.register_oot'),...ootSources]}),
 ],edges:[
 edge('proc','wrapper','init_worker','call',[at(proc,'wrapper.init_worker(all_kwargs)',4)]),
 edge('wrapper','ctor','worker_cls 解析','dispatch',[at(wrapperInit,'self.worker = worker_class(**kwargs)',4),at(wrapperInit,'worker_class: type[WorkerBase] = resolve_obj_by_qualname(',6)]),
 edge('ctor','adapt','调用','call',[at(workerCtor,'adapt_patch()',3)]),edge('adapt','binding','导入执行','flow',[fn('ascend',utils,'adapt_patch'),patchImport,reusePatch,factoryBinding]),
 edge('binding','resume','导入返回','return',[at(workerCtor,'adapt_patch()',3),at(workerCtor,'register_ascend_customop(vllm_config)',3)]),edge('resume','register','调用','call',[at(workerCtor,'register_ascend_customop(vllm_config)',3)]),
 edge('register','oot','写注册表','call',[registry,registered])
 ]};
const toGroups={...start,id:'registration-groups',title:'接口注册完成 → 建立 EP 通信组',
 description:'NPUWorker 构造及 init_worker 返回后，WorkerProc 才继续 init_device。注册类和建立通信组是两项先后发生的工作；EP 组在上游 initialize_model_parallel 中创建。',
 boundary:{from:'registration',to:'groups',input:'真实 worker 已创建，接口已注册',output:'EP 成员和组内 rank 可用'},
 nodes:[node('registered',0,registered,'注册完成后，沿 worker 构造 → init_worker 返回启动器。',{title:'Ascend 接口已接入',type:'state',sources:[registered,at(wrapperInit,'self.worker = worker_class(**kwargs)',4)]}),...start.nodes.map(n=>({...n,row:n.row+1}))],
 edges:[edge('registered','proc','构造 / 包装返回','return',[at(proc,'wrapper.init_worker(all_kwargs)',9),at(wrapperInit,'self.worker = worker_class(**kwargs)',4)]),...start.edges]};

// Upstream EP creation returns to the Ascend worker, which also initializes
// the dedicated MC2 group before device initialization can finish.
const ascendGroups=fn('ascend','vllm_ascend/distributed/parallel_state.py','init_ascend_model_parallel');
const ascendGroupSite=at(env,'init_ascend_model_parallel(self.parallel_config, self.vllm_config.engram_config)',3);
const mc2Group=at(ascendGroups,'_MC2 = init_model_parallel_group(',2);
toGroups.description='接口注册返回 WorkerProc 后，init_device 先调用上游建立 EP 组，再回 Ascend 建立 MC2 专用组。两个组可有相同成员，但不是同一个通信组对象。';
toGroups.boundary.output='上游 EP 组与 Ascend MC2 专用组就绪；当前 EP rank=2';
toGroups.nodes.push(
 node('environment-resume',12,ascendGroupSite,'ensure 返回 worker 的分布式初始化，再建立 Ascend 专用组。',{title:'回到 Ascend 分布式初始化',type:'state'}),
 node('ascend-groups',13,ascendGroups,'普通新建分支按当前拓扑构造 MC2 等平台组；这里只展开 EP 相关的 MC2。',{sources:[ascendGroups,at(ascendGroups,'# EP like group ranks',15)]})
);
toGroups.edges.push(edge('ep','environment-resume','ensure 沿栈返回','return',[g[0][4].site,ascendGroupSite]),edge('checks','environment-resume','校验返回','return',[checks,ascendGroupSite]),edge('environment-resume','ascend-groups','平台建组','call',[ascendGroupSite]));
const toFactory={...after,title:'EP 建组完成 → 进入 MoE 工厂',
 description:'建组沿栈返回设备初始化，再由 WorkerProc 发起模型加载。沿 MRv2 loader 和当前 MoE 层的构造，进入 Ascend 包装后调用原始 FusedMoEFactory；本圆点到工厂入口为止。',
 boundary:{from:'groups',to:'factory',input:'EP 组已就绪',output:'进入上游 FusedMoEFactory，尚待计算专家归属'},
 nodes:after.nodes.filter(n=>n.row<=17&&n.id!=='factory-binding').map(n=>n.id==='ep'?{...n,sources:[g[1][0].site,ascendGroupSite,mc2Group]}:n.id==='factory'?{...n,purpose:'工厂入口；下一段从这里计算并行配置和专家映射。',sources:[factory]}:n)};
toFactory.edges=after.edges.filter(e=>toFactory.nodes.some(n=>n.id===e.from)&&toFactory.nodes.some(n=>n.id===e.to));

const modelPatch='vllm_ascend/patch/worker/patch_deepseek_v2.py';
const modelAdapter=fn('ascend',modelPatch,'_patched_deepseek_v2_model_init');
const modelBinding=raw('ascend',modelPatch,'DeepseekV2Model constructor binding','DeepseekV2Model.__init__ = _patched_deepseek_v2_model_init',3);
const modelOriginal=raw('ascend',modelPatch,'original model constructor alias','_original_deepseek_v2_model_init = DeepseekV2Model.__init__',3);
toFactory.nodes=toFactory.nodes.map(n=>({...n,row:n.row>=12?n.row+1:n.row}));
toFactory.nodes.splice(toFactory.nodes.findIndex(n=>n.id==='backbone'),0,node('model-adapter',12,modelAdapter,'启动时替换的主干构造包装；先调用保存的上游原始构造，后处理不在本段展开。',{sources:[modelAdapter,modelBinding,modelOriginal]}));
toFactory.edges=toFactory.edges.filter(e=>!(e.from==='model'&&e.to==='backbone'));
toFactory.edges.push(edge('model','model-adapter','已绑定构造包装','registration',[g[3][1].site,modelBinding]),edge('model-adapter','backbone','原始构造别名','call',[modelAdapter,modelOriginal],{callName:'_original_deepseek_v2_model_init'}));
toFactory.edges.find(e=>e.from==='ep'&&e.to==='npu-init').sources.push(ascendGroupSite,mc2Group);
const parallelMake=fn('vllm',moe+'layer.py','make_parallel_config');
const configMake=fn('vllm',moe+'config.py','FusedMoEParallelConfig.make');
const factoryParallel=at(factory,'moe_parallel_config = make_parallel_config(',12);
const epConfig=at(configMake,'use_ep = (',50);
const mapCtor=g[5][0].to,linear=at(determine,'if expert_placement_strategy == "linear":',8);
const toPlacement={id:'factory-placement',title:'MoE 工厂入口 → 确定专家归属',scope,
 description:'先确认本层是否真正启用 EP，再由 ExpertMapManager 计算全局专家到本地槽位的映射。此处只算归属，还没有写入 checkpoint。',
 boundary:{from:'factory',to:'placement',input:'本层专家数及物理并行配置',output:'local_num_experts 与 expert_map'},
 nodes:[node('factory',0,factory,'先计算本层 MoE 的并行方式。',{sources:[factoryParallel]}),node('parallel',1,parallelMake,'读取 TP/DP/PCP 的大小，交给 MoE 配置。',{sources:[at(parallelMake,'moe_parallel_config = FusedMoEParallelConfig.make(',10)]}),
 node('config',2,configMake,'enable_expert_parallel 生效时，将扁平 TP×DP×PCP 作为 EP；专家内部 TP 变为 1。',{sources:[epConfig]}),
 node('resume',3,factoryParallel,'返回工厂，当前示例 ep_size=4、ep_rank=2、专家 TP=1；再创建映射管理器。',{title:'回到工厂：EP 配置可用',type:'state',sources:[factoryParallel,g[5][0].site]}),
 node('manager',4,mapCtor,'保存 E8 / EP4 / rank2 / linear 等配置。',{sources:[at(mapCtor,'self._calculate_expert_maps()',4)]}),
 node('calculate',5,calc,'传入 ep_size、ep_rank、全局专家数。',{sources:[at(calc,') = determine_expert_map(',11)]}),
 node('determine',6,determine,'计算本地专家数量和连续区间。',{sources:[at(determine,'base_experts = global_num_experts // ep_size',18),at(determine,'return (local_num_experts, expert_map, expert_mask)',3)]}),
 node('map',7,linear,'global 4 的 E4→0、E5→1；其余为 -1，本层共 2 个本地槽。',{title:'专家归属已确定',type:'state'})],
 edges:[edge('factory','parallel','计算配置','call',[factoryParallel]),edge('parallel','config','make','call',[at(parallelMake,'moe_parallel_config = FusedMoEParallelConfig.make(',10)]),edge('config','resume','配置返回','return',[epConfig,at(parallelMake,'return moe_parallel_config',3),factoryParallel]),
 edge('resume','manager','创建管理器','call',[g[5][0].site]),edge('manager','calculate','计算映射','call',[at(mapCtor,'self._calculate_expert_maps()',4)]),edge('calculate','determine','EP 与专家数','call',[at(calc,') = determine_expert_map(',11)]),edge('determine','map','linear 结果','flow',[linear])]};
const upExperts=fn('vllm',moe+'routed_experts.py','RoutedExperts.__init__');
const allocate=at(upExperts,'self.quant_method.create_weights(layer=self, **moe_quant_params)',5);
const loaderBinding=at(upExperts,'"weight_loader": self.weight_loader,',9);
const runner=g[5][2].to,comm=g[5][3].to;
const configRef=at(factory,'num_local_experts=expert_map_manager.local_num_experts,',8);
const toSetup={id:'placement-setup',title:'专家归属 → 构建 MoE 执行管线',scope,
 description:'映射计算返回工厂。工厂先构造专家权重拥有者、分配本地参数，再构造 Runner；Runner 在初始化中注册通信实例。参数分配完成不等于 checkpoint 已加载。',
 boundary:{from:'placement',to:'setup',input:'local_num_experts=2 与 expert_map',output:'已连接专家对象的 Runner 与已注册通信实例'},
 nodes:[node('map',0,linear,'本地映射已算好，沿 manager 构造返回工厂。',{title:'专家归属可用',type:'state'}),
 node('factory',1,factory,'将 local_num_experts 放进 FusedMoEConfig，并把同一个 manager 交给专家对象。',{sources:[configRef,g[5][1].site]}),
 node('ascend-experts',2,g[5][1].to,'默认 RoutedExperts 按 OOT 注册解析为 AscendRoutedExperts。',{sources:[...ootSources,at(g[5][1].to,'super().__init__(*args, **kwargs)',6)]}),
 node('upstream-experts',2,upExperts,'父类选择 quant_method、创建参数，并绑定逐专家加载回调。',{sources:[loaderBinding,allocate]}),
 node('parameters',3,allocate,'本进程分配 E4/E5 的参数存储；param.weight_loader 回调将在模型加载阶段调用。',{title:'本地参数与加载回调已准备',type:'state',sources:[loaderBinding,allocate]}),
 node('resume',4,g[5][2].site,'专家对象构造返回工厂；随后创建 Runner，传入 routed_experts 与 Router。',{title:'工厂继续构造 Runner',type:'state',sources:[g[5][2].site]}),
 node('ascend-runner',5,runner,'默认 MoERunner 通过预先的 OOT 注册选择 Ascend 类。',{sources:[...g[5][2].support,at(runner,'super().__init__(',12),g[5][3].site]}),
 node('upstream-runner',5,fn('vllm',moe+'runner/moe_runner.py','MoERunner.__init__'),'super 先初始化通用 Runner 状态。'),
 node('runner-resume',6,g[5][3].site,'super 返回 AscendMoERunner.__init__，继续执行通信注册调用。',{title:'回到 Ascend Runner 构造',type:'state'}),
 node('comm',7,comm,'EP4 预注册 ALLGATHER / ALLTOALL / MC2 / FUSED_MC2；每批选择类型发生在之后。',{sources:[at(comm,'if moe_config.ep_size > 1:',10)]})],
 edges:[edge('map','factory','映射构造返回','return',[at(mapCtor,'self._calculate_expert_maps()',4),g[5][0].site]),edge('factory','ascend-experts','OOT 实例化','registration',[g[5][1].site,...ootSources]),edge('ascend-experts','upstream-experts','super 初始化','inheritance',[at(g[5][1].to,'super().__init__(*args, **kwargs)',6)]),edge('upstream-experts','parameters','分配 / 绑定回调','flow',[loaderBinding,allocate]),
 edge('parameters','resume','构造返回工厂','return',[allocate,g[5][1].site,g[5][2].site]),edge('resume','ascend-runner','OOT 实例化','registration',[g[5][2].site,...g[5][2].support]),edge('ascend-runner','upstream-runner','super 初始化','inheritance',[at(runner,'super().__init__(',12)]),edge('upstream-runner','runner-resume','super 返回','return',[at(runner,'super().__init__(',12),g[5][3].site]),edge('runner-resume','comm','注册通信实例','call',[g[5][3].site])]};
const defaultWeights=fn('vllm','vllm/model_executor/model_loader/default_loader.py','DefaultModelLoader.load_weights');
const causalWeights=fn('vllm','vllm/model_executor/models/deepseek_v2.py','DeepseekV2ForCausalLM.load_weights');
const autoWeights=fn('vllm','vllm/model_executor/models/utils.py','AutoWeightsLoader.load_weights');
const autoModule=fn('vllm','vllm/model_executor/models/utils.py','AutoWeightsLoader._load_module');
const modelWeights=fn('vllm','vllm/model_executor/models/deepseek_v2.py','DeepseekV2Model.load_weights');
const weightFn={...fn('vllm',moe+'routed_experts.py','RoutedExperts.weight_loader'),occurrence:'last'};
const weightAt=(anchor,lines=8)=>({...weightFn,scope:undefined,anchor,lines});
const managerMapping=fn('vllm',moe+'expert_map_manager.py','ExpertMapManager.map_global_to_local');
const mappingFn=fn('vllm',moe+'routed_experts.py','RoutedExperts._map_global_expert_id_to_local_expert_id');
const convert=weightAt('expert_id = self._map_global_expert_id_to_local_expert_id(global_expert_id)',12);
const skip=weightAt('if expert_id == -1 and not use_global_sf:',5);
const slot=weightAt('expert_data = param.data if full_load else param.data[expert_id]',3);
const loadHelper=fn('vllm',moe+'routed_experts.py','RoutedExperts._load_model_weight_or_group_weight_scale');
const write=weightAt('if "weight" in weight_name:',12);
const toWeights={id:'setup-weights',title:'管线构造完成 → 加载专家权重',scope,
 description:'先沿模型构造栈返回 loader，之后才读取 checkpoint。默认加载器经过模型的 load_weights 找到绑定在参数上的 weight_loader；该回调根据 expert_map 选择本地槽位并写入。图中以普通逐专家 w1/w2/w3 权重为例。',
 boundary:{from:'setup',to:'weights',input:'参数已分配、回调已绑定的 MoE 模型',output:'本地 E4/E5 权重已写入；非本地专家跳过'},
 nodes:[node('setup',0,comm,'通信注册返回 Runner，随后工厂与模型逐层构造完成。'),
 node('returned',1,at(baseLoad,'self.load_weights(model, model_config)',5),'沿 setup → Runner → 上游工厂 → Ascend 包装 → 模型构造 → create_model 返回；loader 开始加载权重。',{title:'模型构造返回 loader',type:'state',sources:[at(factory,'return runner',3),at(ascendFactory,'return runner',3),g[3][4].site,g[3][1].site,g[2][5].site,g[2][4].site,at(baseLoad,'self.load_weights(model, model_config)',5)]}),
 node('default',2,defaultWeights,'DefaultModelLoader 读取权重迭代器，调用模型的 load_weights。',{sources:[at(defaultWeights,'loaded_weights = model.load_weights(',6)]}),
 node('causal',3,causalWeights,'创建 AutoWeightsLoader，向其交付 checkpoint 迭代器。'),
 node('auto',4,autoWeights,'整理 checkpoint 名称，进入模块递归加载。',{sources:[at(autoWeights,'return set(self._load_module("", self.module, weights))',3)]}),
 node('module',5,autoModule,'按 model 前缀递归到主干；子模块提供 load_weights 时委托给它。',{sources:[at(autoModule,'if module != self.module:',14),at(autoModule,'if child_prefix in child_modules:',6)]}),
 node('model',6,modelWeights,'按 expert_params_mapping 找到参数与 expert_id，再调用该参数绑定的回调。',{sources:[at(modelWeights,'param = params_dict[name_mapped]',19),at(modelWeights,'if is_pp_missing_parameter(name_mapped, self):',4)]}),
 node('weight-loader',7,weightFn,'参数创建时绑定的是 RoutedExperts.weight_loader；Ascend 专家类继承此加载方法。',{sources:[loaderBinding,convert,skip,slot,write]}),
 node('mapping',8,mappingFn,'将全局专家 ID 交给 ExpertMapManager 查本地编号。'),
 node('manager-map',9,managerMapping,'读取当前 expert_map；E5 返回 1，非本地专家返回 -1。',{sources:[at(managerMapping,'if self._expert_map is None:',5)]}),
 node('local?',10,skip,'返回 weight_loader，普通专家权重看 local ID 是否为 -1。',{title:'这个专家在本进程吗？',type:'decision',sources:[convert,skip]}),
 node('skip',11,skip,'返回失败 / None，本进程不写入该专家；示例 global 0 加载 E5 走这里。',{title:'非本地：跳过写入',type:'state',slot:[1,3]}),
 node('write',12,slot,'示例 global 4：E5→local 1，取 param.data[1]；按 w1/w2/w3 分派拷贝函数。',{title:'本地：选槽并写入权重',type:'operation',sources:[slot,write,loadHelper,at(fn('vllm',moe+'routed_experts.py','RoutedExperts._load_w13'),'copy_weight_(expert_data, loaded_weight)',3),at(fn('vllm',moe+'routed_experts.py','RoutedExperts._load_w2'),'copy_weight_(expert_data, loaded_weight)',3)]})],
 edges:[edge('setup','returned','沿构造栈返回','return',[g[5][3].site,at(factory,'return runner',3),at(ascendFactory,'return runner',3),g[2][4].site,at(baseLoad,'self.load_weights(model, model_config)',5)]),
 edge('returned','default','默认 loader 分发','dispatch',[at(baseLoad,'self.load_weights(model, model_config)',5),defaultWeights]),edge('default','causal','模型 load_weights','dispatch',[at(defaultWeights,'loaded_weights = model.load_weights(',6),causalWeights]),edge('causal','auto','调用','call',[causalWeights]),edge('auto','module','递归加载','call',[at(autoWeights,'return set(self._load_module("", self.module, weights))',3)]),edge('module','model','子模块委托','dispatch',[at(autoModule,'if module != self.module:',14),modelWeights]),
 edge('model','weight-loader','参数绑定回调','callback',[at(modelWeights,'param = params_dict[name_mapped]',19),loaderBinding]),edge('weight-loader','mapping','global → local','call',[convert]),edge('mapping','manager-map','读取 expert_map','call',[mappingFn]),edge('manager-map','local?','逐层返回 local ID','return',[mappingFn,convert,skip]),edge('local?','skip','ID = −1','conditional',[skip]),edge('local?','write','本地 ID ≥ 0','conditional',[skip,slot,write])]};
export const transitionPaths=[startup,toGroups,toFactory,toPlacement,toSetup,toWeights];

applyEdgeReading(transitionPaths);
transitionPaths.push(...batchPaths);
transitionPaths.push(...forwardPaths,...routingPaths,...communicationPaths);

transitionPaths.push(...eplbPaths,...offloadPaths);
integrateSPPaths(transitionPaths);

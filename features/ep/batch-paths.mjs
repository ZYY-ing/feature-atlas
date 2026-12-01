// MRv2 only. Connect deployment readiness to the model-call Context lifetime.
// Per-layer communication binding belongs to the MoE child graph.
const executor='vllm/v1/executor/multiproc_executor.py';
const worker='vllm_ascend/worker/worker.py',npu='vllm_ascend/worker/v2/model_runner.py';
const gpu='vllm/v1/worker/gpu/model_runner.py',dp='vllm/v1/worker/gpu/dp_utils.py';
const ctx='vllm/forward_context.py',platform='vllm_ascend/platform.py';
const extra='vllm_ascend/ascend_forward_context.py',comm='vllm_ascend/ops/fused_moe/moe_comm_method.py';
const F=(repo,file,symbol)=>({repo,file,symbol,scope:symbol,within:symbol.includes('.')?symbol.split('.')[0]:undefined,anchor:'def '+symbol.split('.').at(-1)+'(',lines:5,before:1});
const V=(file,symbol)=>F('vllm',file,symbol),A=(file,symbol)=>F('ascend',file,symbol);
const at=(f,anchor,lines=5,before=1)=>({...f,anchor,lines,before});
const N=(id,row,definition,purpose,opts={})=>({id,row,definition,purpose,type:'function',sources:[definition],...opts});
const S=(source,title,role='callsite',opts={})=>({source,title,role,note:'此处是当前节点调用下一节点或交还控制的位置。',...opts});
const L=(source,title,role='prior')=>S(source,title,role,{display:'link'});
const E=(from,to,label,kind,items,hint)=>({from,to,label,kind,sources:items.map(i=>i.source),reading:{summary:'从当前节点经此处的关键源码进入下一节点，箭头类型区分调用、返回和分发。',steps:items.map(({source,...i},sourceIndex)=>({...i,sourceIndex})),...(hint?{hint}:{})}});
const T=(n,items)=>({...n,sources:items.map(i=>i.source),terminal:{description:'本段到此模块入口结束；后续内部执行由主图的下一段展开。',steps:items.map(({source,...i},sourceIndex)=>({...i,sourceIndex}))}});
const scope='MRv2 普通多进程；沿用 DP2/PP2/物理 TP2/PCP1、EP4、E8/Top2、linear 无冗余示例。这里追 eager（CUDAGraphMode.NONE）、正常 DP 协调、非空批次、无 LoRA/微批、无共享专家分支；不展开 FULL graph replay、预热/profile、elastic 与故障恢复。两份固定 SHA 是静态阅读材料，未验证为兼容安装组合，也未运行 NPU。';
const proc=V(executor,'WorkerProc.__init__'),main=V(executor,'WorkerProc.worker_main');
const busy=V(executor,'WorkerProc.worker_busy_loop'),rpc=V(executor,'WorkerProc._execute_worker_rpc');
const send=V(executor,'MultiprocExecutor.collective_rpc'),execute=V(executor,'MultiprocExecutor.execute_model');
const wrap=V('vllm/v1/worker/worker_base.py','WorkerWrapperBase.execute_model');
const npuWorker=A(worker,'NPUWorker.execute_model'),npuRun=A(npu,'NPUModelRunner.execute_model');
const gpuRun=V(gpu,'GPUModelRunner.execute_model');
const dpDispatch=V(dp,'dispatch_cg_and_sync_dp'),dpSync=V(dp,'sync_cudagraph_and_dp_padding');
const setCtx=V(ctx,'set_forward_context'),dpMeta=V(ctx,'DPMetadata.make');
const hook=A(platform,'NPUPlatform.set_additional_forward_context');
const select=A(extra,'select_moe_comm_method');
const baseLoad=V('vllm/model_executor/model_loader/base_loader.py','BaseModelLoader.load_model');

const entry={id:'weights-batch-context',title:'部署加载完成 → 本批上下文入口',scope,
 description:'权重加载沿栈返回，worker 进入收件循环；另一路是执行器发送本批 execute_model RPC。两路在消息队列汇合，再进入 MRv2 runner 与平台上下文钩子。加载完成不等于直接调用 forward；KV 初始化、编译/预热等准备已完成，不在本段展开。',
 boundary:{from:'weights',to:'context',input:'部署阶段已加载的模型；本批 SchedulerOutput',output:'DP 批次尺寸交给 NPUPlatform，开始准备额外上下文'},
 entries:['loaded','executor'],
 nodes:[
  N('loaded',0,at(baseLoad,'return model',1,2),'逐专家回调、模型 load_weights 与后处理完成后，模型加载沿栈返回。',{type:'state',title:'接续：本地专家权重加载完成'}),
  N('proc-return',1,at(proc,'self.worker.load_model()',4,2),'加载返回 WorkerProc 构造；构造结束后回到 worker_main。',{type:'state',title:'load_model 返回启动器'}),
  N('main',2,main,'通知 READY，准备消息队列，进入接收循环。'),
  N('executor',3,execute,'另一进程中的批次入口：将 SchedulerOutput 作为 execute_model RPC 参数。',{slot:[4,3]}),
  N('busy',4,busy,'worker 从队列接收一条任务；收到 execute_model 后分发。',{slot:[1,3]}),
  N('send',4,send,'把方法名、参数写进广播消息队列。',{slot:[4,3]}),
  N('rpc',5,rpc,'按字符串方法名找到包装对象的 execute_model，再调用。'),
  N('wrapper',6,wrap,'包装层转发给部署阶段创建的 NPUWorker。'),
  N('worker',6,npuWorker,'处理本 PP stage 的输入后，把批次交给已创建的 model_runner。'),
  N('npu',7,npuRun,'Ascend MRv2 适配后调用上游 execute_model。'),
  N('gpu',8,gpuRun,'在 forward 前同步各 DP 的批次描述；类名含 GPU 不表示切换设备。'),
  N('dispatch',9,dpDispatch,'DP2 且未复用已有同步状态时，调用同步辅助函数。'),
  N('sync',10,dpSync,'各 DP 在自己的列填 Token 数；正常协调路径用 CPU AllReduce 汇总各列。'),
  N('resume',11,at(gpuRun,'with set_forward_context(',12,1),'同步结果返回 runner；eager 分支把 Token 数和 DP 尺寸传入上下文。',{type:'state',title:'返回 runner，进入 forward 的 with 块'}),
  N('context',12,setCtx,'复用 runner 已同步的 num_tokens_across_dp；本路径不再协调一次。'),
  N('dp-meta',13,dpMeta,'检查本 DP 的尺寸并包装为 DPMetadata，然后返回上下文函数。'),
  T(N('hook',13,hook,'current_platform 在 NPU 部署中为 Ascend 平台；进入其额外上下文钩子。'),[S({...hook,lines:11},'Ascend 平台钩子入口','result')])
 ],
 edges:[
  E('loaded','proc-return','加载沿栈返回','return',[
   S(at(baseLoad,'return model',1,2),'loader 返回模型','resume'),
   L(at(V(gpu,'GPUModelRunner.load_model'),'self.model = model or model_loader.load_model(',5,1),'上游加载调用位置','resume'),
   L(at(A(npu,'NPUModelRunner.load_model'),'super().load_model(load_dummy_weights',2,1),'Ascend Runner 的加载调用位置','resume'),
   L(at(A(worker,'NPUWorker.load_model'),'self.model_runner.load_model()',2,2),'worker 的加载调用位置','resume')
  ],'逐专家回调与模型加载结束后沿原调用栈返回；这里没有 load_model → execute_model 的直接调用。'),
  E('proc-return','main','构造结束，返回 worker_main','return',[S(at(main,'worker = WorkerProc(*args, **kwargs)',1,2),'接收构造完成的 worker','resume')]),
  E('main','busy','开始收件循环','call',[
   S(at(main,'ready_writer.send(',7,1),'部署就绪通知','implementation'),
   S(at(main,'worker.worker_busy_loop()',2,2),'进入循环')]),
  E('executor','send','execute_model RPC','call',[S(at(execute,'return self.collective_rpc(',9,1),'发送本批执行请求')]),
  E('send','busy','MQ：发送 → 接收','dispatch',[
   S(at(send,'self.rpc_broadcast_mq.enqueue(',1,4),'发送方法名与参数'),
   L(at(busy,'rpc_request = self.rpc_broadcast_mq.dequeue(',1,1),'对应的队列接收位置','resolution')
  ],'这是跨进程消息传递；enqueue 不会直接调用另一个进程的 busy_loop。'),
  E('busy','rpc','分发收到的请求','call',[S(at(busy,'self._execute_worker_rpc(rpc_request)',2,4),'收件并调用分发函数')]),
  E('rpc','wrapper','getattr + 调用','dispatch',[
   S(at(rpc,'func = getattr(self.worker, method)',1,3),'解析 execute_model 方法','resolution'),
   S(at(rpc,'output = func(*args, **kwargs)',1,2),'调用包装对象的方法')
  ],'本批 method="execute_model"；self.worker 是 WorkerWrapperBase。'),
  E('wrapper','worker','转发','call',[S(at(wrap,'return self.worker.execute_model(scheduler_output)',1,4),'调用已创建的 NPUWorker')]),
  E('worker','npu','交给 MRv2 Runner','call',[S(at(npuWorker,'output = self.model_runner.execute_model(',1,2),'执行当前批次')]),
  E('npu','gpu','super 调用','inheritance',[S(at(npuRun,'output = super().execute_model(',10,2),'调用 MRv2 父类实现')]),
  E('gpu','dispatch','DP 协调','call',[S(at(gpuRun,'batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(',17,1),'取得本批描述与同步结果')]),
  E('dispatch','sync','DP2 同步分支','call',[S(at(dpDispatch,'return sync_cudagraph_and_dp_padding(',16,1),'进入 DP 协调辅助函数')]),
  E('sync','resume','同步结果返回 runner','return',[
   S(at(dpSync,'tensor = torch.zeros(',13,0),'填各 rank 的列并汇总','implementation'),
   S(at(dpSync,'if synced_cg_mode == CUDAGraphMode.NONE:',17,0),'eager 分支返回尺寸向量','result')
  ],'CPU AllReduce 汇总的是不同 rank 填入的列；随后经 dispatch 辅助函数返回 GPUModelRunner。'),
  E('resume','context','创建本批上下文','call',[S(at(gpuRun,'with set_forward_context(',12,1),'传入已同步的 DP 尺寸')]),
  E('context','dp-meta','包装 DP 元数据','call',[S(at(setCtx,'dp_metadata = DPMetadata.make(',3,0),'复用已同步的 num_tokens_across_dp')]),
  E('dp-meta','hook','返回后分发平台钩子','dispatch',[
   S(at(dpMeta,'assert num_tokens_across_dp_cpu[dp_rank] == batchsize',5,0),'校验并返回 DPMetadata','result'),
   S(at(setCtx,'additional_kwargs = current_platform.set_additional_forward_context(',10,0),'上下文函数调用平台钩子')
  ],'DPMetadata.make 返回 set_forward_context，由后者调用当前 NPU 平台钩子。')
 ]};

const selection={id:'context-select',title:'准备上下文 → 选择本批通信类型',scope,
 description:'平台钩子读取上游提供的 DPMetadata，用共同的最大 Token 数选择协议。这里准备元数据，完整 ForwardContext 会在选择返回后才创建和启用。',
 boundary:{from:'context',to:'select',input:'DPMetadata 与当前 Token 数；本例 DP=[2,2]',output:'以 max([2,2])=2 进入 select_moe_comm_method'},
 nodes:[N('hook',0,hook,'读取本批 Token、TP 与 DP 元数据。'),
  N('max',1,at(hook,'max_tokens_across_dp = dp_metadata.num_tokens_across_dp_cpu.max().item()',2,1),'DP2 且元数据已提供：本例 T_select=2；元数据可能包含执行 padding，不等同于 SP 后局部行数。',{title:'取各 DP 的共同最大 Token 数',type:'operation'}),
  T(N('select',2,select,'选择函数返回枚举，不创建通信实现；硬件及功能约束仍决定最终后端。'),[S({...select,lines:7},'通信类型选择函数入口','result')])],
 edges:[E('hook','max','读取 DP 尺寸','flow',[S(at(hook,'dp_world_size = get_dp_group().world_size',2,4),'读取模型切分前的本批尺寸','implementation')]),
  E('max','select','统一参数选类型','call',[
   S(at(hook,'max_tokens_across_dp = dp_metadata.num_tokens_across_dp_cpu.max().item()',2,1),'计算共同最大 Token 数','implementation'),
   S(at(hook,'moe_comm_type = select_moe_comm_method(',4,2),'以 max_tokens_across_dp 调用选择函数')])]
};

const create=V(ctx,'create_forward_context'),override=V(ctx,'override_forward_context');
const policyCondition=at(select,'elif moe_comm_policy is MoECommPolicy.ALLGATHER:',1,0);
const fixed=at(select,'moe_comm_type = MoECommType.ALLGATHER',1,0);fixed.occurrence='last';
const selectors={repo:'ascend',file:extra,symbol:'_MOE_COMM_SELECTORS',anchor:'_MOE_COMM_SELECTORS = {',lines:5,before:0};
const consume={id:'select-context-active',title:'通信类型选定 → Context 生效',scope,
 description:'选择枚举返回平台钩子，再保存到上游 ForwardContext 并启用。本段止于 yield；后续圆点继续进入模型与各层 MoE。',
 boundary:{from:'select',to:'context-active',input:'统一选择参数、硬件策略与已注册实现',output:'当前 ForwardContext 已安装，包含本批 MoECommType'},
 nodes:[N('select',0,select,'本例 MoE、EP4、无 LoRA；从硬件策略分支继续。'),
  N('policy?',1,policyCondition,'硬件 profile 可指定固定 AllGather；否则从策略表调用对应选择函数。',{title:'硬件策略固定 AllGather？',type:'decision',sources:[policyCondition],inspection:{steps:[{sourceIndex:0,title:'硬件策略判断',role:'implementation',note:'只看当前判断，分支执行放在后续节点。'}]}}),
  N('fixed',2,fixed,'直接得到 ALLGATHER 枚举。',{title:'固定 AllGather',type:'operation',slot:[1,3]}),
  N('policy',3,at(select,'moe_comm_type = _MOE_COMM_SELECTORS[moe_comm_policy](',7,0),'按硬件策略调用选择函数：容量、专家密度或 EP size 等条件参与选择。',{title:'调用硬件对应的选择策略',type:'operation',slot:[4,3]}),
  N('platform-resume',4,at(hook,'moe_comm_method = get_moe_comm_method(moe_comm_type)',2,0),'选择返回平台钩子；此处没有 moe_config 的查询可以为 None，最终实例由每层再查。',{title:'枚举返回平台钩子',type:'state'}),
  N('context-resume',5,at(setCtx,'forward_context = create_forward_context(',13,0),'平台返回字典后，上游将其交给 ForwardContext 构造。',{title:'返回上游，创建 Context',type:'state'}),
  N('create',6,create,'将 DPMetadata 与 additional_kwargs 放入同一个 ForwardContext。'),
  N('override',7,override,'保存旧 Context，安装本批 Context。'),
  T(N('active',8,at(override,'_forward_context = forward_context',6,0),'本批 Context 已生效；yield 后才进入模型，尚未执行任何 MoE 层。',{title:'Context 已生效',type:'state'}),[L(at(override,'_forward_context = forward_context',3,0),'Context 生效的位置','result')])],
 edges:[
  E('select','policy?','按硬件策略分支','flow',[S(at(select,'mc2_tokens_capacity = get_mc2_tokens_capacity()',2,0),'取得本批选择约束','implementation')]),
  E('policy?','fixed','是','conditional',[S(fixed,'固定 AllGather 分支','branch')]),
  E('policy?','policy','否','conditional',[S(at(select,'moe_comm_type = _MOE_COMM_SELECTORS[moe_comm_policy](',7,0),'调用策略表','branch')]),
  E('fixed','platform-resume','返回枚举','return',[
   S(fixed,'本分支选定的枚举','result'),
   L(at(select,'return moe_comm_type',1,0),'选择函数的共同返回位置','resume')]),
  E('policy','platform-resume','策略结果逐层返回','return',[
   S(at(select,'moe_comm_type = _MOE_COMM_SELECTORS[moe_comm_policy](',7,0),'调用当前硬件策略'),
   L(selectors,'策略名 → 函数入口','resolution'),
   L(A(extra,'_select_capacity_and_expert_density_moe_comm_method'),'容量与专家密度策略','resolution'),
   L(A(extra,'_select_fused_or_capacity_moe_comm_method'),'融合或容量策略','resolution'),
   L(A(extra,'_select_capacity_and_world_size_moe_comm_method'),'容量与 EP size 策略','resolution'),
   L(at(select,'return moe_comm_type',1,0),'选择函数的共同返回位置','resume')
  ],'策略函数先返回 select_moe_comm_method，再由它返回平台钩子。'),
  E('platform-resume','context-resume','返回额外字段字典','return',[
   S(at(hook,'moe_comm_method = get_moe_comm_method(moe_comm_type)',1,0),'上下文级查询','implementation'),
   L(A(comm,'get_moe_comm_method'),'查询既有注册表；不创建实例','resolution'),
   S(at(hook,'"moe_comm_type": moe_comm_type,',2,1),'返回通信类型和上下文字段','result')
  ]),
  E('context-resume','create','构造 ForwardContext','call',[S(at(setCtx,'forward_context = create_forward_context(',13,0),'传入 additional_kwargs')]),
  E('create','override','构造返回后启用上下文','dispatch',[
   S(at(create,'additional_kwargs=additional_kwargs or {},',3,2),'Context 保存平台字段','result'),
   S(at(setCtx,'with override_forward_context(forward_context):',2,1),'启用 Context')
  ],'create_forward_context 返回 set_forward_context，由后者进入 override_forward_context。'),
  E('override','active','安装并 yield','flow',[S(at(override,'prev_context = _forward_context',4,0),'保存旧值并启用本批 Context','implementation')])
 ]};

const eplbPrepare=A('vllm_ascend/worker/v2/eplb.py','AscendEPLBController.prepare_forward');
const contextEdge=entry.edges.find(e=>e.from==='resume'&&e.to==='context');
contextEdge.sources.unshift(at(gpuRun,'self.eplb.prepare_forward(',3,0),eplbPrepare,at(A(npu,'NPUModelRunner.__init__'),'self.eplb = AscendEPLBController(',5,0));
contextEdge.reading.steps=[{sourceIndex:0,title:'模型前准备 EPLB 采样资格',role:'implementation',note:'未启用时控制器直接返回；本处尚未记录专家执行负载。'},{sourceIndex:1,title:'Ascend 控制器钩子',role:'resolution',display:'link',note:'按实际控制器覆盖实现设置资格，不在这里执行专家计算。'},{sourceIndex:2,title:'初始化时绑定 Ascend 控制器',role:'prior',display:'link',note:'NPUModelRunner 初始化时覆盖控制器对象，所以上游调用此插件实现。'},...contextEdge.reading.steps.map(step=>({...step,sourceIndex:step.sourceIndex+3}))];
// Keep queue send/receive on successive rows so the message arrow and label
// stay between cards. The two roots still have no invented call between them.
entry.nodes.forEach(n=>{
 if(n.id==='executor'||n.id==='send')delete n.slot;
 if(n.id==='busy'){n.row=5;delete n.slot}
 else if(n.row>=5)n.row++;
});
entry.edges.find(e=>e.from==='send'&&e.to==='busy').label='MQ 传递';
consume.nodes.forEach(n=>{if(n.id==='policy')n.row=2;else if(n.row>=4)n.row--});

const modelCall={id:'context-model-call',title:'Context 生效 → 执行本 PP stage 的模型',scope,
 description:'yield 进入 GPUModelRunner.execute_model 的 with 体；普通 eager 分支调用已加载模型。模型模块展开后，继续沿 Decoder → MoE → Ascend Runner 阅读。',
 boundary:{from:'context-active',to:'batch-model',input:'当前 Context、model_inputs',output:'执行当前 PP stage 的模型层'},
 nodes:[N('override',0,override,'Context 保持生效，交还 with 体控制。'),T(N('model',1,at(gpuRun,'model_output = self.model(**model_inputs)',1,0),'调用模型；其中可含多层 MoE，不是只调用一次专家入口。',{title:'模型调用入口',type:'state'}),[S(at(gpuRun,'model_output = self.model(**model_inputs)',1,0),'eager 模型入口','result')])],
 edges:[E('override','model','yield：进入 with 体','flow',[S(at(override,'try:',2,0),'交还控制','implementation'),L(at(gpuRun,'with set_forward_context(',12,0),'调用者的 with 范围','resume')])]
};
const contextExit={id:'model-context-exit',title:'模型返回 → 退出本批 Context',scope,
 description:'这里是整个模型调用返回；单层 MoE 的返回仍在模型层循环内。退出 with 时恢复先前 Context，然后继续 runner 后处理。',
 boundary:{from:'batch-model',to:'batch-return',input:'当前 PP stage 的 model_output',output:'旧 Context 恢复；继续模型 runner 后处理'},
 nodes:[N('returned',0,at(gpuRun,'model_output = self.model(**model_inputs)',1,0),'模型层全部返回到调用者。',{title:'模型调用返回',type:'state'}),N('restore',1,override,'离开 with，执行 finally 恢复旧 Context。'),T(N('post',2,at(gpuRun,'self.kv_connector.finish_forward()',2,0),'正常返回后继续 KV connector 与 PP / 输出处理；这不是又一次 MoE。',{title:'继续 runner 后处理',type:'state'}),[S(at(gpuRun,'self.kv_connector.finish_forward()',3,0),'with 之外的位置','result')])],
 edges:[E('returned','restore','退出 with：沿栈恢复','return',[S(at(gpuRun,'model_output = self.model(**model_inputs)',1,1),'模型返回位置','result'),L(at(setCtx,'with override_forward_context(forward_context):',2,0),'set_forward_context 的嵌套 with','resume')]),E('restore','post','恢复后返回调用者','return',[S(at(override,'finally:',2,0),'恢复先前 Context','result')])]
};

export const batchPaths=[entry,selection,consume,modelCall,contextExit];

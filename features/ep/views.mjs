import {communicationConnectors,prepareBackendConnectors,finalizeBackendConnectors,finalizeNoLoadConnectors} from './communication-paths.mjs';
// Rows are a visual layout; edges state the semantic relation, not an assumed call stack.
const scene=(id,name,desc,rows,edges,extra={})=>({id,name,desc,rows,ids:rows.flat().filter(Boolean),edges,...extra});
export const scenes=[
scene('overview','先看全局：EP 在做什么？','先确定专家权重的位置，再让 Token 找到专家。点击模块展开独立流程。',[
 ['factory','context','runner'],['sp-shard','control','offload-check']
],[['factory','context','部署后'],['context','runner','本批策略'],['runner','control','执行负载'],['control','runner','后续批次的新布局']],{columns:3,modules:{factory:{title:'部署与专家归属',subtitle:'建通信组 · 分配专家 · 加载权重',view:'init'},context:{title:'每批次上下文',subtitle:'统一选择通信类型与批次元数据',view:'batch'},runner:{title:'一次 MoE 前向',subtitle:'路由 · 分发 · 专家计算 · 回传',view:'forward'},control:{title:'EPLB 反馈闭环',subtitle:'采样 · 规划 · 迁移 · 安全提交',view:'eplb'},'sp-shard':{title:'SP：Token 属于谁',subtitle:'前向布局选项：每卡持有哪几行',view:'sp'},'offload-check':{title:'专家 Offload',subtitle:'独立部署路径：按需加载权重',view:'offload'}},notes:['实线为阶段 / 数据关系，虚线为反馈。SP 是前向布局选项；本快照的 Offload 不支持与 EP/EPLB 同开。']}),
scene('init','部署与加载','沿启动顺序阅读：接口注册 → EP 建组 → MoE 工厂 → 专家映射 → Runner 与通信实例 → checkpoint 加载。',[
 ['registration'],['groups'],['factory'],['placement'],['setup'],['weights']
],[['registration','groups','worker 构造返回后初始化设备'],['groups','factory','建组返回后进入模型加载'],['factory','placement','计算 EP 配置与专家映射'],['placement','setup','分配参数，再构建 Runner'],['setup','weights','模型构造返回后加载 checkpoint']],{parent:'overview',notes:['从顶部圆点开始，沿模块与中间圆点向下读；圆点只展开相邻模块间的关键路径。','绿虚线是沿栈返回，紫虚线是注册 / 类绑定；二者都不是普通函数直调。通信实例在权重加载之前创建。']}),
scene('batch','一次批次执行','接续部署：接收执行请求 → 准备上下文 → 选通信类型 → 启用 Context → 执行模型及各层 MoE → 恢复旧 Context。',[
 ['context'],['select'],['context-active'],['batch-model'],['batch-return']
],[['context','select','平台读取共同尺寸'],['select','context-active','返回枚举并安装 Context'],['context-active','batch-model','yield 进入模型调用'],['batch-model','batch-return','整个模型调用返回']],{parent:'overview',drills:{'batch-model':'forward'},navLabel:'一次批次执行',notes:['蓝色入口展开“模型 → 单层 MoE”；子图是同一次执行的细节，不是在总图之后再执行一遍。','部署创建通信实例；每批选类型；每层绑定实例。普通 eager 主线，FULL graph / 微批不在本图范围。']}),
scene('forward','模型内：单层 MoE','沿路由专家主线阅读，右侧是共享专家分支。蓝色展开入口进入更细的模块图；最后回到 Runner 合并与必要归约。',[
 ['runner'],['transform'],['forward-entry'],['routed','shared'],['output'],['return']
],[['runner','transform','Ascend 包装与上游变换'],['transform','forward-entry','_forward_entry / _forward_impl'],['forward-entry','routed','始终执行路由专家'],['forward-entry','shared','可选共享分支'],['shared','output','共享贡献 / 事件依赖'],['routed','output','路由贡献'],['output','return','最后的条件钩子']],{parent:'batch',drills:{routed:'routed'},navLabel:'单层 MoE',notes:['展开“路由专家执行入口”查看 prepare、Router、量化方法和专家通信。','shared 框表示逻辑分支；真实提交与等待由事件控制。MegaMoE 可把共享计算融进算子。']}),
scene('routed','路由专家内部','这是 AscendRoutedExperts.forward_impl 的内部主线。先选择本层通信实例，所有前后处理必须使用匹配协议。',[
 ['prepare'],['router'],['quant'],['comm'],['load'],['finalize']
],[['prepare','router','准备后的 X 与 logits'],['router','quant','Top-K 权重与 ID'],['quant','comm','fused_experts()'],['comm','load','算子任务计数'],['load','finalize','记录后恢复布局']],{parent:'forward',drills:{router:'routing',comm:'comm'},navLabel:'路由主线',notes:['load 仅在 MRv2 EPLB state 存在时记录；未启用时跳过。旧 dynamic_eplb 路径不在本图内。','prepare 使用选中的后端实现；此处源码以 All2All.prepare 展示接口，切换通信子图查看其他后端。']}),
scene('routing','Router：从逻辑专家到物理槽位','先按模型规则选专家，再在 EPLB 开启时映射到该专家的某个副本。映射改变计算位置，保留专家身份。',[
 ['router'],['mapping'],['placement']
],[['router','mapping','BaseRouter 的 EPLB 映射钩子'],['mapping','placement','执行侧根据物理 ID 找本地槽位']],{parent:'forward',notes:['placement 框是读取已有 expert_map 的数据依赖；前向不会在这里重新分配或加载全部权重。']}),
scene('comm','专家执行内部：Dispatch → MLP → Combine','承接父图已到达的 fused_experts。Prepare 与 Top-K 已完成；本段返回后，父图再执行可选负载记录和 Finalize。',[
 ['comm'],['alltoall'],['mlp'],['combine'],['comm-result']
],[['comm','alltoall','调用当前 Dispatcher'],['alltoall','mlp','本地专家分组输入'],['mlp','combine','专家输出'],['combine','comm-result','返回执行结果']],{parent:'routed',navLabel:'专家通信',variants:{
 ALLTOALL:{label:'All-to-All',rows:[['comm'],['alltoall'],['mlp'],['combine'],['comm-result']],ids:['comm','alltoall','mlp','combine','comm-result'],edges:[['comm','alltoall','调用当前 Dispatcher'],['alltoall','mlp','分组输入'],['mlp','combine','专家输出'],['combine','comm-result','返回执行结果']]},
 ALLGATHER:{label:'AllGather',rows:[['comm'],['ag-dispatch'],['mlp'],['ag-combine'],['comm-result']],ids:['comm','ag-dispatch','mlp','ag-combine','comm-result'],edges:[['comm','ag-dispatch','本卡专家任务重排'],['ag-dispatch','mlp','本地专家分组输入'],['mlp','ag-combine','本卡专家贡献'],['ag-combine','comm-result','返回本卡贡献']]},
 MC2:{label:'MC2',rows:[['comm'],['mc2-dispatch'],['mlp'],['mc2-combine'],['comm-result']],ids:['comm','mc2-dispatch','mlp','mc2-combine','comm-result'],edges:[['comm','mc2-dispatch','调用设备 Dispatcher'],['mc2-dispatch','mlp','设备分发结果'],['mlp','mc2-combine','本地专家输出'],['mc2-combine','comm-result','返回执行结果']]},
 FUSED_MC2:{label:'FUSED_MC2',rows:[['fused'],['comm-result']],ids:['fused','comm-result'],edges:[['fused','comm-result','融合执行返回结果']]}
 },notes:['入口与父图是同一次 fused_experts，不回到 RoutedExperts 重做 Prepare / Router。','AllGather 已在父图 Prepare 聚合；本子图只计算和还原本卡贡献，跨卡归约在父图 Finalize。']}),
scene('eplb','EPLB：一个跨批次的反馈闭环','先采样当前布局的真实负载，后台规划并搬运权重；前台安全提交后，后续 Token 才使用新路由表。',[
 ['control'],['load'],['step'],['rebalance'],['policy'],['async'],['transfer'],['commit'],['lookup'],['mapping']
],[['control','load','采样资格'],['load','step','物理专家计数'],['step','rebalance','窗口 / 周期条件'],['rebalance','policy','逻辑专家负载窗口'],['policy','async','新布局与来源计划'],['async','transfer','后台逐层迁移'],['transfer','commit','结果就绪后前台安装'],['commit','lookup','更新当前设备路由表'],['lookup','mapping','下一次前向使用']],{parent:'overview',notes:['这是控制与数据依赖图，跨前台线程、后台 worker 和 STAIR planner 进程；不是同一 forward 内连续发生。','STAIR/default 是规划策略；HIXL/Gloo 是专家权重迁移通道；All-to-All/MC2 是前向 Token 通信。']}),
scene('offload','专家 Offload：管理驻留工作集','本快照的独立单 worker 路径。先检查支持矩阵，再根据本批选中的专家准备设备权重，复用原有量化计算。',[
 ['offload-check'],['router'],['residency'],['offload-exec']
],[['offload-check','router','支持配置下的前向'],['router','residency','本批逻辑专家并集'],['residency','offload-exec','设备权重视图与槽位 ID']],{parent:'overview',notes:['专家权重可驻主机，但专家计算仍在 NPU；不会自动变成 CPU 专家推理。','本图没有连接 EPLB：该快照的校验明确拒绝 EP/EPLB 与 Offload 同开。']})
];
// The computation branches are children of the routed-experts framework.
for(const id of ['routing','comm'])scenes.find(s=>s.id===id).parent='routed';
scenes.find(s=>s.id==='init').connectors=[
 {path:'startup-registration',to:'registration',caption:'启动到接口注册'},
 {path:'registration-groups',from:'registration',to:'groups',caption:'注册到建组'},
 {path:'groups-factory',from:'groups',to:'factory',caption:'建组到工厂入口'},
 {path:'factory-placement',from:'factory',to:'placement',caption:'工厂到专家归属'},
 {path:'placement-setup',from:'placement',to:'setup',caption:'归属到执行管线'},
 {path:'setup-weights',from:'setup',to:'weights',caption:'构造返回到加载'}
];
scenes.find(s=>s.id==='comm').navLabel='专家通信';
scenes.find(s=>s.id==='overview').navLabel='总框架';
scenes.find(s=>s.id==='init').navLabel='部署与加载';
scenes.find(s=>s.id==='batch').connectors=[
 {path:'weights-batch-context',to:'context',caption:'部署就绪到本批请求'},
 {path:'context-select',from:'context',to:'select',caption:'元数据到类型选择'},
 {path:'select-context-active',from:'select',to:'context-active',caption:'类型返回并启用上下文'},
 {path:'context-model-call',from:'context-active',to:'batch-model',caption:'Context 到模型调用'},
 {path:'model-context-exit',from:'batch-model',to:'batch-return',caption:'模型返回并恢复 Context'}
];
scenes.find(s=>s.id==='forward').connectors=[
 {path:'context-moe-entry',to:'runner',caption:'模型到当前 MoE 层'},
 {path:'runner-input-transform',from:'runner',to:'transform',caption:'Runner 到输入变换'},
 {path:'input-forward-entry',from:'transform',to:'forward-entry',caption:'输入到同一执行实现'},
 {path:'forward-entry-routed',from:'forward-entry',to:'routed',caption:'执行实现到路由专家'},
 {path:'runner-shared-entry',from:'forward-entry',to:'shared',caption:'可选共享分支'},
 {path:'routed-output',from:'routed',to:'output',caption:'路由结果返回'},
 {path:'shared-output',from:'shared',to:'output',caption:'共享结果返回'},
 {path:'moe-output-return',from:'output',to:'return',caption:'合并、归约与返回'}
];
const routedScene=scenes.find(s=>s.id==='routed');
routedScene.connectors=[
 {path:'routed-prepare-entry',to:'prepare',caption:'路由入口到准备'},
 {path:'prepare-router',from:'prepare',to:'router',caption:'准备返回到路由'},
 {path:'router-quant',from:'router',to:'quant',caption:'Top-K 到执行方法'},
 {path:'quant-comm',from:'quant',to:'comm',caption:'执行方法到通信'},
 {path:'comm-load',from:'comm',to:'load',caption:'有 MRv2 state：记录'},
 {path:'load-finalize',from:'load',to:'finalize',caption:'记录后恢复'},
 {path:'comm-finalize-no-eplb',from:'comm',to:'finalize',caption:'跳过采样',side:'left'}
];
routedScene.edges.push(['comm','finalize','未启用 EPLB：跳过采样']);
const routing=scenes.find(s=>s.id==='routing');
routing.rows=[['router'],['mapping'],['route-target']];routing.ids=routing.rows.flat();
routing.edges=[['router','mapping','选择结果进入映射钩子'],['mapping','route-target','沿原调用栈返回执行入口']];
routing.notes=['先完成逻辑选择，再按 MRv2 当前表选择同一专家的物理副本；已映射或未启用时保持 ID。','本图止于 RoutedExperts 的 apply 调用点；路由主线继续展开同一次 apply → fused_experts → Dispatcher。'];
routing.connectors=[{path:'router-topk-entry',to:'router',caption:'输入到 Top-K'},{path:'router-eplb-mapping',from:'router',to:'mapping',caption:'Top-K 到物理副本'},{path:'physical-id-dispatch',from:'mapping',to:'route-target',caption:'物理 ID 返回执行入口'}];
routing.attachments={'route-target':[{label:'接续路由主线：执行方法',text:'routed_experts.py:640 → 同一次 apply；内部的 fused_experts 与 Dispatcher 在路由主线、专家通信中展开。'}]};
for(const [backend,variant] of Object.entries(scenes.find(s=>s.id==='comm').variants))variant.connectors=communicationConnectors[backend];
const overview=scenes.find(s=>s.id==='overview');
overview.edges=[['factory','context','部署后'],['context','runner','每批上下文'],['sp-shard','runner','SP 布局选项',{channel:-2}],['runner','control','前向负载采样',{channel:1}],['control','runner','后续副本表',{channel:0}],['offload-check','runner','EP1 替代路径']];
overview.modules['sp-shard'].subtitle='接入前向：Token 分片与恢复';
overview.modules.control.subtitle='前向计数 → 副本规划 → Router 表';
overview.modules['offload-check'].subtitle='EP1 替代路径：Top-K 后准备权重';
overview.notes=['连线表示阶段、布局或反馈关系：SP 接入前向布局；EPLB 从前向采样并更新后续 Router 表；Offload 接回专家执行。','本快照 Offload 要求单 worker / EP1，与 EP/EPLB 互斥；不是 EP4 主线上的额外一步。'];

// Relations mark concrete insertion points, not extra unconditional stages.
const batch=scenes.find(s=>s.id==='batch');
batch.attachments={context:[{label:'EPLB：模型前设置采样资格',text:'GPUModelRunner.execute_model 在 set_forward_context 前调用 self.eplb.prepare_forward；未启用时直接返回。'}],'batch-model':[{label:'SP：模型内分片',text:'模型侧按 TP 切 Token 行，Runner 维护尺寸；不是上下文再次切张量。'},{label:'EPLB：层内可选采样',text:'Router 读取已提交副本表；专家执行后、Finalize 前按资格 record_load。'}]};
const forward=scenes.find(s=>s.id==='forward');
forward.attachments={runner:[{label:'SP：尺寸上下文',text:'_forward_impl 的 _sequence_parallel_context 只维护来源尺寸；真正分片发生在模型包装层。'}],routed:[{label:'展开后看 Router / 通信 / EPLB',text:'这里唯一展示本层 forward_impl 入口，子图展开同一次调用。'}]};
routedScene.attachments={prepare:[{label:'SP：输入布局',text:'同一后端贯穿 Prepare、专家执行与 Finalize。AllGather 在 Router 前聚合输入。'}],router:[{label:'EPLB：读取当前副本表',text:'逻辑 Top-K 后映射到同一专家的已提交物理副本。'},{label:'Offload：另一个 EP1 配置',text:'独立配置中，Top-K 后的量化执行包装器准备驻留权重；不是 EP4 主线的附加步骤。'}],load:[{label:'EPLB：可选采样',text:'state 存在且本步满足采样条件时才记录；规划和搬运跨批次进行。'}],finalize:[{label:'SP：恢复来源布局',text:'与 Prepare 配对；按后端恢复或归约，避免重复 TP collective。'}]};
scenes.find(s=>s.id==='eplb').notes.unshift('接入位置：模型前准备采样资格；层内 Router 读当前表、专家后记录；窗口推进与异步迁移服务于后续前向。不是每层都重排权重。');
scenes.find(s=>s.id==='offload').notes.unshift('对照 MoE 路径：Top-K → ExpertOffloadMoEMethod.apply → LayerOffloadBinding.prepare → 原量化 apply；配置校验通过才进入此替代路径。');
overview.modules.factory.title='部署与加载';
overview.modules.context.title='一次批次执行';
overview.modules.context.subtitle='准备 Context · 模型执行 · 退出 Context';
overview.modules.runner.title='单层 MoE · 批次内部';
overview.modules.runner.subtitle='展开模型层内部：Runner 与路由专家';
overview.edges[1][2]='展开模型内部';
overview.notes=['先看部署，再读一次批次执行；“单层 MoE”是模型内部的展开。SP 接入布局，EPLB 从层内采样并更新后续 Router 表。','Offload 是单 worker / EP1 的替代配置，与本快照 EP/EPLB 互斥；不会作为 EP4 主线的一步执行。'];

batch.legacyPaths={'select-layer-comm':'select-context-active'};
batch.legacyNodes={routed:{view:'forward',node:'routed'}};

forward.rows.push(['model-resume']);forward.ids.push('model-resume');
forward.edges.push(['return','model-resume','返回模型，继续层循环']);
forward.connectors.push({path:'moe-model-resume',from:'return',to:'model-resume',caption:'本层返回到模型循环'});
forward.attachments['model-resume']=[{label:'Context 仍生效',text:'剩余模型层执行完，整个 self.model 返回，才退出外层 Context。'}];
forward.notes.push('底部返回到模型层循环，不是退出 Context；模型整体返回与 Context 恢复在批次总图中展示。');

overview.modules.context.subtitle='Context 范围内执行模型';
overview.modules.runner.subtitle='模型内部：路由与专家计算';
overview.modules.control.subtitle='计数 · 副本规划 · Router 表';
overview.edges[0][2]='就绪';overview.edges[1][2]='展开';
forward.desc='展开模型中的一层：Runner 编排路由与可选共享专家，合并结果后返回模型层循环。Context 在整个模型调用期间保持生效。';

forward.legacyPaths={'input-routed-entry':'input-forward-entry'};
forward.attachments['forward-entry']=[{label:'同一次调用内协调两路计算',text:'routed 始终执行；shared 仅模型配置时存在，事件控制重叠；不是拆分 Top-K 专家或把 Token 分成两批。'}];
forward.notes[1]='分支从同一个 _forward_impl 展开：routed 始终执行；shared 仅配置时存在。事件控制重叠；MegaMoE 已融合时跳过独立 shared forward。';

const eplbFeature=scenes.find(s=>s.id==='eplb');
eplbFeature.rows=[['control'],['mapping'],['load'],['step'],['rebalance'],['async'],['policy'],['transfer'],['commit'],['lookup']];eplbFeature.ids=eplbFeature.rows.flat();
eplbFeature.edges=[['control','mapping','模型前 → MoE 层内'],['mapping','load','专家执行后记录'],['load','step','后续采样阶段'],['step','rebalance','周期 / 在途条件'],['rebalance','async','统计快照与事件通知'],['async','policy','后台请求规划'],['policy','transfer','来源计划逐层执行'],['transfer','commit','前台提交接口差异',{kind:'compatibility'}],['commit','lookup','插件预期刷新逻辑',{kind:'compatibility'}],['lookup','mapping','后续 MoE 读取已提交表']];
eplbFeature.connectors=[{path:'batch-eplb-prepare',to:'control',caption:'模型前采样资格'},{path:'eplb-prepare-router',from:'control',to:'mapping',caption:'层内读当前表'},{path:'eplb-router-record',from:'mapping',to:'load',caption:'专家后记录'},{path:'eplb-record-step',from:'load',to:'step',caption:'批次后推进'},{path:'eplb-step-rearrange',from:'step',to:'rebalance',caption:'满足条件才重排'},{path:'eplb-rearrange-worker',from:'rebalance',to:'async',caption:'事件唤醒后台'},{path:'eplb-worker-policy',from:'async',to:'policy',caption:'STAIR 规划'},{path:'eplb-policy-transfer',from:'policy',to:'transfer',caption:'规划到实际搬运'},{path:'eplb-transfer-commit',from:'transfer',to:'commit',caption:'提交挂点核对'},{path:'eplb-commit-lookup',from:'commit',to:'lookup',caption:'插件内刷新次序'},{path:'eplb-lookup-next-router',from:'lookup',to:'mapping',caption:'后续前向读表',side:'right'}];
eplbFeature.desc='沿 MoE 负载形成反馈闭环：模型前资格 → 层内读表 / 记录 → 批次后窗口 → 后台规划迁移 → 前台安全提交 → 后续前向。';
eplbFeature.notes=['控制 / 数据关系图跨批次、前台线程、后台线程与 CPU 规划子进程，不是每个 MoE 层顺序跑完全部框。','已核对：本站 vLLM 6ed3615 / Ascend b54afa6 的提交入口不匹配；该插件官方验证配对的 vLLM c410543 具有对应入口。本站保持原快照，橙线不是运行调用。'];
eplbFeature.attachments={mapping:[{label:'MoE：逻辑 Top-K 后读表',text:'映射仅改变同一专家的副本位置。'}],load:[{label:'MoE：专家后、Finalize 前',text:'按资格记录有效负载，不在这里调用重排。'}],commit:[{label:'已核对 · 当前版本不匹配',text:'原理页列出匹配版本 c410543 与官方依据。'}]};
const offloadFeature=scenes.find(s=>s.id==='offload');
offloadFeature.rows=[['offload-check'],['offload-attach'],['router'],['residency'],['offload-exec'],['offload-restore']];offloadFeature.ids=offloadFeature.rows.flat();
offloadFeature.edges=[['offload-check','offload-attach','通过校验后部署挂载'],['offload-attach','router','加载完成后各批前向'],['router','residency','逻辑 Top-K 交给包装'],['residency','offload-exec','驻留 / 全层池的执行视图'],['offload-exec','offload-restore','finally 恢复后继续 Finalize']];
offloadFeature.connectors=[{path:'offload-config-entry',to:'offload-check',caption:'部署配置入口'},{path:'offload-check-attach',from:'offload-check',to:'offload-attach',caption:'配置到构造挂载'},{path:'offload-attach-router',from:'offload-attach',to:'router',caption:'加载后进入本批'},{path:'offload-router-residency',from:'router',to:'residency',caption:'Top-K 到驻留准备'},{path:'offload-residency-exec',from:'residency',to:'offload-exec',caption:'准备视图到量化执行'},{path:'offload-exec-restore',from:'offload-exec',to:'offload-restore',caption:'恢复原上下文'}];
offloadFeature.notes=['此为单 worker / EP1 对照：当前快照明确拒绝 EP、EPLB 和 SP 等组合，不插入 EP4 主线。','接续顺序：Offload 包装准备权重 → super().apply 进入父类适配器 → 具体 scheme.apply → 返回包装并 finally 恢复 → 原 Finalize。'];
eplbFeature.integration={title:'MRv2 EPLB 与 MoE 的反馈关系',stages:[['模型前','prepare_forward 设置采样资格'],['MoE 层内','Router 读当前表 → 专家计算 → record_load → Finalize'],['批次后 / 后台','成功采样阶段推进窗口，条件满足才规划和搬权重'],['安全提交','权重 / 映射就绪后刷新表；当前快照挂点存在差异'],['后续 MoE','后续前向读取已提交的新副本表']],caption:'箭头表示跨阶段控制与数据关系；后台搬运不是 MoE Token 通信，也不是每层必做重排。'};
offloadFeature.integration={title:'Offload 接入同一个 MoE 的位置',stages:[['独立部署配置','校验 → 构造时包装 quant_method → 加载与管理器初始化'],['原 MoE','Prepare → Router / Top-K'],['Offload 包装','按本批并集准备驻留 / 全层池权重与槽位 ID'],['原量化 scheme','使用准备好的视图执行专家'],['原 MoE 返回','finally 恢复通信对象 → Finalize → Runner']],caption:'仅支持矩阵内的单 worker / EP1；与本图 EP4 主线是配置对照，不能叠加 EP/EPLB/SP。'};
forward.integration={title:'SP / EPLB / Offload 接入位置',parallel:true,collapsed:true,stages:[['SP','模型分片 → Runner 尺寸上下文 → Prepare / Finalize'],['MRv2 EPLB','模型前采样资格；Router 当前表；专家后计数；批次后反馈'],['Offload 独立配置','Top-K → 驻留权重 → 原量化 apply → 恢复上下文']],caption:'SP、EPLB 是布局 / 反馈接点；当前快照 Offload 不能与 EP/EPLB/SP 同开。各主题顶部关系图与圆点继续展开源码。'};

// Read backend-specific preparation/restoration directly on the main trunk.
routedScene.variants=Object.fromEntries(Object.keys(communicationConnectors).map(key=>[key,{
 label:{ALLTOALL:'All-to-All',ALLGATHER:'AllGather',MC2:'MC2',FUSED_MC2:'FUSED_MC2'}[key],
 rows:routedScene.rows,ids:routedScene.ids,edges:routedScene.edges,
 connectors:routedScene.connectors.map(c=>c.path==='routed-prepare-entry'?{...prepareBackendConnectors[key][0]}:c.path==='load-finalize'?{...finalizeBackendConnectors[key][0],from:'load',to:'finalize',caption:'记录后恢复'}:c.path==='comm-finalize-no-eplb'?finalizeNoLoadConnectors[key][0]:c)
}]));
routedScene.notes[1]='在主干选择后端，首圆点和 Finalize 前的圆点直接展开对应源码；专家通信只展开 fused_experts 内部。';
routedScene.legacyViews={'comm-prepare':{view:'routed',node:'prepare'},'comm-finalize':{view:'routed',node:'finalize'}};
const commFeature=scenes.find(s=>s.id==='comm');
commFeature.legacyPaths={'alltoall-prepare-dispatch':'alltoall-execution-dispatch','allgather-prepare-dispatch':'allgather-execution-dispatch','mc2-prepare-dispatch':'mc2-execution-dispatch'};
commFeature.legacyNodes={prepare:{view:'routed',node:'prepare'},allgather:{view:'routed',node:'prepare'},mc2:{view:'routed',node:'prepare'},finalize:{view:'routed',node:'finalize'}};
commFeature.integration={title:'与路由主线的接续',stages:[['父图已完成','Prepare → Router → 专家计算方法'],['本子图','fused_experts：Dispatch → MLP → Combine'],['返回父图','可选负载记录 → Finalize']],caption:'展开的是同一次调用。FUSED_MC2 使用覆盖实现，不重复经过普通 MLP。'};

// SP is an inline layer option, not another execution framework.
overview.rows=[['factory','context','runner'],['control','offload-check']];overview.ids=overview.rows.flat();
delete overview.modules['sp-shard'];overview.edges=overview.edges.filter(([a,b])=>a!=='sp-shard'&&b!=='sp-shard');
overview.notes[0]='部署后沿一次批次执行阅读；SP 条件在模型 / Runner / Prepare / Finalize 的对应圆点展开，不另跑一条流程。';
routedScene.legacyViews.sp={view:'forward',path:'context-moe-entry'};
routedScene.legacyPaths={...routedScene.legacyPaths,'moe-sp-entry':'context-moe-entry','sp-shard-meta':'forward-entry-routed','sp-meta-ag':'allgather-prepare-entry','sp-meta-local':'alltoall-prepare-entry','sp-ag-collective':'allgather-prepare-entry','sp-local-dispatch':'alltoall-execution-dispatch','sp-ag-finalize':'allgather-combine-finalize','sp-local-finalize':'alltoall-combine-finalize'};
forward.attachments['forward-entry']=[{label:'SP：只维护来源尺寸',text:'DPMetadata 存在时维护 local_sizes；不切张量。随后协调 routed / 可选 shared。'}];
batch.attachments['batch-model']=batch.attachments['batch-model'].map(a=>a.label.startsWith('SP：')?{label:'SP：模型内按条件分片',text:'展开单层 MoE 的首圆点：Decoder 按 SP 条件做 RS / residual chunk，随后进入同一个 Runner。'}:a);
forward.integration.stages[0]=['SP 已合入主线','模型入口判定 → 层内尺寸上下文 → Prepare / Finalize'];

delete forward.attachments.runner;
forward.integration.caption="SP 条件沿主干展开；EPLB 是负载反馈。当前快照 Offload 与 EP/EPLB/SP 互斥。沿对应圆点继续看源码。";

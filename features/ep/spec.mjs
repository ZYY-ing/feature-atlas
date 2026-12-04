export const versions={vllm:{repo:'vllm-project/vllm',sha:'6ed3615cf6a3cb7921a26bc3d59949a789fd2bf8'},ascend:{repo:'vllm-project/vllm-ascend',sha:'b54afa62e8554caee22715d90ffe6a018d541b42'}};
const a='vllm_ascend/ops/fused_moe/',v='vllm/model_executor/layers/fused_moe/';
// Each anchor must exist in the pinned source. It selects original lines, never synthesized code.
const n=(id,title,repo,file,anchor,symbol,summary,input,output,note='')=>({id,title,repo,file,anchor,symbol,summary,input,output,note});
export const nodes=[
n('factory','进入 MoE 工厂','vllm',v+'layer.py','def FusedMoEFactory(', 'FusedMoEFactory','上游工厂组织 Router、RoutedExperts 和 MoERunner；Ascend 包装可先准备 Router 再传入。OOT 可插拔分发让 NPU 接口落到 Ascend 实现。','本层模型与并行配置','交给后续映射与对象构造的工厂入参','当前框定位工厂入口；接着沿图阅读归属、Runner 构造与权重加载。'),
n('runner','Ascend MoE Runner','ascend',a+'fused_moe.py','result = self._forward_entry(', 'AscendMoERunner.forward','组织输入变换、执行入口、共享与路由结果合并。该快照覆盖了上游 forward，而不是简单调用 super().forward。','hidden_states、router_logits','该层 MoE 输出'),
n('transform','继承上游输入变换','vllm',v+'runner/moe_runner.py','def apply_routed_input_transform(', 'MoERunner.apply_routed_input_transform','Ascend Runner 使用继承的方法准备 routed/shared 输入，表明跨仓库关系不只是单向调用。','原始 hidden_states','routed 与 shared 输入','这是继承方法调用；并非先执行一遍完整的上游 MoE。'),
n('routed','路由专家执行入口','ascend',a+'routed_experts.py','prepare_output = moe_comm_method.prepare(', 'AscendRoutedExperts.forward_impl','取得本层通信实例，prepare 输入，选专家后调用量化实现，并在结束时记录负载与恢复布局。','本地 Token 特征、logits','routed_out 与执行事件'),
n('router','Router / Top-K','ascend',a+'routed_experts.py','topk_weights, topk_ids = self._select_experts(', 'AscendRoutedExperts.forward_impl','依据模型规则选择逻辑专家和权重。EPLB 路径通过适配映射到物理专家。','[T,H]、[T,E]','权重与专家 ID：[T,k]','物理映射不能将逻辑专家替换为另一个专家。'),
n('comm','专家执行策略','ascend',a+'moe_comm_method.py','token_dispatch_output = self.token_dispatcher.token_dispatch(', 'MoECommMethod.fused_experts','分阶段后端在这里串联 Dispatch、专家 MLP、Combine，并返回专家任务计数。','专家 ID、权重、Token 特征','专家输出与计数','FUSED_MC2 可覆盖该方法，将多个阶段下沉到融合算子。'),
n('mlp','Grouped MLP','ascend',a+'moe_mlp.py','if quant_method.supports_fused_activation(', 'apply_moe_mlp','根据量化方法执行 GMM1、激活/量化和 GMM2。融合激活是条件分支，不能再重复执行普通激活。','分组后的专家输入','专家计算结果'),
n('finalize','恢复 Token 布局','ascend',a+'routed_experts.py','routed_out = _EXTRA_CTX.moe_comm_method.finalize(', 'AscendRoutedExperts.forward_impl','通信策略根据元数据恢复输出，是否归约依后端决定。','专家返回结果与 padding 信息','按原布局组织的 routed_out'),
n('shared','共享专家分支','ascend',a+'fused_moe.py','if self._megamoe_shared_expert_fused:', 'AscendMoERunner._forward_impl','共享分支可按事件与路由分支重叠。MegaMoE 若已融合共享计算，跳过独立分支。','shared_experts_input','shared_out 或已融合结果','这是并行/条件分支，不表示所有后端都有单独的共享 kernel。'),
n('return','上游输出补充钩子','vllm',v+'runner/moe_runner.py','def _maybe_add_zero_expert_output(', 'MoERunner._maybe_add_zero_expert_output','Ascend forward 结束时调用继承的上游钩子；仅 ZeroExpertRouter 等适用路径增加对应贡献。','合并并归约后的结果','返回模型的输出','一般模型可能为无操作。上游方法的模块归属不代表执行发生在另一个进程。'),
n('setup','构建 Runner 与通信实例','ascend',a+'moe_comm_method.py','def setup_moe_comm_method(', 'setup_moe_comm_method','初始化时按 MoE 执行配置注册不同通信实现。EP=1 时仅注册 AllGather 路径。','FusedMoEConfig 与已有专家映射','Runner 与可复用的后端实例'),
n('select','选择本批通信类型','ascend','vllm_ascend/ascend_forward_context.py','def select_moe_comm_method(', 'select_moe_comm_method','结合硬件策略、EP、Token 数及 LoRA 等约束选枚举，函数不创建实现对象。','批次 Token 数、配置','MoECommType','页面中的后端选择是阅读过滤器，不是一次真实 NPU 策略执行。'),
n('context','建立 Forward Context','ascend','vllm_ascend/platform.py','max_tokens_across_dp = dp_metadata.num_tokens_across_dp_cpu.max().item()', 'NPUPlatform.set_additional_forward_context','平台钩子读取 DP 元数据并选择本批通信类型，返回额外字段；vLLM 随后保存并启用 ForwardContext。每层再按 moe_config 取实例。','本批次元信息','forward context'),
n('prepare','准备通信输入','ascend',a+'prepare_finalize.py','class PrepareAndFinalizeWithAll2All(', 'PrepareAndFinalizeWithAll2All','处理输入量化、padding、Token 分片与回程恢复；SP 场景避免重复拆分。','本地 hidden_states','通信需要的输入与恢复元数据'),
n('alltoall','All-to-All Dispatch','ascend',a+'token_dispatcher.py','class TokenDispatcherWithAll2AllV(', 'TokenDispatcherWithAll2AllV','按目的 rank 分发 Token，保留恢复顺序所需元数据，目的卡仅接收其专家所需任务。','本地 Top-K 任务','接收的专家输入','同一 Token 的多专家任务数不一定等于网络传输行数；实现可能合并或重排。'),
n('combine','All-to-All Combine','ascend',a+'token_dispatcher.py','    def token_combine(self, hidden_states, combine_metadata, bias=None):', 'TokenDispatcherWithAll2AllV.token_combine','专家输出根据 Dispatch 元数据送回来源卡并还原。此处是通信回程，不是训练反向传播。','专家输出、combine_metadata','来源卡的路由输出'),
n('allgather','AllGather 路径','ascend',a+'prepare_finalize.py','class PrepareAndFinalizeWithAllGather(', 'PrepareAndFinalizeWithAllGather','收集组内输入、执行本地专家贡献，回程归约并恢复 Token 所有权。','局部 Token 与 logits','聚合输入 / 归约输出','峰值受聚合后的输入、logits 及中间缓冲影响。'),
n('mc2','MC2 Dispatch / Combine','ascend',a+'moe_comm_method.py','class MC2CommImpl(', 'MC2CommImpl','选择 MC2 Dispatcher 与 prepare/finalize 组合，使用 Ascend 专用通信算子。','本地路由任务','通信与计算输入输出','容量、拓扑与硬件约束必须由实际配置校验。'),
n('fused','FUSED_MC2','ascend',a+'moe_comm_method.py','class FusedMC2CommImpl(', 'FusedMC2CommImpl','融合执行路径可将分发、专家计算与回收下沉到更少算子，需匹配格式与功能。','路由任务与量化权重','融合专家结果','不能把普通 Dispatch→MLP→Combine 当作该后端的固定 kernel 序列。'),
n('sp-shard','模型侧 Token 分片','ascend','vllm_ascend/models/common/ops/sequence_parallel.py','def _ascend_sp_shard_impl(', '_ascend_sp_shard_impl','将 Token 行 pad 到 P 的倍数，再按 TP rank 取连续块；H 不切分。','[T,H]','[ceil(T/P),H]'),
n('sp-meta','上游 SP 尺寸上下文','vllm',v+'runner/moe_runner.py','def _sequence_parallel_context(', 'MoERunner._sequence_parallel_context','通过 sp_local_sizes 维护来源边界，供后续可变长通信使用，本身不再切 tensor。','DP metadata、SP size','分片尺寸上下文'),
n('sp-collective','EP 收集与再分片','ascend','vllm_ascend/ops/register_custom_ops.py','def _maybe_all_gather_and_maybe_unpad_impl(', '_maybe_all_gather_and_maybe_unpad_impl','SP 布局下按各 rank 的真实分片尺寸收集、去补齐，避免把 padding 当有效 Token。','SP 分片与尺寸元数据','收集并去补齐的输入'),
n('control','MRv2 EPLB Controller','ascend','vllm_ascend/worker/v2/eplb.py','class AscendEPLBController(', 'AscendEPLBController','继承上游控制器，构建 Ascend 状态并设置批次负载采集阶段。','并行与 EPLB 配置','AscendEplbState'),
n('load','记录有效执行负载','ascend','vllm_ascend/distributed/eplb/eplb_state.py','    def record_load(', 'AscendEplbLayerState.record_load','按执行后的物理专家统计有效任务，结合来源信息去除补齐和重复数据。','专家任务计数、有效掩码','负载窗口记录'),
n('rebalance','上游布局重排事务','vllm','vllm/distributed/eplb/eplb_state.py','    def rearrange(', 'EplbState.rearrange','上游维护负载窗口、placement 与重排生命周期，调用策略并协调搬运。','统计负载与当前布局','新的专家布局与迁移工作'),
n('async','上游异步搬运 worker','vllm','vllm/distributed/eplb/async_worker.py','def start_async_worker(', 'start_async_worker','异步迁移状态机与主线程提交协作，不意味着权重搬运免费或无需同步。','迁移计划与权重视图','可提交的层结果'),
n('lookup','刷新物理专家 lookup','ascend','vllm_ascend/distributed/eplb/eplb_state.py','    def refresh_expert_replica_routing_table(', 'AscendEplbLayerState.refresh_expert_replica_routing_table','依据已提交 placement 原位更新稳定设备表，保持图捕获与长期引用有效。','已提交物理布局','逻辑到物理路由表','更新映射必须晚于对应权重就绪，随后才能确认接收缓冲可复用。'),
n('offload-check','Offload 支持边界','ascend','vllm_ascend/distributed/expert_transfer/expert_offload_config.py','def validate_expert_offload_config(', 'validate_expert_offload_config','本快照要求 950、单 worker，拒绝 EP/EPLB 等不支持组合，不能叠加到当前 EP 配置。','模型、硬件、并行配置','通过校验或明确报错'),
n('residency','准备驻留专家','ascend','vllm_ascend/distributed/expert_transfer/expert_offload_manager.py','    def prepare(self, layer, topk_ids):', 'LayerOffloadBinding.prepare','按阶段与本批专家并集选择驻留槽或全层池，并返回对应权重视图、执行 ID 和通信实例。','本批 Top-K 专家集合、Decode/Prefill 状态','执行权重视图、执行 ID、通信实例','专家权重保存在 CPU；专家计算仍在 NPU。'),
n('offload-exec','复用量化专家执行','ascend','vllm_ascend/quantization/method_adapters.py','    def apply(', 'AscendFusedMoEMethod.apply','Offload 包装通过 super().apply 进入此父类适配器，再由 self.quant_method.apply 委派具体 MXFP 量化方案。返回后沿下一圆点恢复通信上下文。','准备好的执行权重视图、槽位 ID、Token 与路由系数','具体量化方案返回的专家结果')
];
Object.assign(nodes.find(n=>n.id==='residency'),{sourceDisclosure:true,additional:[
 {repo:'ascend',file:'vllm_ascend/distributed/expert_transfer/expert_offload_manager.py',symbol:'LayerOffloadBinding.load_resident',scope:'LayerOffloadBinding.load_resident',within:'LayerOffloadBinding',anchor:'def load_resident(',lines:9,before:0},
 {repo:'ascend',file:'vllm_ascend/distributed/expert_transfer/expert_offload_manager.py',symbol:'FullExpertPool.load_layer',scope:'FullExpertPool.load_layer',within:'FullExpertPool',anchor:'def load_layer(',lines:9,before:0},
 {repo:'ascend',file:'vllm_ascend/distributed/expert_transfer/expert_weight_transfer.py',symbol:'TorchExpertTransfer.copy_experts',scope:'TorchExpertTransfer.copy_experts',within:'TorchExpertTransfer',anchor:'def copy_experts(',lines:36,before:0}
]});
nodes.push(
n('groups','建立 EP 通信组','vllm','vllm/distributed/parallel_state.py','    global _EP','initialize_model_parallel','固定 PP 坐标，将 DP、PCP、TP 维组合成该阶段的 EP 组。组存在不代表专家切分开关已经生效。','进程拓扑、并行配置','组成员与组内 EP rank'),
n('registration','Ascend 接入上游接口','ascend','vllm_ascend/utils.py','        "MoERunner": AscendMoERunner,','register_ascend_customop','OOT 注册将上游 MoERunner / RoutedExperts 接口解析为 Ascend 类；工厂 patch 适配 Router 与 EPLB。','上游可插拔接口','Ascend 实现类'),
n('placement','计算专家归属与 expert_map','vllm',v+'expert_map_manager.py','def determine_expert_map(','determine_expert_map','将物理专家 ID 映射为本地槽位；非本地专家标为 -1。线性部署可按连续范围理解。','EP rank / size、物理专家数','local_num_experts、expert_map'),
n('weights','将 checkpoint 写入本地专家','vllm',v+'routed_experts.py','expert_id = self._map_global_expert_id_to_local_expert_id(global_expert_id)','RoutedExperts.weight_loader','把全局物理专家 ID 转成本地索引，跳过非本地权重，再按 w1/w2/w3、量化格式与分片规则写入。','checkpoint 权重、专家与 shard ID','本地参数存储'),
n('quant','专家计算方法：未量化 / 量化','ascend',a+'routed_experts.py','        moe_comm_method = _EXTRA_CTX.moe_comm_method','AscendUnquantizedFusedMoEMethod.apply','量化配置与平台适配决定具体专家计算方法。当前展示未量化示例（QuantType.NONE），由 apply 委托通信后端组织专家执行。','X、Top-K、权重','FusedExpertsResult'),
n('output','合并共享贡献与必要归约','ascend',a+'fused_moe.py','        # Apply output transform (e.g. latent -> full dim)','AscendMoERunner.forward','完成输出变换、shared+routed 合并和最终条件归约；已经归约的输出不能重复求和。','shared_output、fused_output、归约标志','该 MoE 层输出'),
n('mapping','EPLB：选择同一专家的物理副本','ascend','vllm_ascend/patch/platform/patch_fused_moe.py','def _ascend_apply_eplb_mapping(','_ascend_apply_eplb_mapping','Router 映射钩子读取当前副本表；已返回物理 ID 的 Top-K 路径跳过重复映射。','逻辑 Top-K ID、当前副本表','物理 Top-K ID'),
n('ag-dispatch','按本卡专家重排输入','ascend',a+'token_dispatcher.py','    def token_dispatch(','TokenDispatcherWithAllGather.token_dispatch','从聚合后的输入中组织本卡专家任务，并生成分组计数和恢复元数据。','聚合 Token 与路由','本地专家分组输入'),
n('ag-combine','还原本卡的 Token 贡献','ascend',a+'token_dispatcher.py','    def token_combine(self, hidden_states, combine_metadata, bias=None):','TokenDispatcherWithAllGather.token_combine','撤销专家排列，合成本卡对每个 Token 的贡献；跨 rank 的归约属于后续 finalize。','本地专家输出','本卡 Token 贡献'),
n('mc2-dispatch','MC2 设备分发','ascend',a+'token_dispatcher.py','    def token_dispatch(','TokenDispatcherWithMC2.token_dispatch','使用设备 MoE 通信算子，返回本地专家输入、任务分组与回程元数据。','本地路由任务','本卡专家任务'),
n('mc2-combine','MC2 设备回程','ascend',a+'token_dispatcher.py','    def token_combine(self, hidden_states, combine_metadata, bias=None):','TokenDispatcherWithMC2.token_combine','使用与分发配对的设备回程算子，将专家贡献归还来源 Token。','专家输出、MC2 元数据','来源 Token 的输出'),
n('step','推进采样窗口与异步状态','ascend','vllm_ascend/distributed/eplb/eplb_state.py','    def step(','AscendEplbState.step','Ascend 维护采样时间轴和有效性，再调用上游 step 推进周期与异步结果检查。','本次有效负载 / dummy / profile','负载窗口与状态推进'),
n('policy','规划副本数、放置与来源','ascend','vllm_ascend/distributed/eplb/policy/factory.py','def create_eplb_policy(','create_eplb_policy','选择 default 或 stair；STAIR 使用时间窗风险、搜索预算和迁移约束产生新布局与来源计划。','逻辑专家负载、旧布局、预算','目标 placement 与迁移来源'),
n('transfer','搬运实际专家权重','ascend','vllm_ascend/distributed/eplb/explicit_transfer.py','def stage_explicit_layer_transfer(','stage_explicit_layer_transfer','按计划的 source rank/slot 搬运真实量化权重视图；HIXL / Gloo 是迁移数据通道。','目标布局与来源、权重视图','待提交层的接收工作区'),
n('commit','前台安装权重并安全发布','ascend','vllm_ascend/patch/platform/patch_eplb.py','    def _move_to_workspace(*args, **kwargs):','_wrap_move_to_workspace._move_to_workspace','待结果就绪后安装层权重与映射，刷新设备路由表，最后确认结果已消费，允许复用接收工作区。','后台就绪结果','新布局生效与消费确认')
);
const get=id=>nodes.find(n=>n.id===id);
Object.assign(get('context'),{symbol:'NPUPlatform.set_additional_forward_context',summary:'MRv2 每批建立额外上下文：使用 DP 最大 Token 数统一选通信枚举；每层再按配置匹配实现对象。'});
Object.assign(get('router'),{anchor:'    def _select_experts(',symbol:'AscendRoutedExperts._select_experts'});
get('prepare').title='Prepare：准备通信输入';
get('load').summary='根据后端选择算子计数或 AllGather 有效来源掩码重计数，再按采样资格记录本地物理专家负载。';
get('rebalance').note='AscendEplbState.rearrange 的 STAIR 异步自定义统计分支可直接发布数据，不必逐次调用上游 rearrange；上游仍拥有通用状态机。';
get('ag-dispatch').within='TokenDispatcherWithAllGather';get('ag-combine').within='TokenDispatcherWithAllGather';
get('mc2-dispatch').within='TokenDispatcherWithMC2';get('mc2-combine').within='TokenDispatcherWithMC2';
get('combine').within='TokenDispatcherWithAll2AllV';
get('alltoall').anchor='    def token_dispatch(';get('alltoall').within='TokenDispatcherWithAll2AllV';
get('shared').occurrence='last';
get('registration').additional=[{file:'vllm_ascend/patch/platform/patch_fused_moe.py',anchor:'_fused_moe_layer.FusedMoEFactory = _ascend_FusedMoE',symbol:'Ascend 工厂绑定',lines:11}];
get('rebalance').additional=[{repo:'ascend',file:'vllm_ascend/distributed/eplb/eplb_state.py',anchor:'    def rearrange(',symbol:'AscendEplbState.rearrange',lines:36}];
Object.assign(get('step'),{within:'AscendEplbState',scope:'AscendEplbState.step',lines:46,before:0,additional:[
 {repo:'vllm',file:'vllm/distributed/eplb/eplb_state.py',symbol:'EplbState.step · 参数与 dummy/profile',within:'EplbState',scope:'EplbState.step',anchor:'    def step(',lines:34,before:0},
 {repo:'vllm',file:'vllm/distributed/eplb/eplb_state.py',symbol:'EplbState.step · 窗口、重排时钟与异步检查',within:'EplbState',scope:'EplbState.step',anchor:'# Update the expert load sliding window',lines:53,before:0}
]});
get('policy').additional=[{file:'vllm_ascend/distributed/eplb/policy/stair.py',anchor:'    def expert_risk(',symbol:'StairEplbPolicy.expert_risk'}];
get('mapping').additional=[{file:a+'eplb.py',anchor:'def map_to_physical(',symbol:'map_to_physical',lines:50}];
get('commit').lines=75;get('output').lines=16;get('placement').lines=94;
get('groups').anchor='    assert _EP is None, "expert parallel group is already initialized"';
Object.assign(get('prepare'),{anchor:'    def prepare(',within:'PrepareAndFinalizeWithAll2All',symbol:'PrepareAndFinalizeWithAll2All.prepare',lines:60});
Object.assign(get('allgather'),{anchor:'    def prepare(',within:'PrepareAndFinalizeWithAllGather',symbol:'PrepareAndFinalizeWithAllGather.prepare',lines:48});
get('allgather').additional=[{file:a+'prepare_finalize.py',anchor:'    def finalize(',within:'PrepareAndFinalizeWithAllGather',symbol:'PrepareAndFinalizeWithAllGather.finalize',lines:65}];
get('control').additional=[{file:'vllm_ascend/worker/v2/eplb.py',anchor:'    def prepare_forward(',symbol:'AscendEPLBController.prepare_forward',lines:36}];
get('fused').additional=[{file:a+'moe_comm_method.py',anchor:'    def fused_experts(',within:'FusedMC2CommImpl',symbol:'FusedMC2CommImpl.fused_experts',lines:45}];
get('offload-check').lines=85;
Object.assign(get('rebalance'),{title:'汇总需求并请求重排',repo:'ascend',file:'vllm_ascend/distributed/eplb/eplb_state.py',symbol:'AscendEplbState.rearrange',lines:36,summary:'Ascend 自定义异步统计路径收集并发布逻辑需求；其他条件委托上游 rearrange，不能画成每次必经的上游嵌套调用。'});
get('rebalance').additional=[{repo:'vllm',file:'vllm/distributed/eplb/eplb_state.py',anchor:'    def rearrange(',symbol:'EplbState.rearrange'}];
get('async').title='异步重排与搬运';
get('async').additional=[{repo:'ascend',file:'vllm_ascend/patch/platform/patch_eplb.py',anchor:'def _wrap_async_worker(',symbol:'_wrap_async_worker._run',lines:76}];
Object.assign(get('router'),{anchor:'        topk_weights, topk_ids = self.router._select_experts(',lines:6});
get('routed').additional=[{file:a+'routed_experts.py',anchor:'        eplb_state = self.router.eplb_state',symbol:'AscendRoutedExperts.forward_impl · MRv2 load recording',lines:27}];
get('load').lines=74;
Object.assign(get('policy'),{file:'vllm_ascend/distributed/eplb/policy/stair.py',anchor:'    def plan_layer(',symbol:'StairEplbPolicy.plan_layer',scope:'StairEplbPolicy.plan_layer',within:'StairEplbPolicy',lines:89,before:0,sourceDisclosure:true,summary:'STAIR 的层内核心：生成副本数候选，为每个候选计算位置与来源，再比较新旧布局并选优。后台入口圆点负责 IPC 与筛层，本模块直接展开策略本身。',additional:[
 {symbol:'incremental_replica_candidates · 生成副本数候选',scope:'StairEplbPolicy.incremental_replica_candidates',anchor:'current = cls.placement_replica_counts(',lines:30,before:0},
 {symbol:'lpt_placement · 排序副本与筛选合法 rank',scope:'StairEplbPolicy.lpt_placement',anchor:'per_replica_risks =',lines:29,before:0},
 {symbol:'lpt_placement · 比较放入后的 rank 风险',scope:'StairEplbPolicy.lpt_placement',anchor:'existing_mask =',lines:35,before:0},
 {symbol:'lpt_placement · 迁移可行性与回退',scope:'StairEplbPolicy.lpt_placement',anchor:'if expert_is_incoming:',occurrence:'last',lines:26,before:0},
 {symbol:'lpt_placement · 对齐槽位并返回迁移来源',scope:'StairEplbPolicy.lpt_placement',anchor:'placement = cls._align_target_slots(',lines:12,before:0}
]});
export {scenes} from './views.mjs';
export const manifest={id:'ep',name:'Expert Parallelism',label:'EP 专家并行',version:'MRv2 · 阅读快照',coverage:'固定源码的核心路径；非穷尽动态调用图，未在 NPU 执行。',versions};
manifest.audit={
 intro:'当前图保留原有固定 SHA，以实际源码为准核对课程与 Notebook。课程是参考资料，版本不同的接口不直接搬用。',
 comparison:[{label:'课程 vLLM',sha:'05caae03c20f69436ff7ec23ded339ea104f1a01'},{label:'课程 Ascend',sha:'6e3299ab492ddbadb4c8e3a00b88c982c9a28131'}],
 conclusion:'已纠正：生命周期连成单线、遗漏 shared/最终归约、SP 后端边界、EPLB 前台提交以及版本接口差异。覆盖核心路径，尚未穷举所有模型与量化后端。两份本站 SHA 是阅读快照，未验证为兼容安装组合；未执行 NPU 推理。',
 report:'https://github.com/ZYY-ing/feature-atlas/blob/main/docs/mrv2-audit.md',
 reference:'https://eplb-mrv2-course-6d92.sharpcairn1.chatgpt.site/topics'
};

get('groups').additional=[{repo:'ascend',file:'vllm_ascend/distributed/parallel_state.py',symbol:'init_ascend_model_parallel',scope:'init_ascend_model_parallel',anchor:'# EP like group ranks',lines:15}];
get('setup').additional=[{repo:'ascend',file:a+'fused_moe.py',symbol:'AscendMoERunner.__init__',within:'AscendMoERunner',anchor:'setup_moe_comm_method(self.moe_config)',lines:4}];
Object.assign(get('transform'),{title:'输入变换与共享输入准备',repo:'ascend',file:a+'fused_moe.py',symbol:'AscendMoERunner.apply_routed_input_transform',anchor:'    def apply_routed_input_transform(',within:'AscendMoERunner',summary:'Ascend 包装先准备适用的共享输入，再经 super 委托上游变换；覆盖与继承同时存在。'});
nodes.push(n('route-target','返回专家执行入口','ascend',a+'routed_experts.py','fused_experts_results: FusedExpertsResult = self.quant_method.apply(','AscendRoutedExperts.forward_impl','Router 结果沿调用栈返回，RoutedExperts 将同一批 Top-K IDs / weights 交给 quant_method.apply。内部执行在路由主线继续展开。','物理 Top-K IDs、weights 与准备后的 X','执行方法 apply 的入参'));
Object.assign(get('route-target'),{within:'AscendRoutedExperts',scope:'AscendRoutedExperts.forward_impl',lines:8});
get('mapping').additional=[
 {file:a+'eplb.py',anchor:'def map_to_physical_for_ascend(',symbol:'map_to_physical_for_ascend',lines:12},
 {file:a+'eplb.py',anchor:'op_func=map_to_physical_for_ascend,',symbol:'Ascend mapping operator registration',lines:4}
];

// Batch lifetime nodes reuse existing pinned files and note anchors.
nodes.push(
 n('context-active','Context 生效','vllm','vllm/forward_context.py','def override_forward_context(','override_forward_context','保存先前 Context，将本批 Context 设为当前值；yield 进入调用者 with 体，离开时恢复旧值。','本批 ForwardContext、先前 Context','模型与 MoE 可读取本批元数据'),
 n('batch-model','执行模型 · 展开单层 MoE','vllm','vllm/v1/worker/gpu/model_runner.py','model_output = self.model(**model_inputs)','GPUModelRunner.execute_model','在 Context 生效的 with 范围内执行当前 PP stage 的模型；逐层调用，其中 MoE 层进入 Ascend Runner。','model_inputs 与当前 Context','当前 PP stage 的 model_output'),
 n('batch-return','模型返回 · 恢复旧 Context','vllm','vllm/forward_context.py','_forward_context = prev_context','override_forward_context','整个模型调用结束后退出 with，finally 恢复先前 Context；正常返回继续 runner 后处理。单层 MoE 返回不会提前退出本批 Context。','模型调用返回、保存的先前 Context','旧 Context 已恢复，继续后处理')
);
Object.assign(get('context'),{title:'准备本批上下文',summary:'复用已同步的 DP 尺寸建立元数据，进入 NPU 平台钩子；后续选通信枚举，再由上游创建并启用 Context。',input:'DP 同步尺寸、Token 数、硬件与功能约束',output:'DPMetadata 与平台选择参数'});
Object.assign(get('context-active'),{scope:'override_forward_context',lines:14,before:0});
Object.assign(get('batch-model'),{scope:'GPUModelRunner.execute_model',within:'GPUModelRunner',lines:1,before:1});
Object.assign(get('batch-return'),{scope:'override_forward_context',lines:1,before:1,additional:[{repo:'vllm',file:'vllm/v1/worker/gpu/model_runner.py',symbol:'GPUModelRunner.execute_model',scope:'GPUModelRunner.execute_model',within:'GPUModelRunner',anchor:'self.kv_connector.finish_forward()',lines:3,before:0}]});

nodes.push(n('model-resume','返回模型 · 继续层循环','vllm','vllm/model_executor/models/deepseek_v2.py','return final_hidden_states.view(num_tokens, hidden_dim)','DeepseekV2MoE.forward','当前 MoE 层返回到 Decoder，再回到当前 PP stage 的层循环。Context 仍生效，剩余层可继续读取；模型整体返回才退出外层 Context。','本层 MoE 输出','模型下一步层计算的输入'));
Object.assign(get('model-resume'),{scope:'DeepseekV2MoE.forward',within:'DeepseekV2MoE',lines:1,before:1});

nodes.push(n('forward-entry','本层执行实现 · 协调两路计算','ascend',a+'fused_moe.py','def _forward_impl(','AscendMoERunner._forward_impl','同一个执行实现始终调用路由专家；若模型配置共享组件，则准备共享输入与事件，另行协调共享计算。不是将 Top-K 专家或 Token 拆成两个集合。','routed 输入、logits、可选 shared 输入','路由专家执行；配置时增加共享贡献与里程碑'));
Object.assign(get('forward-entry'),{scope:'AscendMoERunner._forward_impl',within:'AscendMoERunner',lines:18,before:0});

Object.assign(get('shared'),{file:a+'shared_experts.py',anchor:'def forward(',symbol:'AscendSharedExperts.forward',scope:'AscendSharedExperts.forward',within:'AscendSharedExperts',lines:59,before:0,summary:'接收共享输入与路由里程碑，完成共享 MLP；多流重叠由配置控制。MegaMoE 已融合时，Runner 跳过此独立接口。',input:'准备好的共享输入、路由里程碑与可选 Gate-Up 提交结果',output:'独立共享输出 shared_out'});delete get('shared').occurrence;

Object.assign(get('sp-shard'),{title:'模型侧 SP：主输入 RS / residual 分片',repo:'vllm',file:'vllm/model_executor/models/deepseek_v2.py',symbol:'DeepseekV2DecoderLayer.forward',scope:'DeepseekV2DecoderLayer.forward',within:'DeepseekV2DecoderLayer',anchor:'hidden_states = tensor_model_parallel_reduce_scatter(hidden_states, 0)',lines:13,before:6,summary:'当前 DeepSeek MoE-SP 路径将 Attention 的 TP 部分结果求和并按 Token 分片；residual 在需要时直接 chunk。之后以 already_sequence_parallel=True 进入 MoE。',input:'Attention 各 TP 部分贡献、residual',output:'当前 rank 的有效 Token 分片及对齐 residual',additional:[{repo:'ascend',file:'vllm_ascend/models/common/ops/sequence_parallel.py',symbol:'_ascend_sp_shard_impl',scope:'_ascend_sp_shard_impl',within:undefined,anchor:'def _ascend_sp_shard_impl(',lines:14,before:0}]});
Object.assign(get('control'),{title:'模型前设置 EPLB 采样资格',symbol:'AscendEPLBController.prepare_forward',anchor:'def prepare_forward(',scope:'AscendEPLBController.prepare_forward',within:'AscendEPLBController',lines:29,before:0,summary:'模型调用前设置采样资格、有效 Token 来源等；此处不执行专家，也不立刻重排权重。',input:'本批有效 Token、阶段、已绑定 state',output:'本步 should_record 等资格与来源信息',additional:[{file:'vllm_ascend/worker/v2/eplb.py',symbol:'AscendEPLBController.prepare_load',scope:'AscendEPLBController.prepare_load',within:'AscendEPLBController',anchor:'def prepare_load(',lines:6,before:0}]});
Object.assign(get('async'),{title:'后台循环：规划与迁移',repo:'ascend',file:'vllm_ascend/patch/platform/patch_eplb.py',symbol:'_wrap_async_worker._run',scope:'_wrap_async_worker._run',within:undefined,anchor:'    def _run(',lines:16,before:0,additional:[{repo:'vllm',file:'vllm/distributed/eplb/async_worker.py',symbol:'start_async_worker',scope:'start_async_worker',within:undefined,anchor:'def start_async_worker(',lines:25,before:0}]});
get('commit').title='前台提交 · 当前快照接口不匹配';get('commit').summary='已核对：本站 vLLM 6ed3615 的类方法与 Ascend b54afa6 读取的模块级入口不匹配。该插件官方验证配对的 vLLM c410543 具有匹配的模块级入口；本站保留原快照，版本依据见原理页。';
get('commit').additional=[{repo:'vllm',file:'vllm/distributed/eplb/eplb_state.py',symbol:'EplbModelState._move_to_workspace',scope:'EplbModelState._move_to_workspace',within:'EplbModelState',anchor:'def _move_to_workspace(',lines:26,before:0}];
nodes.push(n('offload-attach','部署挂载 Offload 包装','ascend','vllm_ascend/distributed/expert_transfer/expert_offload_utils.py','def expert_offload_weights(','expert_offload_weights','专家构造期间在主机分配参数；离开上下文后挂载 Offload 执行包装与逐层 Binding。加载完成后管理器再关联各层和全层池。','原生量化方法、配置与专家层','包装后的 quant_method、LayerOffloadBinding'));
Object.assign(get('offload-attach'),{scope:'expert_offload_weights',lines:23,before:0});
Object.assign(get('offload-exec'),{scope:'AscendFusedMoEMethod.apply',within:'AscendFusedMoEMethod',lines:17,before:0});
nodes.push(n('offload-restore','恢复后完成 MoE 输出','ascend',a+'moe_comm_method.py','def finalize(','MoECommMethod.finalize','前一圆点已执行 Offload 的 finally 并恢复原通信实例；正常返回后，本模块使用原实例配对的 finalize 完成输出布局处理，再返回路由专家流程。','专家输出、已恢复的原通信实例与输出布局参数','完成 Finalize 的 routed_out'));
Object.assign(get('offload-restore'),{scope:'MoECommMethod.finalize',within:'MoECommMethod',lines:8,before:0});

manifest.audit.conclusion+=' 本次补链确认：本站上游提交入口是 EplbModelState 方法，Ascend patch 读取模块级函数；EPLB 图用接口对照标记此处，不能当作已验证连通的调用。';

nodes.push(n('comm-result','执行结果返回父图','ascend',a+'moe_comm_method.py','class FusedExpertsResult:','FusedExpertsResult','fused_experts 返回专家输出、任务计数和事件；沿 apply 回到 RoutedExperts，随后才进入可选负载记录与 Finalize。','Combine 或融合实现产生的输出与元数据','FusedExpertsResult，交回父图执行主线'));
get('comm-result').lines=12;
Object.assign(get('fused'),{anchor:'    def fused_experts(',within:'FusedMC2CommImpl',scope:'FusedMC2CommImpl.fused_experts',symbol:'FusedMC2CommImpl.fused_experts',lines:18});

Object.assign(get('prepare'),{file:a+'moe_comm_method.py',anchor:'    def prepare(',within:'MoECommMethod',scope:'MoECommMethod.prepare',symbol:'MoECommMethod.prepare',lines:16,summary:'主干在 Top-K 之前调用当前通信实例的 Prepare；按后端保存的 prepare_finalize 分发，首圆点展开具体实现。'});

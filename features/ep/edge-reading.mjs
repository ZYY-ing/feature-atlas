import {applyLaterReadingRules} from './later-reading.mjs';
// Human-reviewed explanations for outgoing edges. Sources here explain this
// edge only; prior bindings are separated from code executed on this edge.
const ref=(repo,file,symbol,anchor,lines=8)=>({repo,file,symbol,scope:symbol,within:symbol.includes('.')?symbol.split('.')[0]:undefined,anchor,lines});
const f=(repo,file,symbol,lines=8)=>ref(repo,file,symbol,'def '+symbol.split('.').at(-1)+'(',lines);
const at=(r,anchor,lines=8)=>({...r,anchor,lines});
const step=(source,title,note,role='callsite')=>({source,title,note,role});
const roles={call:'callsite',dispatch:'resolution',inheritance:'resolution',registration:'resolution',callback:'resolution',return:'resume',conditional:'branch',flow:'implementation',binding:'binding'};
export function applyEdgeReading(paths){
 const path=id=>paths.find(p=>p.id===id);
 const set=(id,key,summary,build)=>{const p=path(id),e=p.edges.find(e=>e.from+'>'+e.to===key);if(!e)throw Error('Missing edge '+id+':'+key);e._reading={summary,steps:build(e.sources,p,e)};};
 const multi=(id,key,summary,spec)=>set(id,key,summary,sources=>spec.map(([i,title,note,role])=>step(sources[i],title,note,role)));
 const startup='startup-registration',factory='groups-factory',placement='factory-placement',setup='placement-setup',weights='setup-weights',groups='registration-groups';
 set(startup,'wrapper>ctor','先把 worker_cls 字符串解析为类，再调用这个类创建对象；Python 因而进入 NPUWorker.__init__。',(s)=>[
  step(at(s[1],s[1].anchor,3),'读取路径并解析成类','当前 init_worker 调用 resolve_obj_by_qualname。此时 worker_cls 是类的完整路径字符串。'),
  step(f('vllm','vllm/utils/import_utils.py','resolve_obj_by_qualname',6),'解析器如何得到类','拆出模块路径和类名，导入模块，再用 getattr 取出 NPUWorker 类对象。','implementation'),
  step(s[0],'创建真实 Worker 对象','worker_class 此时指向 NPUWorker 类；worker_class(**kwargs) 创建对象并执行该类的 __init__，结果保存到包装对象的 self.worker。'),
  step({repo:'ascend',file:'vllm_ascend/device/hardware_profile.py',symbol:'default worker class',anchor:'_DEFAULT_WORKER_CLS = "vllm_ascend.worker.worker.NPUWorker"',lines:3},'普通 NPU 类路径的来源','这是普通 NPU profile 使用的默认类路径，不是 init_worker 在此处执行的代码。','prior'),
  step({repo:'ascend',file:'vllm_ascend/platform.py',symbol:'platform worker selection',anchor:'parallel_config.worker_cls = hardware_profile.default_worker_cls',lines:3},'平台配置写入 worker_cls','此前平台配置阶段将默认路径写入 parallel_config.worker_cls；init_worker 随后读取该配置。','prior')
 ]);
 multi(startup,'adapt>binding','adapt_patch 导入 worker 补丁包；沿导入语句到工厂绑定替换。模块导入执行不是依次调用四个普通函数。',[
  [0,'导入 worker 补丁包','普通 worker 分支执行 from vllm_ascend.patch import worker。','implementation'],
  [1,'包内导入工厂补丁','worker/__init__.py 导入 patch.worker.patch_fused_moe。','implementation'],
  [2,'复用平台工厂补丁','worker 补丁导入 platform.patch_fused_moe，复用同一份绑定逻辑。','implementation'],
  [3,'实际替换绑定的位置','将上游工厂名称以及已导入模型的相关名称绑定到 Ascend 包装；此处不执行 MoE 前向。','binding']]);
 multi(startup,'binding>resume','补丁导入结束，返回原来的 NPUWorker 构造函数。',[
  [0,'导入调用的返回位置','adapt_patch() 返回后继续执行原构造函数；下一次注册调用由下一节点展示。','resume']]);
 multi(startup,'register>oot','先准备接口名到 Ascend 类的映射，再遍历该映射，逐项调用上游注册函数。',[
  [1,'本函数准备的映射','MoERunner / RoutedExperts 对应 Ascend 类。这是本函数中的登记数据。','implementation'],
  [0,'调用上游注册函数的位置','循环把 op_cls 类对象和 name 传入 CustomOp.register_oot；下一节点从这个函数内部继续。']]);
 multi(groups,'registered>proc','NPUWorker 构造返回给 init_worker，init_worker 再返回 WorkerProc；这是沿已有调用栈返回。',[
  [1,'真实 worker 构造的返回位置','NPUWorker 创建完成后，实例保存到包装对象 self.worker，init_worker 随后结束。','resume'],
  [0,'包装层返回启动器的位置','wrapper.init_worker 返回后，WorkerProc 继续下面的 init_device；不会重新执行 init_worker。','resume']]);
 multi(groups,'ep>environment-resume','上游建组完成，ensure_model_parallel_initialized 返回 Ascend worker 的分布式初始化函数。',[
  [0,'上游请求的调用栈位置','ensure_model_parallel_initialized 从此前的调用处返回。','resume'],
  [1,'返回后继续平台建组','随后执行 init_ascend_model_parallel，建立独立的 MC2 等平台组。','resume']]);
 multi(groups,'checks>environment-resume','已有模型并行组时仅检查尺寸；检查通过后正常返回分布式初始化函数。',[
  [0,'已有组分支的尺寸检查','这些 assert 检查 TP/PP/PCP/DCP；通过后 ensure 函数结束。','implementation'],
  [1,'返回后的接续位置','worker 随后执行 Ascend 平台组初始化；不是 assert 调用了该函数。','resume']]);
 multi(factory,'ep>npu-init','分布式建组返回 _init_device，再返回 init_device；后者继续创建 workspace 和 model runner。',[
  [2,'Ascend 分布式初始化的末段','上游 EP 和平台组初始化完成后，该函数正常结束。','resume'],
  [0,'设备初始化返回的位置','self._init_device() 是已有调用；返回结果赋给 self.device。','resume'],
  [1,'init_device 中接续执行的位置','随后调用 _init_workspace_and_model_runner；下一节点将展示这个调用点。','resume']]);
 multi(factory,'npu-runner>proc','runner 构造与设备初始化逐层返回 WorkerProc，启动器再发起模型加载。',[
  [0,'runner 创建的调用栈位置','构造结果保存在 model_runner，随后返回 workspace/init_device/包装层。','resume'],
  [1,'启动器返回后的下一项工作','WorkerProc 已完成 init_device，接着调用 self.worker.load_model()。','resume']]);
 multi(factory,'proc>wrapper-forward','WorkerProc 对包装对象访问 load_model；包装层用 __getattr__ 转发到真实 worker。',[
  [0,'load_model 的访问与调用位置','这里的 self.worker 是包装对象；访问没有直接定义的方法会触发属性转发。'],
  [1,'包装层的属性转发机制','__getattr__ 从包装对象内部的真实 worker 取得同名属性；随后调用该绑定方法。','resolution']]);
 set(factory,'upstream-load>loader-load','先选择 DefaultModelLoader，再调用它从 BaseModelLoader 继承的 load_model。',(s,p)=>{
  const n=p.nodes.find(n=>n.id==='upstream-load');return [
   step(n.sources[0],'取得加载器的位置','get_model_loader 根据 load_format 获取加载器。'),
   step(n.sources[1],'默认加载器的名称映射','本路径 auto/safetensors 选择 DefaultModelLoader。','resolution'),
   step(s[1],'继承关系','DefaultModelLoader 继承 BaseModelLoader；本图下一节点是继承来的 load_model 定义。','resolution'),
   step(s[0],'调用继承方法的位置','未复用已有 model 时执行 model_loader.load_model(...)，进入 BaseModelLoader.load_model。')];
 });
 multi(factory,'initialize>model','initialize_model 解析模型架构得到 model_class，再调用该类的构造函数。',[
  [1,'模型架构的注册对应关系','本示例的 DeepseekV2ForCausalLM 对应 deepseek_v2 模块中的同名类；这是预先存在的架构映射。','prior'],
  [0,'模型类实例化的位置','model_class 解析为当前模型类，model_class(...) 创建对象并进入其 __init__。']]);
 multi(factory,'moe>ascend-factory','模型调用 FusedMoEFactory 名称；该名称已在启动时绑定到 Ascend 包装。',[
  [0,'模型中的工厂调用位置','self.experts = FusedMoEFactory(...) 是当前 MoE 构造的实际调用点。'],
  [1,'预先完成的名称替换','启动导入补丁时已替换工厂绑定；此处不再次执行补丁。','prior']]);
 multi(factory,'ascend-factory>factory','Ascend 包装调用预先保存的原始上游工厂别名，进入 FusedMoEFactory。',[
  [0,'原始工厂别名的调用位置','runner = _original_FusedMoE(...) 实际进入下一节点的上游工厂。'],
  [1,'别名保存的是谁','补丁替换前保存原始 FusedMoEFactory；这是此前完成的绑定。','prior']]);
 multi(factory,'model>model-adapter','主干实例化会执行已被 Ascend 替换的 __init__ 包装函数。',[
  [0,'主干创建的位置','self.model_cls 指向 DeepseekV2Model；调用它创建主干对象。'],
  [1,'预先完成的构造函数替换','DeepseekV2Model.__init__ 已绑定到 Ascend 包装，所以先进入包装。','prior']]);
 multi(factory,'model-adapter>backbone','Ascend 包装先调用保存的原始主干构造，进入上游 DeepseekV2Model.__init__。',[
  [0,'原始构造别名的调用位置','_original_deepseek_v2_model_init(self, ...) 进入下一节点的上游构造。'],
  [1,'原始构造别名的来源','替换前保存 DeepseekV2Model.__init__；这段绑定不在当前调用时重新执行。','prior']]);
 set(placement,'config>resume','MoE 配置创建后返回 make_parallel_config，再返回工厂，继续创建映射管理器。',(s)=>[
  step(at(s[0],'ep_size = tp_size',22),'返回本层 MoE 并行配置','启用 EP 时设置 ep_size / ep_rank，并返回专家内部 TP=1 的配置对象。','implementation'),
  step(s[1],'中间函数返回配置','make_parallel_config 将配置返回给原调用者 FusedMoEFactory。','resume'),
  step(s[2],'工厂接收返回结果的位置','赋值完成后，工厂才会继续后面的 ExpertMapManager 构造。','resume')]);
 multi(setup,'map>factory','专家映射在 manager 构造中计算完毕，再沿构造调用栈返回工厂。',[
  [0,'manager 内部映射计算的位置','self._calculate_expert_maps() 完成后，继续并结束 manager 构造。','resume'],
  [1,'manager 构造返回工厂的位置','expert_map_manager = ExpertMapManager(...) 接收已带有本地映射的管理器。','resume']]);
 set(setup,'factory>ascend-experts','工厂选择 RoutedExperts 类并创建对象；PluggableLayer.__new__ 依据已注册类替换为 AscendRoutedExperts。',(s)=>[
  step(at(s[0],'elif routed_experts_cls is None:',5),'选择默认专家类','当前普通路径未显式指定专家类时，工厂使用 RoutedExperts。','implementation'),
  step(s[0],'专家对象实例化的位置','routed_experts_cls(...) 传入配置与 expert_map_manager，触发类的创建机制。'),
  step(s.at(-1),'创建时查询 OOT 注册表','PluggableLayer.__new__ 根据类名查询 op_registry_oot，选中 Ascend 类后创建该实例，进入其 __init__。','resolution'),
  step(s[1],'对应 Ascend 类的注册数据','RoutedExperts → AscendRoutedExperts 在启动注册阶段已经建立；此处不再次调用 NPUWorker 或注册函数。','prior')]);
 multi(setup,'upstream-experts>parameters','父类先把加载回调放入权重创建参数，再由量化方法分配本地参数存储。',[
  [0,'准备参数加载回调','将当前对象的 self.weight_loader 作为权重创建元数据；checkpoint 读取发生在之后。','implementation'],
  [1,'参数分配的调用位置','self.quant_method.create_weights(...) 按本地专家数分配存储并使用这些元数据；本图到参数准备完成为止。']]);
 multi(setup,'parameters>resume','参数分配完成后，专家对象构造返回工厂；工厂继续创建 Runner。',[
  [0,'参数分配返回的调用位置','create_weights 完成后，RoutedExperts / AscendRoutedExperts 构造继续并返回。','resume'],
  [1,'工厂接收专家对象的位置','routed_experts_cls(...) 返回已经准备好参数存储的对象。','resume'],
  [2,'工厂返回后继续的位置','随后执行 runner_cls(...)；不是专家对象直接调用 Runner 构造。','resume']]);
 set(setup,'resume>ascend-runner','工厂使用默认 MoERunner 创建对象；创建机制依据 OOT 注册表选中 AscendMoERunner。',(s)=>[
  step(at(s[0],'if runner_cls is None:',9),'选择默认 Runner 并实例化','默认 runner_cls = MoERunner，随后 runner_cls(...) 传入 routed_experts 与 Router。'),
  step(s.at(-1),'创建时解析 OOT 类','PluggableLayer.__new__ 通过 MoERunner 类名取到注册的 AscendMoERunner，然后进入该类构造。','resolution'),
  step(s[1],'预先完成的 Runner 对应关系','MoERunner → AscendMoERunner 已在启动时注册；这里仅查表，不回到 worker 重新注册。','prior')]);
 multi(setup,'upstream-runner>runner-resume','上游父类初始化完成后，控制权回到 AscendMoERunner.__init__。',[
  [0,'父类调用的返回位置','super().__init__(...) 返回到原来的 Ascend 构造函数。','resume'],
  [1,'返回后的下一项工作','该 Ascend 构造函数随后执行 setup_moe_comm_method；不是上游父类直接发起这个调用。','resume']]);
 multi(weights,'setup>returned','通信注册、Runner 和各层模型构造逐层返回；loader 随后开始写入 checkpoint。',[
  [0,'Runner 内通信注册完成的位置','setup_moe_comm_method 返回后，Runner 构造继续结束。','resume'],
  [1,'上游工厂返回 Runner','工厂返回已组装的 Runner。','resume'],
  [2,'Ascend 工厂包装返回','Ascend 包装完成后续适配，再把 Runner 返回模型构造方。','resume'],
  [3,'模型构造返回 loader 的位置','create_model 经过模型/层构造返回，loader 得到模型对象。','resume'],
  [4,'模型构造之后的加载调用','接着 self.load_weights(model, model_config)，才进入 checkpoint 加载阶段。','resume']]);
 multi(weights,'returned>default','调用实际 DefaultModelLoader 对象的 load_weights 覆盖方法。',[
  [0,'加载调用位置','BaseModelLoader.load_model 调用 self.load_weights；self 是前面选出的 DefaultModelLoader 对象。'],
  [1,'覆盖方法的定位','DefaultModelLoader 定义了 load_weights，所以运行时进入这个方法。','resolution']]);
 multi(weights,'default>causal','默认加载器把 checkpoint 迭代器交给当前模型对象的 load_weights。',[
  [0,'调用模型加载接口的位置','model.load_weights(...) 接收 checkpoint 权重迭代器。'],
  [1,'模型加载方法的定位','本示例 model 是 DeepseekV2ForCausalLM，所以进入其 load_weights。','resolution']]);
 set(weights,'module>model','AutoWeightsLoader 按子模块前缀递归；到 model 主干时，委托该子模块自定义的 load_weights。',(s,p)=>[
  step(p.nodes.find(n=>n.id==='module').sources[1],'按 checkpoint 前缀走到子模块','child_prefix 命中 model 子模块后，递归调用 _load_module。','implementation'),
  step(s[0],'取得并调用子模块的加载方法','对子模块取 getattr(module, "load_weights")，可调用时执行 module_load_weights(weights)。','resolution'),
  step(s[1],'目标方法定位','当前子模块是 DeepseekV2Model，因此进入其 load_weights。','resolution')]);
 multi(weights,'model>weight-loader','模型找到目标参数后，取出参数绑定的 weight_loader，再以 expert_id / shard_id 调用。',[
  [0,'取出并调用参数回调的位置','weight_loader = param.weight_loader；success = weight_loader(...) 将全局 expert_id 和 w1/w2/w3 shard 传入。'],
  [1,'回调来自何处','参数分配阶段已将 RoutedExperts.weight_loader 交给 create_weights；这里使用已经绑定的回调，不重新分配参数。','prior']]);
 set(weights,'manager-map>local?','管理器返回 local ID，经包装方法返回 weight_loader，再判断它是否为 -1。',(s,p)=>[
  step(p.nodes.find(n=>n.id==='manager-map').sources[0],'管理器读取并返回本地编号','有 expert_map 时返回映射值；本例 E5 返回 1，非本地专家返回 -1。','implementation'),
  step(s[0],'中间包装方法的返回','该方法直接返回 manager.map_global_to_local 的结果。','resume'),
  step(s[1],'接收 local ID 并判断','weight_loader 将结果赋给 expert_id，然后执行本地性判断。','resume')]);
 multi(weights,'local?>write','普通逐专家权重的 local ID 有效时，选中本地参数槽，再按权重类型与 shard 进入写入逻辑。',[
  [0,'通过非本地过滤','本路径 expert_id != -1，因而不从这里提前返回。','branch'],
  [1,'选择本地参数槽','本例逐专家 tensor 使用 param.data[expert_id]；E5 对应 param.data[1]。','implementation'],
  [2,'普通模型权重的写入分派','weight 名称分支调用 _load_model_weight_or_group_weight_scale；后续 w1/w2/w3 分支见终点。']]);

 // Pin the highlighted line to the actual outgoing operation, not its def.
 set(startup,'adapt>binding',path(startup).edges.find(e=>e.from==='adapt')._reading.summary,(sources)=>[
  step(at(sources[0],'from vllm_ascend.patch import worker',3),'导入 worker 补丁包','普通 worker 分支在这里执行导入。','implementation'),
  step(sources[1],'包内导入工厂补丁','worker 包接着导入 patch.worker.patch_fused_moe。','implementation'),
  step(sources[2],'复用平台工厂补丁','worker 补丁导入 platform.patch_fused_moe。','implementation'),
  step(sources[3],'替换工厂名称绑定','导入执行时在这里替换名称绑定，后续模型调用才使用新绑定。','binding')]);
 set(groups,'ready?>checks','模型并行组已存在时，不再创建，进入尺寸校验分支。',(sources,p)=>[
  step(p.nodes.find(n=>n.id==='ready?').definition,'判断组是否已存在','model_parallel_is_initialized() 为真，跳过 if not 分支中的创建调用。','branch'),
  step(sources[0],'已有组的校验位置','继续执行后面的尺寸 assert 检查。','implementation')]);
 path(groups).edges.find(e=>e.from==='members'&&e.to==='make-group').kind='call';
 set(groups,'make-group>ep','辅助函数创建并返回 GroupCoordinator，调用方将返回对象保存到 _EP。',(sources,p)=>[
  step(at(p.nodes.find(n=>n.id==='make-group').definition,'return GroupCoordinator(',14),'辅助函数构造并返回通信组','这个 return 的对象返回已有调用者 initialize_model_parallel。','implementation'),
  step(sources[0],'调用方保存返回值的位置','_EP = init_model_parallel_group(...) 在辅助函数返回后完成赋值。','resume')]);
 path(groups).edges.find(e=>e.from==='make-group'&&e.to==='ep').kind='return';
 set(factory,'wrapper-forward>worker-load','包装层从真实 worker 上取出绑定方法，原来的 load_model 调用因而进入 NPUWorker。',(sources)=>[
  step(at(sources[0],'return getattr(self.worker, attr)',3),'属性转发的实际返回位置','attr 为 load_model；这里返回真实 NPUWorker 的同名绑定方法，随后原调用执行它。','resolution')]);
 set(factory,'backbone>layers','主干构造通过 make_layers 创建本 PP stage 的本地层，并传入层构造 lambda。',(sources)=>[
  step(at(sources[0],'self.start_layer, self.end_layer, self.layers = make_layers(',7),'创建本地层列表的调用位置','此处调用 make_layers，并把下一步将执行的 lambda 作为 layer_fn 传入。')]);
 set(factory,'layers>decoder','make_layers 调用收到的 layer_fn；模型传入的 lambda 随即创建 DeepseekV2DecoderLayer。',(sources,p)=>[
  step(at(sources[0],'layer_fn(prefix=f"{prefix}.{idx}")',4),'执行层构造回调的位置','只遍历当前 PP stage 的 start_layer 到 end_layer，并执行 layer_fn。','callsite'),
  step(p.nodes.find(n=>n.id==='backbone').sources[0],'layer_fn 对应的 lambda','调用这个 lambda 时执行 DeepseekV2DecoderLayer(...)，进入下一节点的构造函数。','resolution')]);
 set(factory,'model-adapter>backbone','Ascend 构造包装调用保存的原始构造函数。',(sources)=>[
  step(at(sources[0],'_original_deepseek_v2_model_init(self, *args, **kwargs)',3),'调用原始构造的位置','这里实际调用保存的函数对象，进入上游 DeepseekV2Model.__init__。'),
  step(sources[1],'原始函数的预先保存位置','这是包装替换前完成的别名绑定。','prior')]);
 set(placement,'determine>map','线性分配逻辑填充 expert_map，再返回本地专家数与映射。',(sources,p)=>[
  step(sources[0],'填充线性归属区间','当前 rank 的连续专家区间填入本地槽位，其余保持 -1。','implementation'),
  step(at(p.nodes.find(n=>n.id==='determine').definition,'return (local_num_experts, expert_map, expert_mask)',3),'返回计算结果','返回 local_num_experts、expert_map 与可选 expert_mask。','result')]);
 set(weights,'causal>auto','模型加载方法创建 AutoWeightsLoader，随后调用其 load_weights。',(sources)=>[
  step(at(sources[0],'return loader.load_weights(weights)',3),'委托 AutoWeightsLoader 的调用位置','前一行创建 loader，这一行调用其 load_weights，并把结果返回给调用者。')]);
 set(weights,'mapping>manager-map','当前包装方法直接调用映射管理器并返回其结果。',(sources)=>[
  step(at(sources[0],'return self.expert_map_manager.map_global_to_local(expert_id)',3),'调用管理器的位置','将 global expert ID 交给 manager.map_global_to_local；下一节点读取 expert_map。')]);

 // Keep the registration→groups scene's predicate, branches and return sites
 // separate. A completed-state box adds no second execution of MC2 creation.
 const before0=r=>({...r,before:0});
 const gp=path(groups),ready=gp.nodes.find(n=>n.id==='ready?');
 const predicate=f('vllm','vllm/distributed/parallel_state.py','model_parallel_is_initialized',3);
 ready.definition=predicate;ready.sources=[before0(predicate)];
 ready.inspection={steps:[{sourceIndex:0,title:'是否已初始化',note:'读取 _TP 和 _PP 是否已存在。',role:'implementation'}]};
 set(groups,'ensure>ready?','在这里调用初始化状态判断。',(sources)=>[
  step({...sources[0],before:5,lines:1},'判断调用位置','调用 model_parallel_is_initialized 决定后续分支。')]);
 set(groups,'ready?>checks','已初始化：进入已有组的尺寸校验。',(sources)=>[
  step(before0({...sources[0],lines:24}),'已有组分支','后续校验节点展示这些 assert。','branch')]);
 set(groups,'ready?>initialize','未初始化：调用模型并行组创建函数。',(sources)=>[
  step(before0({...sources[0],lines:7}),'新建组分支','该调用进入下一节点 initialize_model_parallel。','branch')]);
 set(groups,'environment>ensure','请求上游建立或检查模型并行组。',(sources)=>[
  step({...sources[0],before:1,lines:6},'请求模型并行组','此片段只包含 ensure 调用，不提前展示后面的平台建组。')]);
 set(groups,'ep>environment-resume','上游建组完成，沿调用栈返回 worker。',()=>[
  step({...ref('vllm','vllm/distributed/parallel_state.py','ensure_model_parallel_initialized','        return',1),before:7},'建组后的返回位置','initialize_model_parallel 返回后，ensure 在这里结束。','resume')]);
 set(groups,'checks>environment-resume','校验通过后，ensure 函数正常结束并返回 worker。',(sources)=>[
  step(before0({...sources[0],lines:24}),'已有组的尺寸校验','assert 全部通过后，函数正常结束。','implementation')]);
 set(groups,'environment-resume>ascend-groups','返回 worker 后，由这里调用 Ascend 平台建组。',(sources)=>[
  step({...sources[0],before:0,lines:3},'平台建组调用位置','init_ascend_model_parallel 的调用只在此节点展示。')]);
 // Remove the same forward-looking overlap at the earlier startup return.
 set(groups,'registered>proc','worker 构造与 init_worker 逐层返回启动器。',(sources)=>[
  step({...sources[1],before:2,lines:3},'worker 构造返回','真实 worker 实例保存到包装对象。','resume'),
  step(before0({...sources[0],lines:2}),'init_worker 返回','启动器从既有 init_worker 调用位置继续。','resume')]);
 set(groups,'make-group>ep','辅助函数返回创建好的通信组。',(sources)=>[
  step(before0(ref('vllm','vllm/distributed/parallel_state.py','init_model_parallel_group','return GroupCoordinator(',11)),'返回通信组','调用方此前的 _EP 赋值接收这个结果。','implementation')]);
 // Keep enough original context to read the caller, with the outgoing line highlighted.
 const callerWindows={
  'proc>wrapper-device':{before:6,lines:1},
  'wrapper-device>npu-init':{before:4,lines:1},
  'npu-init>device':{before:4,lines:1},
  'device>environment':{before:1,lines:7}
 };
 for(const [key,window] of Object.entries(callerWindows)){
  const e=gp.edges.find(e=>e.from+'>'+e.to===key);e._reading={summary:e._reading?.summary||'执行此处调用，进入下一节点。',steps:[step({...e.sources[0],...window},'调用位置','调用行高亮，保留其所在函数的必要上下文。')]};
 }
 const ag=gp.nodes.find(n=>n.id==='ascend-groups');
 ag.sources=[before0(ref('ascend','vllm_ascend/distributed/parallel_state.py','init_ascend_model_parallel','# EP like group ranks',13))];
 ag.purpose='按本阶段 DP×PCP×TP 成员创建并保存独立的 MC2 专用组。';
 ag.terminal={description:'平台建组完成。',steps:[{sourceIndex:0,title:'创建并保存 MC2 组',note:'创建动作和 _MC2 保存结果位于同一次赋值。',role:'result'}]};
 // The endpoint has no next edge in this graph. Explain its local result only.
 const oot=path(startup).nodes.find(n=>n.id==='oot'),ootRef=oot.definition;
 oot.sources=[{...at(ootRef,'elif isinstance(_decorated_op_cls, type):',5),before:0},{...at(ootRef,'        def decorator(op_cls):',6),before:0}];
 oot.terminal={description:'本段在接口登记完成处结束。以下两处代码说明传入类对象时的分支，以及内部 decorator 写入注册表的过程。',steps:[
  {sourceIndex:0,title:'类参数分支：调用内部 decorator',note:'Ascend 传入的是类对象，因此进入 isinstance(..., type) 分支，立即调用 decorator(_decorated_op_cls)。',role:'implementation'},
  {sourceIndex:1,title:'内部 decorator：写入注册表',note:'以 name 为键把类对象写入 op_registry_oot，然后返回类；此时没有创建 Runner 或专家实例。',role:'result'}]};
 const write=path(weights).nodes.find(n=>n.id==='write');write.sources[2]=at(write.sources[2],'if shard_id == "w2":',24);
 write.terminal={description:'本段在本地权重写入处结束。w1/w3 与 w2 是不同分支，以下不是依次执行两次拷贝。',steps:[
  {sourceIndex:0,title:'已选择的本地槽位',note:'当前普通逐专家 tensor 使用 local expert ID 选择参数槽；本例是槽位 1。',role:'result'},
  {sourceIndex:1,title:'调用权重写入分派',note:'普通模型 weight 分支调用 _load_model_weight_or_group_weight_scale。',role:'callsite'},
  {sourceIndex:2,title:'按 shard 选择写入方法',note:'w2 使用 _load_w2；w1/w3 使用 _load_w13。它们是互斥分支。',role:'branch'},
  {sourceIndex:3,title:'w1/w3 分支的最终拷贝',note:'该分支把相应权重切片写入 expert_data。',role:'result'},
  {sourceIndex:4,title:'w2 分支的最终拷贝',note:'另一条分支把相应权重切片写入 expert_data。',role:'result'}]};
 for(const p of paths){
  for(const e of p.edges){
   const current=p.nodes.find(n=>n.id===e.from),next=p.nodes.find(n=>n.id===e.to),name=next.title||next.definition.symbol;
   let reading=e._reading;
   if(!reading){
    if(e.sources.length!==1)throw Error('Unexplained multi-source edge '+p.id+':'+e.from+'>'+e.to);
    const summary=e.description||(e.kind==='return'?'沿已有调用栈返回到“'+name+'”；以下标明返回后的接续位置。':e.kind==='conditional'?'按“'+e.label+'”分支进入“'+name+'”。':e.kind==='flow'?'在同一段实现中推进到“'+name+'”，以下标明对应关键代码。':e.kind==='inheritance'?'当前方法通过 super 调用上游父类实现，进入“'+name+'”。':'从“'+(current.title||current.definition.symbol)+'”进入“'+name+'”：'+e.label+'。');
    reading={summary,steps:[step(e.sources[0],e.kind==='call'?'当前调用位置':e.kind==='return'?'返回后的接续位置':'此连线的关键位置',summary,roles[e.kind]||'implementation')]};
   }
   e.sources=reading.steps.map(s=>s.source);e.reading={summary:reading.summary,steps:reading.steps.map(({source,...s},i)=>({...s,sourceIndex:i}))};delete e._reading;
  }
  for(const n of p.nodes.filter(n=>!p.edges.some(e=>e.from===n.id))){if(!n.terminal)n.terminal={description:'本段到此节点结束；以下代码说明当前结果或入口位置，后续工作请回到主图的下一段阅读。',steps:[{sourceIndex:0,title:'本段终点的源码位置',note:n.purpose,role:'result'}]};}
 }
 // Only terse notes for resolution/return bridges; direct calls show code alone.
 const hints={
  'startup-registration':{'wrapper>ctor':'worker_class 解析为 NPUWorker；调用类即进入 __init__。','adapt>binding':'沿 import 执行补丁，替换工厂绑定。','binding>resume':'导入结束，返回原构造函数继续执行。'},
  'registration-groups':{'registered>proc':'构造与 init_worker 逐层返回启动器。','ep>environment-resume':'建组完成，沿栈返回 worker。','checks>environment-resume':'校验通过，函数正常结束并返回。'},
  'groups-factory':{'ep>npu-init':'建组沿栈返回 init_device，再创建 model runner。','npu-runner>proc':'设备初始化返回启动器，再执行 load_model。','proc>wrapper-forward':'包装层通过 __getattr__ 转发 load_model。','upstream-load>loader-load':'DefaultModelLoader 继承这里的 load_model。','initialize>model':'model_class 由模型架构解析得到。','layers>decoder':'layer_fn 对应模型传入的层构造 lambda。','moe>ascend-factory':'FusedMoEFactory 名称已绑定到 Ascend 包装。','ascend-factory>factory':'_original_FusedMoE 保存的是原始上游工厂。','model>model-adapter':'主干 __init__ 已绑定到 Ascend 包装。','model-adapter>backbone':'别名保存原始构造，包装函数在此调用它。'},
  'factory-placement':{'config>resume':'配置逐层返回工厂，再继续创建映射管理器。'},
  'placement-setup':{'map>factory':'映射计算随 manager 构造返回工厂。','factory>ascend-experts':'实例化时按 OOT 注册表选择 Ascend 专家类。','parameters>resume':'专家构造返回工厂，再由工厂创建 Runner。','resume>ascend-runner':'实例化时按 OOT 注册表选择 Ascend Runner。','upstream-runner>runner-resume':'super 返回 Ascend 构造，再继续注册通信实例。'},
  'setup-weights':{'setup>returned':'沿模型构造栈返回 loader，随后加载 checkpoint。','returned>default':'self 是 DefaultModelLoader，进入其覆盖方法。','module>model':'按 model 前缀递归后，委托子模块的 load_weights。','model>weight-loader':'使用参数创建时已绑定的 weight_loader 回调。','manager-map>local?':'local ID 逐层返回，再判断是否为 −1。'}
 };
 for(const p of paths)for(const e of p.edges){const hint=hints[p.id]?.[e.from+'>'+e.to];if(hint)e.reading.hint=hint;}

 applyLaterReadingRules(paths);
}

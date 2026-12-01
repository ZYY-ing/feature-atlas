# 添加特性

页面与分析工具独立实现，交互布局参考 Model Atlas；未复制其源码。首版使用无运行时依赖的 ES Modules，静态部署，无需 Python/NPU 环境即可浏览。

1. 在 `features/<id>/` 提供 manifest、nodes、scenes；可参考 `features/ep/spec.mjs`。节点使用稳定 id；每条边包含来源、目的和关系类型说明。
2. 固定每个来源仓库的完整 commit SHA。节点证据包含 repo、sha、file、symbol、start、end、code、hash、url；不得将 main 链接作为固定证据。
3. 将生成的数据写为 `generated/atlas.json`，添加 `features/registry.json` 项。页面根据 `?feature=<id>` 选择特性数据，不依赖 EP 的 Python 类名。
4. 框架为 `id/name/desc/rows/ids/edges`，通过 `parent` 定义层级，`drills` 指定节点展开目标。总图 `modules` 提供大模块的标题、说明与目标 view。`navLabel` 为顶部短索引。`rows` 控制布局，不能用排版位置代替调用证据。可选 `variants` 定义后端阅读分支，提供 `label/rows/ids/edges`。
5. 执行 `npm test`、`npm run build`，再检查桌面与窄屏节点/代码面板。更换版本必须重新提取行号和片段，不能只替换 SHA。

## 证据生成与核验边界

EP 数据由 `tools/generate.mjs` 从固定源码缓存提取。`npm run sources` 自动从完整 SHA 下载公开文件并对照 `features/ep/sources.lock.json` 校验全文哈希，默认缓存 `.cache/sources/`；`npm run generate` 重新生成图谱和完整源码文件。也可运行 `node tools/generate.mjs /path/to/cache`，缓存文件名以仓库键开头，用双下划线替换路径分隔符。工具不会执行下载的源码，也不需要 GitHub 凭据。

本版是**人工维护流程与特殊分发关系 + 自动提取片段/行号/哈希**。`call-path.mjs` 声明已核对的调用者、目标、调用点、条件和注册证据；生成器拒绝缺失或含糊锚点，测试从完整源码复核所有片段。尚无全 Python AST/运行时分发分析器，不把锚点匹配当作动态调用语义的自动证明；未做 NPU 运行验证。

文件分工：`app/main.js` 负责场景/节点/关系阅读，`app/style.css` 负责交互布局；`features/ep/spec.mjs` 定义节点及源码锚点，`views.mjs` 定义层级与布局，`learning.mjs` 定义节点/框架讲解。`tools/` 负责提取与构建。

每份讲解包含 `why/steps/formula/example/read/trap`：目的、执行步骤、公式或契约、小例子、源码阅读顺序、理解边界。不要只给一句简介。节点 `sources` 支持多个证据片段；锚点有重名时必须用 `within` 限定所属类，或显式声明 occurrence，生成器拒绝含糊匹配。新增特性应提供自己的数据与核查资料，不把领域规则写进画布逻辑。

新增 `lesson.io.input/output = {meaning, sample}`，原理页统一渲染数据含义与样例；场景、后端及场景内节点覆盖也必须提供。`contracts.mjs` 维护 EP 样例，`unified-examples.mjs` 维护图表；不在通用页面写入 EP 专家数或 rank 规则。

调用路径采用 `callPaths[].groups[].edges[]`。每条边含 `from/to/site/support/description/kind`；`kind` 区分 call、dispatch、conditional、return、continuation、inheritance、construct、callback、registration。`site` 是调用点；`support` 是继承/注册等补充证据。阶段先后不能标成 call；工厂内部不同构造动作不能伪装为对象之间互相调用。

上述 `callPaths` 为证据目录，不直接渲染到模块页。`logic-graphs.mjs` 组织 `transitionPaths` 的有向图：`nodes` 保存 id、逻辑 row、定义、职责、源码及 type（function/decision/operation/binding/state/boundary）；`slot` 指定同一仓库内的分支列。`edges` 明确 from/to、kind、label 和调用点 sources，不再由列表相邻位置推断调用。通用渲染器按定义所属仓库放入左右大框，自动测量节点位置画连线，展开源码后重排；每张图提供收起全部源码。普通 call 边检查目标调用名称，动态分发、继承与注册仍需人工核对补充证据。flow 是函数内部推进，不能冒充相邻函数直接调用；return 说明沿栈返回。

场景的 `connectors = [{path,from,to,caption}]` 在模块连线上生成圆点，省略 from 表示模块前的入口；当前部署框架覆盖启动入口及全部五条相邻模块连线。批次框架的首圆点通过 `boundary.from = weights` 接续另一个场景，其他圆点连接上下文、类型选择与逐层实例查询。跨进程图可用 `entries` 声明多个真实入口，消息传递用 dispatch 边汇合，不能把等待收件画成调用发送者。新增特性复用同一协议，UI 不硬编码 EP 函数名。每个 transitionPath 的 boundary 声明 from/to 与 input/output；测试检查边界及从入口的可达性。顶部笔记管理窗口只挂载一次，导入后刷新所有已渲染源码窗口。

控制图的阅读范围：只画当前特性的关键主路径与相关条件，不把源码中所有通用判断都搬入图。省略的分支应写入 scope，必要的跨函数桥接仍要保留。别名调用可声明 `callName`，并附保存原始绑定的源码证据；测试校验别名调用点，不能把别名当成另一个函数。

`sourceFiles` 索引到按完整 SHA 提取的全文 JSON，源码阅读器按需加载。`app/source-reader.js` 和 `notes-store.js` 不依赖 EP 类名；新特性使用相同源码/笔记协议即可复用。个人笔记不写入构建产物，源码版本不匹配的导入会被拒绝。

更新源码版本：先修改固定 SHA 和特性锚点，从官方仓库取得该 SHA 的源码，人工核实分支和调用关系后运行 `node tools/generate.mjs /verified/cache --write-source-lock` 更新全文锁文件，再执行 `npm run reproduce`。此显式选项用于维护者核对后的升级，不应在 CI 中自动重写锁文件掩盖差异。

## 版本组合

EP 当前 vLLM 与 Ascend SHA 为研究快照，不是已验证的依赖安装组合。真实部署请使用 Ascend 发行版要求的 vLLM/CANN/PyTorch 版本。含 NPU 实测的轨迹证据可后续添加，不能用单次轨迹声称覆盖所有分支。

## 调用链中的源码阅读约定

节点的“查看源码”按 outgoing edges 分组，逐项说明如何到下一节点；不再直接输出 node.sources 的补充证据集合。`edge-reading.mjs` 人工核对每条边的 `reading.summary` 和 `steps[{sourceIndex,title,note,role}]`，sourceIndex 指向该边 sources。调用点、解析、条件、内部步骤、返回接续分别标明；多个关键位置按阅读顺序列出。role=prior 的既有配置/绑定在独立补充折叠内展示，明确不在当前节点重新执行。没有出边的节点提供 terminal.description/steps，只解释本段结果，不附加早先调用点或未来解析代码。源码行仍从固定 SHA 自动提取，个人行笔记与原始文件版本绑定。

源码引用可设 `before: 0` 去掉默认两行前置上下文，便于精确展示某个分支；仍使用原始文件内容和绝对行号，不改写 Python 源码。

展示保持简洁：直调只显示调用点代码；多项关键代码使用短标题；仅动态解析、绑定或返回等桥接保留一句 hint。详细 reading.summary / step.note 用于数据审查，不默认堆到源码窗口。

判断节点可提供 inspection.steps，引用该节点 sources，集中展示谓词实现；出边仅说明分支关系，分支操作留给后面的节点。状态与创建动作若指向同一次赋值，应合并，避免两个源码窗口重复同一操作。

后续节点遵循同一取舍：返回位置不提前复制下一节点的调用；判断只展示条件，分支节点各自展示操作；同一动作的结果状态不单独重复代码。多处共用的实现可在 reading.steps 中设 display="link"，保留固定文件/行号索引，实际代码在首次出现处展示。later-reading.mjs 维护后四段的逐项取舍，测试检查关键操作仅展示一次。必要上下文按调用点人工选取，不统一裁成单行。

## 前向与后端扩展

`trace-kit.mjs` 生成同一 node/edge/source 协议；`forward-paths.mjs`、`routing-paths.mjs`、`communication-paths.mjs` 维护职责边界与固定调用依据。通信场景把 connectors 放在各 variant 内；恢复深链时同时解析其所属场景和后端。跨场景 boundary 可声明 fromView/toView，避免复用模块 ID 时跳入错误框架。非相邻模块的旁路可用 side:left 把圆点放在侧面，其完整说明由标题/可访问标签提供。

新增图必须检查每条主图边有对应圆点、调用图从入口可达、源码窗口不复制前后节点的主体，并区分调用、继承、动态分发、条件与返回。实例分发可共用一个 inspection 源码窗口，再画多个实现分支；不要杜撰一个源码中不存在的 if 来模拟虚方法分发。设备算子处标明 Python 阅读边界。共享与融合、EPLB 采样资格、SP 布局都需明确条件，不能作为必经串行步骤。

### 生命周期与子流程

顶层场景按生命周期分组；通过 parent / drills 展开同一次调用的内部，不把子图再当一个串行阶段。批次总图只展示 Context 生效、模型调用和 Context 恢复；层内执行入口归所属子图。attachments 用简短标签标注可选特性的真实接入点，不能伪造普通调用边。legacyPaths / legacyNodes 可迁移旧深链接，不修改源码笔记锚点。主图圆点仍必须由固定 SHA 的真实调用、返回或控制交还位置支撑。

画布调用圆点必须取自 graph-routing.js 返回的路线 anchor，不得另算模块坐标中点。相邻行跨列先绕过本行最高卡片；跨行旁路按指定 side 绕行，保持可选分支圆点与箭头连接。

主题 integration 可用 stages / caption 描述特性与模型前向的接入关系；parallel 表示并列接点，不能把互斥配置画成串行步骤。跨线程事件、跨批次数据反馈用 flow，接口核对用 compatibility（橙虚线），都不能伪装成 call。数据层需记录 actual call-site 与不兼容的双方证据；不更换或修改上游源码来拼出不存在的链路。

通信子图的边界为已到达的 fused_experts → Dispatch / MLP / Combine → FusedExpertsResult；Prepare / Finalize 保留在主干中，通过主干的 backend variants 选择对应调用圆点，不另建框架。返回契约给出父图接收位置的固定源码链接；不将后端完整生命周期误画为 fused_experts 内部。旧 Prepare / Finalize 圆点由路径归属恢复到主干对应后端，旧 Prepare→Dispatch 链接迁移到执行入口→Dispatch，保留源码 SHA / 文件 / 行号与个人笔记锚点。

legacyViews 可把已合并的旧框架 URL 迁移到主干节点，继续使用原始源码锚点。主干 variants 复用同一组模块，只替换 Prepare / Finalize 调用图；关闭 EPLB 的旁路也需进入所选后端的 Finalize。

SP 不再单独成框架。sp-paths.mjs 的 integrateSPPaths 把模型侧条件、Runner 的 DPMetadata 上下文和所选后端的 Prepare / Finalize 条件接入既有圆点；不复制第二条 MoE 执行链。旧 SP URL 通过 legacyViews / legacyPaths 迁移，源码 SHA、文件和原始行号不变。

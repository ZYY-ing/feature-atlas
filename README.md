# Feature Atlas

[在线体验](https://zyy-ing.github.io/feature-atlas/)

面向固定源码版本的特性可视化阅读工具。提供 MRv2 EP 的 9 个分层框架、54 个源码节点。总图点击进入部署、一次批次执行、EPLB 与独立 Offload；SP 条件已合入模型入口、Runner 和通信前后处理；前向继续展开路由主线、Router 和通信分支，Prepare / Finalize 的后端调用直接在主干圆点展开。

## 本地使用

要求 Node.js 22+，无 npm 依赖安装步骤。

```bash
npm run dev
npm test
npm run build
```

开发地址为 `http://127.0.0.1:5173`。构建结果在 `dist/`，可使用 GitHub Pages 或任意静态托管服务。顶部索引与面包屑切换框架；原理页包含每步输入输出及统一样例，模块之间的圆点展开函数调用路径，源码页提供原始行号和逐行笔记；支持通信分支、拖动缩放、可调面板宽度和节点链接。

## 一次 Action 复现

在 Actions 中运行 **Build and deploy Pages**。默认 `publish=false`：自动下载固定 SHA 源码文件，校验全文哈希，重新生成图谱/行号/源码文件，运行测试并构建，上传 `feature-atlas-preview` 产物；不部署。下载解压后可直接打开 `review.html`，或启动静态服务器浏览 `index.html`。确认后可手动设置 `publish=true` 部署；push 到 main 仍会自动部署。

本地等价命令为 `npm run reproduce`（Node 22+、curl、网络访问 GitHub）。无需 Python、PyTorch、CANN 或 NPU。普通离线浏览使用已生成的数据，不需要下载源码。

## 源码与行笔记

部署与加载框架有六个圆点，按真实启动顺序连接：WorkerProc → 接口注册 → EP 建组 → 工厂入口 → 专家归属 → Runner 与通信实例 → checkpoint 加载。每个圆点说明承接的输入与交付的结果，含必要的栈返回和参数加载回调。每张图分为 vLLM / vLLM-Ascend 两个仓库框，只保留 EP 主路径、已有组检查、注册绑定、专家归属与通信管线。encoder-only、elastic、已有 model、Dense 和通用子类适配等旁支不画出，范围说明给出当前前提。保留必要中间调用与固定源码证据，支持展开大图、隐藏函数说明、逐节点源码和一键收起全部源码。模块自己的源码页不重复调用图；此图不是 NPU 运行轨迹。调用图的“查看源码”按下一节点分别展示实际调用位置、解析和返回步骤；已有配置/注册放在独立补充折叠中，本段终点只展示自身结果。

点击代码行号即可添加行注释，保存后在代码行旁显示。支持完整文件/关键片段切换、笔记 JSON 导入导出；切换节点或页面离开时会保存当前草稿。笔记绑定仓库、固定 SHA、文件、源码哈希及原始行，导入时验证版本和代码行。源码保持原样，个人笔记只保存在当前浏览器，不会写回 GitHub或自动跨设备同步。请使用导出备份；`file://` 审阅稿和 HTTP 网站的浏览器存储相互独立。

一次批次执行用五个圆点串联：部署就绪 / 执行 RPC → 准备元数据 → 选择通信类型 → Context 生效 → 模型调用 → 恢复旧 Context。模型模块展开为单层 MoE，再展开路由专家内部、Router 与专家通信。上下文总图不提前执行一遍 RoutedExperts；每层通信实例只在路由入口绑定。单层返回后继续模型层循环，整个模型调用返回后才退出 Context。

MoE 前向、路由主线、Router 与四个通信后端均有模块间调用圆点，包含父框架入口、跨仓模板/覆盖、可选共享与 MRv2 采样分支。分阶段 MLP 用未量化 SwiGLU 展示 GMM hooks；融合后端不重复经过普通 MLP。首页区分 SP 布局接入、EPLB 跨批次反馈及当前快照与 EP/EPLB 互斥的 Offload 替代路径。

Offload 的“复用量化专家执行”对应 `AscendFusedMoEMethod.apply`：前一圆点由包装的 `super().apply` 进入，模块内委派具体量化方案。后一圆点沿返回栈执行包装的 `finally`、恢复原通信实例，再由 RoutedExperts 调用 `MoECommMethod.finalize`；最后的“恢复后完成 MoE 输出”对应此 Finalize。异常会执行清理并向上传播，不继续 Finalize。

顶部“笔记管理”是唯一导入导出入口，覆盖当前特性的全部已索引源码。一次导入后，各模块和调用图中同一代码行共用这份笔记，不必逐模块导入；各源码页不重复管理窗口。它不会给未写过笔记的行自动生成注释；其他源码版本仍需分别匹配。

## 内容范围

数据为人工核验的核心流程及自动提取的代码证据，不是自动生成的全量调用图。未执行 NPU 推理。每个源码节点记录 SHA、文件、符号、原始行号和片段哈希；源码阅读快照不代表安装兼容组合。

EPLB 提交接口已核对：本站仍使用 vLLM `6ed3615` / Ascend `b54afa6`，前者的 `EplbModelState._move_to_workspace` 类方法与插件读取的模块级函数不匹配。Ascend 此版本的[官方验证文件](https://github.com/vllm-project/vllm-ascend/blob/b54afa62e8554caee22715d90ffe6a018d541b42/.github/vllm-main-verified.commit)指定 vLLM `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`，该版本的[模块级提交入口及参数](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/distributed/eplb/eplb_state.py#L1533-L1559)可与补丁对应。这是此接口的静态核对；本站未切换源码，也未做 NPU 联调。模块原理页和相邻圆点均注明此差异。

本次已对照课程与用户提供的 Notebook 修订流程，详见 [MRv2 逐项核查](docs/mrv2-audit.md)。另见 [新增特性与数据约定](docs/adding-features.md)、[源码片段版权说明](THIRD_PARTY_NOTICES.md)。界面交互参考 [Model Atlas](https://xuchi-0808.github.io/model-atlas/#/hunyuan-hy4)，代码独立实现。

布局标记指出 SP 的模型分片、尺寸上下文和 Prepare / Finalize；MRv2 EPLB 在模型前设采样资格、Router 读已提交表、专家后记录，重排与安全提交跨批次进行。Offload 仍是单 worker / EP1 的替代配置。层级与接入点均由特性数据驱动；改变页面分组不改变仓库 / SHA / 文件 / 行号笔记锚点。

单层 MoE 在输入变换后显式进入同一个 AscendMoERunner._forward_impl，再连接始终存在的 routed 和模型可选的 shared。两路图示表示职责及事件依赖；不是把 Token 或 Top-K 专家分成互斥集合。画布线条与调用圆点共用 routeSceneEdge 的路径，旁路和不等高分支也使用同一几何结果。

SP、MRv2 EPLB、Offload 各有源代码圆点和与 MoE 的关系图：布局接入、跨批次反馈、受限配置下的 quant_method 包装三者分别说明。SP 按当前 DeepSeek Decoder 的主输入 RS / residual chunk 修订。EPLB 明确标出两份固定快照的提交挂点差异：上游是 EplbModelState 方法，插件读取模块级函数；橙色接口对照不是已接通的调用，不修改快照来掩盖差异。

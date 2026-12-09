# 原生 decode 图捕获的下一步验证

当前已测为独立 HYPIC worker 的 C4/64 输出三轮吞吐平均 +36.7946%。C16 的 29400、32768 两个 batch token 预算分别只有 9/16、6/16 真实命中，均未通过全请求资格门。30000 预算已通过 C16 全命中与4096条状态收据，固定256输出的单轮纯性能+40.2560%；目标40请求/C16/1024三轮已提交MAIN。完整任务精度未开始。

本文件预先记录后续原生运行配置实验。图模式候选已准备并通过六项 CPU 检查，尚未运行 NPU 图资格门；不能将它计为性能收益，也不能用配置项替代真实 replay 证据。

候选源码目录为 `/home/chicaihong/ascend/hypic-paper-worker-native-graphs-v1-20261209.i5syvyfi`，核心 SHA-256 为 `264e67caa81aa6d89bf60790056fa4d21d7269fe40516b8137f1d5f9f2d2fd8f`。其 NPU 前驱仍为当前 1fea7fde 版本的 C16 全命中门。软件检查使用固定镜像，六项均退出 0；最后一项仅验证 replay 收据契约，明确不是硬件测试。

## 为什么先检查这个运行接口

当前两臂显式使用 enforce-eager。C4 的原生平均 TPOT 约 255–263 ms，候选约 239–256 ms。长输出会增加相同原生 decode 路径在 E2E 中的权重。原生 decode 图可能减少提交开销，这只是待验证假设；已有 CPU wall 插桩不足以归因 AIC/kernel 瓶颈。按 ascend-cannbot-profiler 的配置级路径边界，先测试现成运行能力，不改 CANN、算子或系统服务。

## 已读取的固定源码

工作区根：`/home/chicaihong/ascend/qwen36-runtime.q0sIxomo/exact-image-bundle/rootfs/vllm-workspace`。

- `vllm-ascend/vllm_ascend/worker/model_runner_v1.py` 的 `_model_forward` 在实际 forward context 内调用 `self.model`。真实执行入口在 2320 行，dummy/capture 入口也调用同一方法。3806–3815 行按 native compilation config 包装 ACLGraphWrapper。
- `vllm-ascend/vllm_ascend/compilation/acl_graph.py` SHA-256 `27f3b838f223dec86113649625f65b158969a30ce0265271d6a3ce1403db2491`。138–158 行读取 context 的 cudagraph_runtime_mode 和 batch_descriptor；NONE 直接调用原模型。有已捕获 entry 时，257 行调用 entry.aclgraph.replay()，返回 entry.output。
- `vllm/vllm/config/compilation.py` SHA-256 `301f785491044b4428aec617b8a98161ab7ffc424fc2bfb0f2ab26bed6ee6913`。CompilationMode.NONE 为 0，不使用 torch.compile；FULL_DECODE_ONLY 的 mixed 模式为 NONE、decode 模式为 FULL。
- `vllm/vllm/v1/core/sched/scheduler.py` SHA-256 `9ae1491f57a6294e32416b93ef2ea68107fa0d65c3a4d7f745f1261012f735e9`。721–729 行在新请求的 Mamba 对齐结果为零时停止继续纳入新请求。

## 已准备、待真机验证的接口

1. 新增显式 opt-in 的 native-decode-graphs 开关，默认保留已验证的 eager 路径。仅允许 CompilationMode.NONE + FULL_DECODE_ONLY；继续拒绝推测解码、PP/DP/CP、多模态和异步调度。
2. 两臂采用同一原生配置，移除 enforce-eager；prefill 与混合帧仍走原始 Python model，HYPIC GDN/FA hook 不进图。图尺寸限定为当前最大并发以内的 1、2、4、8、16，禁用额外 SP 变化。
3. 保留当前 wrapper 的 schedule 生命周期。dummy/capture 的 schedule 为 None 时不执行 HYPIC 路径，捕获原生 decode。
4. 实际 FULL 调用前核验固定 native ACLGraphWrapper、已有非空 graph entry 和当前 batch descriptor；调用后核验同一 entry、graph、输出存储。不能把现场 capture 或 eager fallback 记作 replay。
5. 对每个实际 rank 和 native/HYPIC 请求角色留下首个实际 replay 及形状变化的紧凑收据，绑定源码、native graph 源码、PID、物理卡、有效请求数、padding 数和输出存储检查。纯性能路径不逐 token 写日志。
6. 调整 WorkerHYPIC 的 eager-only 准入仅限上述明确模式。所有现有物理槽、页、位置、token 和提交前设备值检查保留。父 runner 的 metadata、缓冲区和原生 graph 参数更新保持原有所有权。
7. 核查 padded 纯 decode 与 active 请求数，尤其 15→16、3→4。资格模式中的 pending 交接需要按实际请求身份验证；不允许放松物理槽门或把 padding 当请求。

## 资格与收益顺序

先完成当前 C16 的全部真实命中门。图模式是另一个源码阶段，必须得到新的 source hash，重新跑短混排与两例 smoke、32K C16 完整写回/尾块/实际 graph decode 交接。随后同源码关闭全量读回，先测 C16 长输出筛选，再跑 40 请求、C16、1024 输出的三轮正式对照。最终任务质量使用同一算法、seam 和已冻结运行身份。

记录冷构建、首次捕获与热窗口；核对 manifest 中的预热口径。原始每轮全部保留，不因首轮较慢而事后删去。每轮都要求完整 SSE、真实四秩命中和等量 APC；图模式还要求两臂实际 replay 证据。

## 当前 C16 预算修复的边界

固定 32K prompt、3072 APC、1536 对齐时，完整首块为 29184 行，尾块为 512 行。保持一条 partial prefill 的条件下，15 条 decode 加首块与尾块为 29711 行。预算 30000 留下不足一个 1536 块的空间，因此下一条新请求在 native scheduler 的零对齐分支等待，避免先把正文切开。第一帧剩余 816 行，也不足以纳入另一条正文。

这是当前冻结工作负载下的配置推导，不是通用跨调度块正文复用。仍需真实 16 请求、40 请求验证。其他提示长度、APC 长度或更大并发可能继续走正确的原生 fallback；不能把它们算作 HYPIC 命中。

## 完整任务与归档的待办

- 当前 GSM8K manifest 是其他 Qwen 工作流的 v012 prompt、2048 cap；历史 HYPIC 是 1024 cap。完整评估前还要核对历史提示、数据子集、scorer 与停止规则，不能只改 cap 就宣称同协议。
- 历史 LongBench-v2 源资产及确切子集仍待定位，不用当前下载的全量数据冒充历史范围。
- 全局一个 capsule 不能支撑不同正文的并发完整任务；需要按 digest 有界保留公共缓存，重新验证跨请求身份、淘汰与状态生命周期。
- C3 分布式冷 scatter/combine 尚未验证；当前四卡单个 TP4 实例不提供多个 TP4 实例的实测证据。
- 本地 Git 已保存阶段提交 e0f9da1、69ba03d；GitHub HTTPS 推送缺凭据。完整原始输出保留在授权节点，未加入 Git。

## 后续原生图元数据观察入口

历史成功脚本使用FULL_DECODE_ONLY和async-scheduling，当前eager/no-async不是同一运行条件。新增probe_native_graph_metadata.py只发送无HYPIC标签的原生请求，在64层TP4上观察3→4、15→16；要求四秩实际graph输出存储和同请求metadata加入核验。该脚本仅完成语法检查、尚未跑NPU，不能替代HYPIC热状态交接资格。异步调度仍关闭，需另外验证状态所有权。

当前固定源码的GDN builder SHA42cc0284…fe16、FA builder SHA80005aba…8390，utils.NULL_BLOCK_ID=0、PAD_SLOT_ID=-1。FA可能使用正长度的虚拟请求来填充输出，GDN虚拟行则需要null状态和重复终点。不能把两类padding计数混为实际请求，先取真实观察再适配pending交接，保留原生输入和所有物理槽检查。

## padding交接候选v2

候选核心77de23a7105f48874bd251b78ae2dde0cc67a134842aa88456a653b365f0e88e，目录candidates/native-graphs-padding-v2。对已由原生wrapper准入的FULL图，仅在真实请求数小于padded行数时按真实请求构造审计行；不重写原生padded输入或父metadata，仍调用原始count与Tensor。全部FA层检查真实query前缀和长度；全部GDN层检查实际槽、Conv/SSM一致、dummy槽0与零长度终点。eager检查和提交前设备槽检查保留。wrapper异常也恢复本次图准入绑定。默认图开关关闭，不替换已验证worker。

12项本机及固定镜像CPU控制通过，其中padding数据由固定native GDN方法在CPU执行生成，覆盖3→4、15→16、5→8及错误dummy槽/偏移/父状态等拒绝。这不是实际NPU ABI或HYPIC状态交接证明。先取得冻结707源码的只读native图观察，再核对本候选假设，之后新源码重新通过64层TP4资格。

目标40请求的实际位置为3264到5760、步长64，共40处；前16处TTFT三轮相近，后24处仅首轮显著变慢。原16请求资格不覆盖全部新位置，因此下一次32K资格按40/C16/64输出，要求10240条四秩×64层完整收据，并保留首次执行成本。不能事后删除首轮，也不把到达时序分析当作内核或编译根因。

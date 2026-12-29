# 模型切换 P0 从源码到下一轮决策

先用仓库内的 CPU 小模型跑通一轮，再审查真实模型能覆盖哪些子图。入口是 [switch_loop.py](../scripts/switch_loop.py) 下的 `p0`，由[现有调优 Skill 的操作步骤](../.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md)引导。所有命令从仓库根执行。P0 不连接远程设备、不拉取权重、不启动推理服务、不自动部署。

## 给 Agent 的长期目标

在 Codex 使用支持的 `/goal` 命令，或在本对话中明确要求将以下内容设为长期目标。按阶段验收，先完成这一段。可将本段同一目标换用新审核分支，避免覆盖已审版本。

~~~text
/goal 在 c1917797-bit/model-tuning-lab 独立审核分支上持续完善自进化模型适配 Agent。
先读 AGENTS.md、.agents/HANDOFF.md、docs/SWITCH_P0.md 和分支最近提交，核实未完成项。
复用维护者 Skill 和算子自动生成。完成源码子图匹配与最小成本接入、Batch 16 多指标预测与预算内选点、迁移收益校准与失败经验回流。
每轮优先复现一个影响实际决策的问题，先写反例，再修复并回放。保留失败证据和适用条件。
验收须证明算子确实执行且可回退，预算耗尽会停止，复核后的经验能改变下一次选点，错误和不兼容记录不会被当成收益。
所有新增的本地推理优化（含自动生成算子的框架接入）须按 runtime-monkeypatch-delivery 规范交付为独立、可卸载的版本化 monkeypatch 插件。保持官方镜像和框架源码不变，默认关闭，单开关启用，随包提供源码、清单、测试、启停和回退命令。真机授权后逐进程验证生效、关闭对照和卸载恢复，证据齐全后再验收。
按本文的性能与精度测试方案预先冻结对照组、负载、目标及停止条件。授权后先验证算子数值和短样本，再测分档服务性能，最后用独立服务跑完整配对精度集。逐项报告差异、失败和证据，任何必测项缺失都不能判定通过。
跑完整仓检查和 CPU 专项测试。将可复现改动推送到独立审核分支，交付提交链接、通过和失败项、未覆盖范围与真机复测清单。
未经我另行授权，不连接环境、不上卡、不部署、不合并主分支。禁止用合成或历史数据代替新测量。离线验收完成后停止并等我审核。
~~~

## 最短复现路径

使用 Python 3.10+、Git Bash 或 Bash，以及带 CPU PyTorch、SciPy、NumPy 和 PyYAML 的环境。项目在 [pyproject.toml](../pyproject.toml) 声明 `switch` 和 `host-test` 两组可选依赖。用空的新目录留存本次结果，重复试验另换目录。

~~~sh
python -B scripts/switch_loop.py p0 cpu --out ../switch-run-01
python -B scripts/switch_loop.py p0 replay ../switch-run-01
python -B scripts/verify_main.py
python -B -m unittest discover -s tests/switch_extras -p 'switch_*.py'
~~~

[示例配置](../configs/switch_p0_cpu.json)使用 16 条固定输入，每条 32 个输入、8 个输出 token。7 个候选中最多测 4 个。每次 1 轮预热、4 轮交错对照，对照臂和候选臂都调用生成的门控算子。完整 4 次试验应有 320 次 CPU 调用、0 次设备调用，终态为 `budget_review`。计时噪声会改变选择。不要把候选名称或运行时间写成固定断言。

| 审核问题 | 查看新目录中的文件 | 应检查什么 |
| --- | --- | --- |
| 选中了哪段图 | graph.json、report.json | 选项、交互成本、未处理缺口、改写激活与回退 |
| 算子是否真的运行 | operator-0、delta、report.json | 清单、源码、FP64 对照、故意破坏能否被发现、命中次数 |
| 决策如何变化 | case.json、decision-N.json、pair-N.json | 冻结输入、每次排名、激活、原始批次计时、剩余预算 |
| 为什么停下 | 最后一份 decision-N.json | 质量失败优先停止，预算耗尽或无合格候选交给维护者 |

回放重新生成受信源码和检查报告，重新计算参考答案与决策，核对归档文件和调用统计。回放不重新测量时延。要求相同版本、依赖和适用经验。摘要能识别变动，不能代替独立签名、设备激活证明或人工审计。不要把这些目录、模型、凭据、原始请求或用户回答提交到 Git。

## 三项技术怎样协作

### 1. 最小成本接入与算子生成

~~~sh
python -B scripts/switch_loop.py p0 prepare examples/switch_graph/modeling.py examples/switch_graph/catalog.json --out ../switch-prepare-01
~~~

[图提取与匹配](SWITCH_GRAPH.md)只解析所选类的受支持静态语法，不导入用户模型。模式绑定有序边、形状、内部消费者及源码摘要。对每个匹配实例设置 0-1 变量，要求每个节点恰好覆盖一次。求解器同时计入实现工时和配对联调工时，禁止互斥组合。可用 `--config` 指定结构配置，或用 [--effort](SWITCH_COST.md) 从已审工时校准。示例 4.25 小时和 5 小时均为估计。没有完整覆盖就检查 `unresolved`，不得据此宣称模型已接通。

选中的 SiLU 乘法缺口驱动[受控模板生成和注册](SWITCH_CODEGEN.md)。生成 PyTorch CPU 实现及 Triton Ascend 源码。CPU 试验还会在固定可信模块上做 [FX 可撤销改写](../scripts/switch_rewrite.py)，用非目标形状验证回退。[单步门控 Delta](SWITCH_DELTA.md)由独立模板生成，两种 CPU 递推对比 NumPy FP64 参考。复用现有算子 Skill 的计分输入检查器，正式 CannBot 计分需真实材料。没有运行外部生成服务或编译设备代码。支持范围不包括任意 Python、整模自动改写、完整 MegaGDN。

### 2. 性能预测与预算内选点

[控制器](../scripts/switch_tuning.py)将长度、Batch、TP、可选结构、预填充分块、GDN 实现、解码图、MTP 深度及交互项编码。先用可用历史或单一改动冷启动，积累两条合格观测后调用[现有 ICM 多输出高斯过程和两步前瞻](SWITCH_ALGORITHMS.md)。只剩一次预算时按一步概率排序。接近的分数参考迁移净收益。每次只执行选中的一项，再读回执重排。

逐批用最近秩求 TTFT 和 TPOT 的 P95，16 条请求时就是最大值。TPOT 为首末 token 时间差除以输出数减一。吞吐用全批完成 token 总数除以最后一个请求完成时间。去掉预热后分别取各臂跨轮中位数，延迟余量为上限减耗时比，吞吐余量为吞吐比减下限。质量用冻结参考的 token 摘要命中率，输出变化、异常截断或低于下限均触发停止。质量恒定时只作硬门槛，避免把满分当作零余量正态变量。它不代表任务集语义质量。

可使用显式 candidates，或在完整的已绑定 case 中用下面的 grid 替换 candidates，再运行 `p0 grid SPEC.json --out CASE.json`。自动去掉对照配置，最多 16 项，超限直接拒绝。MTP 必须显式允许。

~~~json
{"grid":{"prefill_chunk":[4,16],"gdn":[0,1],"graph":[0,1],"mtp":[0,2]}}
~~~

默认 graph 为开关。外部服务如提供 `decode_graph_sizes`，则用 0 或已许可的请求槽数，不能小于 Batch。实际运行时须证明槽位与 token 形状映射及激活。CPU 示例用 TorchScript 与[可注入的多步预测头](SWITCH_DRAFT.md)，按目标逐步验证失败行并恢复状态。它没有模拟 NPU 并行加速。`p0 wait-bound ARRIVALS.json --width 16 --timeout-ms 5` 读取升序到达时间数组，仅给出 FIFO 等待分量。

### 3. 收益校准与再学习

[经验库](SWITCH_MEMORY.md)沿用实验记录和复审台账。仅在可比条件下利用已采纳记录。按模型结构、负载和策略差异构造特征，贝叶斯线性回归给出先验。同目标独立小样本修正后验。净收益下界为均值减去 1.96 倍标准差和一次迁移成本。无历史时允许冷启动。完全匹配的已审拒绝会拦截重试。没有合格留出样本就报告弃权数，不计算虚构误差。

~~~sh
python -B scripts/switch_memory.py --holdout
python -B scripts/switch_memory.py --cross-model-holdout
python -B scripts/switch_loop.py p0 rank CASE.json
python -B scripts/switch_loop.py p0 rank CASE.json PAIR.json
python -B scripts/switch_loop.py p0 intake CASE.json PAIR.json --sha256 RAW_FILE_SHA256
~~~

以上 CASE、PAIR 由[独立采集控制器](SWITCH_CAPTURE.md)按合同准备。最后一条只生成提案，CPU 回执被拒绝。显式提供 `--register exp-YYYYMMDD-NAME` 可新增记录，通过筛查仍为待复核。核验原始证据、运行范围、质量和回退后由维护者决定结论，按既有 [Skill 治理](SKILL_EVOLUTION.md)登记摘要和复核状态。新任务再运行 rank，不把已学习的回执重复作为新观测。可用 `--before YYYY-MM-DD` 做时间截断。[端到端测试](../tests/switch_extras/switch_p0_cases.py)在临时台账中验证正例改变首选、负例拦截、时间截断、成本和证据篡改。

## Monkeypatch 交付验收

沿用 [runtime-monkeypatch-delivery](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md) 和[原有交付合同](../.agents/skills/runtime-monkeypatch-delivery/references/delivery-contract.md)。每个插件只交付一项主要改动。无法干净卸载的改动须单独记录原因并提交审核。

- **离线准备**　按[模板](../.agents/skills/runtime-monkeypatch-delivery/assets/template)提供 `MANIFEST.json`、`patch.py`、`sitecustomize.py`、`run_with_patch.sh` 和测试。清单绑定镜像、框架版本、实际加载源码、补丁摘要和 Git 提交。缺少现场证据时列为待核验，不填占位摘要冒充通过。按[已有版本归档方式](../deliveries/README.md)保留可独立构建的源码和命令，不覆盖已测版本。
- **包校验**　补丁或清单变更后运行 `python -B .agents/skills/runtime-monkeypatch-delivery/scripts/validate_monkeypatch_package.py PACKAGE_DIR`。CPU 示例中的临时注册和回退只验证组件行为。
- **获授权后验收**　开启时核对每个相关 worker、rank 和引擎进程的实际执行记录。关闭后请求须成功且无补丁标记。完成数值、性能和独立质量验证后，实际卸载、重启并重跑原生请求，确认原生行为恢复、资源释放。缺少任何必要证据时不得标记为 `accepted`。

## 性能与精度测试方案

在上卡前冻结测试计划。下列矩阵沿用仓库的 [Qwen 性能评测经验](../.agents/skills/ascend-benchmark-evidence/references/qwen-delivery-and-switch.md)和[精度测试合同](../.agents/skills/ascend-model-quality-evaluation/references/quality-test-contract.md)，作为新任务的建议起点。历史版本的加速门槛不同，必须按本次业务目标单独确认数值，禁止看完结果再改门槛。

### 对照和准入

1. 每个模型单独建立基线。A 为官方原生服务，B 为相同服务启用所需上游能力、关闭本地补丁，C 为 B 只打开本地补丁。无额外上游变化时 A 与 B 合并。用 B、C 评价插件增量，用 A、C 报告整体变化。不同代模型的质量按各自参考答案打分，不要求两代输出相同。
2. 锁定权重、分词器、精度、镜像、框架、CANN、驱动、设备和 TP/DP、缓存策略、编译状态、请求集及次序、采样、超时与重试策略。记录版本和摘要。复用基线前按[基线核验规则](../.agents/skills/ascend-benchmark-evidence/SKILL.md)核对，交错对照需要当轮新测。
3. 先用相同张量和权重对照参考实现与生成算子，覆盖实际形状、尾块、非连续输入回退、长序列递推、不同 rank 和多轮压力。记录最大绝对及相对误差、非有限值、首个偏差位置。逐位等价路径要求零差异。允许近似的路径预先按数据类型和算子冻结绝对与相对容差。GDN 同时比较输出和状态，MTP 检查拒绝后恢复和最终生成序列。
4. 核对进程激活后，用敏感语义集和确定性短样本验证。对预期确定且输出不超过 512 token 的样本，重复运行须组内稳定，B、C 的输出 token ID 逐个相同。首差即停，定位层、状态和位置。测试失败时及时停服并验证回退。

### 服务性能

| 阶段 | 执行方式 | 判定 |
| --- | --- | --- |
| 快筛 | 先并发 1，再并发 16，使用同一批 32 条冻结的流式请求，分开预热 | 数值、激活、零错误和预设性能门槛均通过再扩展。筛查数据单独保留 |
| 正式矩阵 | 建议并发 1、5、8、16，每档每组每轮 32 条，交错对照，各 3 轮。自然 EOS，隔离前缀缓存 | 每轮须 32/32 成功。逐档检查两项 P95、输出吞吐、错误和资源上限。单列超时、OOM 和重试 |
| Batch 16 专项 | 固定 16 条请求同步出发，记录实际调度批量和请求时间线。分别测普通流量与显式缓存命中 | 并发 16 不保证引擎每步处理 16 条。单独报告排队、预填充、解码和输出长度变化 |

TTFT 从请求提交到收到首个生成 token。TPOT 为首末 token 时间差除以输出 token 数减一。输出只有一个 token 时保留 TTFT，标注 TPOT 不可算。输出吞吐为该轮总输出 token 数除以首个请求提交到最后请求结束的秒数。记录每轮 P50、P95 和样本数，主结果取三轮各自 P95 的中位数。单列启动、编译、首次新形状和热态，采集 profiler 的轮次仅用于定位。

例如 TTFT 降幅为 `1 − C的TTFT / B的TTFT`，吞吐增幅为 `C的吞吐 / B的吞吐 − 1`。以秒表时间计算的本地增量和相对官方镜像的总体收益各列一行。不得用一档的提升抵消另一必测档的退化。每个模型每个服务组的四档正式矩阵共 384 个请求，未计筛查、预热与专项。

[P0 流式采集器](SWITCH_CAPTURE.md)只覆盖固定 Batch 16、至少两个输出 token 的配对筛查。单 token、截断或输出漂移不能按这条路径放行。完整服务矩阵另走服务评测流程。CPU 计时、固定输出长度微测及内核耗时都不能直接作为真实服务收益。

### 独立配对精度

性能过关后停止性能服务。基线和候选分别从干净的服务实例启动，使用同一份冻结输入和评分器。按[模型质量 Skill](../.agents/skills/ascend-model-quality-evaluation/SKILL.md)保存每题 ID、参考答案、预测摘要、得分、长度、终止原因和失败信息。

- **数据集**　复用 HYPIC 标尺时跑全量 GSM8K 和 LongBench-v2。另加实际业务敏感集，分别看数学、长上下文和业务关键类别。没有冻结的题库、标准答案和评分器时列出缺口。
- **配置**　默认关闭思考，输出上限 1024。若需要思考模式，单独建组并把推理和答案的总上限设为 2048。两组均用 `temperature=0`、`seed=0`、`ignore_eos=false`、并发 32。每套配置下每个数据集每个对照臂各跑 3 个完整轮次，核对实际模板和参数。
- **判断**　先用基线重复结果估计波动，候选运行前冻结每个数据集、关键类别和截断率的容差。逐轮对齐唯一题号，报告均值、波动范围、准确率差值（百分点）、答对变答错和答错变答对的数量。检查长上下文和截断退化，必要时给出配对置信区间。总分不能掩盖关键类别退化。
- **收尾**　区分通过、回退、证据不足和协议无效。缺题、混版、激活未证明或评分器漂移时不放行。无论成功或失败，都要验证关闭、卸载、重启和资源释放。原始明细保存在仓库外，提交摘要、哈希、适用条件和失败原因。

## 下一阶段真机复测清单

以下步骤须另获授权。本轮不执行。

1. 逐个确认实际可用的 Qwen checkpoint、精确型号、配置、权重与 tokenizer 摘要、框架及硬件。缺少制品的版本单独标明。不能按版本号猜结构或复制旧结果。
2. 核对设备租约和停止条件，重建同一 Batch 16 的独立基线和业务质量集。锁定输入分布、生成参数、自然停止、预热、采样预算和回退路径。
3. 编译生成的设备候选，逐项检查数值、非目标形状、状态、内存、同步和撤销。先验证单算子，再验证真实模型调用路径与框架插件激活。
4. 基于实测回执做交错对照，记录 TTFT、TPOT、吞吐、质量、失败及总试验成本。筛选后用独立数据复验。将零迁移、最近邻和校准策略在严格留出集比较，报告负迁移和弃权。旧数据只作先验。

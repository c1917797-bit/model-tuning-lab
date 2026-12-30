# 先判断换模需要改什么，再决定把实验预算花在哪里

先[核对分块开关、实际调用与时间窗](SWITCH_PREFILL_EVIDENCE.md)。关闭分块后，块长不参与选点和收益解释。未确认开关的历史成功记录不得用于跨模型预测。

多 token 续接失败时，先用 [prefill-state](SWITCH_PREFILL_STATE.md) 在指定微型模型上核对卷积历史、递归状态和可复用切分。按调用次数筛出的备选方案仍需独立计时。

当可行候选多于 12 项时，单点排名靠后的配置可能在第一轮失败后更值得尝试。创建新策略时可启用[全量两步前瞻](SWITCH_FULL_LOOKAHEAD.md)，对所有通过准入的有序组合求解。规划阶段也要为[原始四档数据](../benchmarks/query_rewrite/README.md)的完整对照预留卡时。

需要回答“上次的失败经验改变了哪些实验”时，运行[固定批量审核影响回放](SWITCH_REWRITE_IMPACT.md)。用同一份已核账的筛选记录比较两种策略，记录第一次选择变化，并与实际复测分开报告。

若已有固定批量验收失败，先按[独立审核和同条件复用流程](SWITCH_REWRITE_HISTORY.md)创建本轮报价册。若因质量退化而暂缓，须[逐题复算](SWITCH_REWRITE_QUALITY.md)。历史回放时先按[实验日和审核日](SWITCH_REWRITE_CUTOFF.md)排除当时尚不可见的记录。在冷启动、卡时可行性检查和两步前瞻之前检查 `decision.rewrite_recall`，只暂缓经独立确认的同一计划。审核记录不进入服务预测或跨模型收益校准。

复采未完成时，[核对失败支出和审核结论](SWITCH_REPROFILE_RECOVERY.md)，使用恢复后的原始回执重放。若费用受到单次异常影响，先在相同付费历史上[比较三种预留方式](SWITCH_COST_REGIME.md)。重试前仍要保留两组完整的[原始数据集测试](../benchmarks/query_rewrite/README.md)额度。

同类筛选持续超出报价时，用 `--screen-cost-audit-bp 8000` [离线比较费用预留](SWITCH_SCREEN_RISK.md)。只在新策略中启用 `screen_cost_quantile_bp`。复采前检查[独立租约和剩余额度](SWITCH_SCREEN_REPROFILE.md)，复采后重新结账选点。比较历史先验时按[共同付费目标](SWITCH_TRANSFER_COST_RISK.md)核算误差与负迁移费用。

共享额度的换模计划先冻结[四档报价](SWITCH_REWRITE_BUDGET.md)和[筛选前的预算登记](SWITCH_SCREEN_PREFIX.md)。每次选点前用 `--screen-allocation`、`--screen-allocation-sha256` 复核已结束的租约、独立诊断和中断。需要另附独立诊断时使用 `--screen-diagnostic`。任务结束时按[日志与租约逐笔核对](SWITCH_TASK_TIMELINE.md)。

每次换模按[指定的原始数据集](../benchmarks/query_rewrite/README.md)交付固定 Batch 1、5、8、16 两组对照表。联合计划中的 `fixed_batch_benchmark.fixed_batch_matrix` 从未测开始。[核对执行记录](SWITCH_REWRITE_SEPARATION.md)后仍须逐项检查正式回执。选点前复核[关闭分块后的调度下限](SWITCH_CAPACITY_GUARD.md)，迁移建议需考虑[目标观测的配对波动](SWITCH_TARGET_NOISE.md)。

四档采集按[事件边界](SWITCH_REWRITE_WORKER_GUARD.md)检查配置和缓存。独立诊断先用 [profile-balance](SWITCH_REWRITE_PROFILE_SERIES.md) 核对每个历史尝试，复核成功并不授权重试。跨模型选择时[汇总同来源复测并估计成对波动](SWITCH_TRANSFER_CALIBRATION_GUARD.md)，保留每条适用的负面记录。

接入方案按[包含成对费用的总工时](SWITCH_PLANNER_ORACLE.md)比较，同价时优先复用。启用单位卡秒过线概率目标时，先用完整可付候选集核对[单步机会与两步选择](SWITCH_LOOKAHEAD_COST.md)。独立采样发生中断或超支时，用 [profile-usage](SWITCH_REWRITE_PROBE_USAGE.md) 核对原始日志和外部账单。未核账的真实采样不能用于选点。

在指定的 `query_rewrite.jsonl` 四档对照中，若要解释某一档的退化，可按[独立采样流程](SWITCH_REWRITE_MSPROF.md)追加证据。选择 `--runtime-site silu_mul --model MODEL.py` 时，把[实际调用行、形状](SWITCH_REWRITE_SITE_CAPTURE.md)与设备任务逐一关联。选择 `--allocations` 时，用[分配等待记录](SWITCH_REWRITE_ALLOCATION.md)核对阻塞、释放及重试。两项均依赖 `--host-events`，默认关闭。静态匹配和显存峰值各自只能提示排查方向。相同目标的重复实测优先使用[已有记录](SWITCH_TRANSFER_GUARD.md)，不作为新的跨模型预测样本。

已有独立主机打点和下发关联时，使用 `joint rewrite profile-plan --host-events`，详见[采集与依赖复核](SWITCH_REWRITE_MSPROF.md)。单看设备时间线无法区分排队、CPU 下发、调度、同步或图编译。[并列关键路径](SWITCH_CHAIN_BOUNDS.md)按时间上下界报告。无论事件编号或前驱顺序如何调整，都不得由某一条任意选中的路径触发代码生成。按算子重新计算移除后的链长，其他路径可能仍限制可获得的收益。

接入[四档原始请求的独立 msprof 诊断](SWITCH_REWRITE_MSPROF.md)时，`joint plan` 也会保留未完成的固定批量验收项。用采样重放解释热点变化，正式计时只接受无采样回执。即使诊断覆盖所有行，也不能从中推断换代性能。

每次换模须按[固定批量验收协议](../benchmarks/query_rewrite/README.md)使用原始 `query_rewrite.jsonl`。执行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect` 检查文件与四档批次。带新旧配置的计划会附上 `fixed_batch_benchmark`，其中 `timing_measured=false`。完整对照需要另行授权、采集及 `joint rewrite report` 复核。并发测试与质量门槛仍独立保留。

有卡时预算时，按[预留换模验证费用](SWITCH_REWRITE_BUDGET.md)冻结候选与费率。联合筛选用 `--rewrite-reserves` 限制可选配置，同时将两个阶段的验证费用传给两步前瞻。每次回放重新核对[筛选耗时](SWITCH_SCREEN_USAGE.md)。有预留时，首个通过的候选转入独立的固定批量验证。未预留的通用探索不表示已安排这些测试。

提供已核对的本地检查点时，换模入口还会逐端编码 357 行并列出 `encodings` 结果。只有配置时显示 `needs_checkpoint_pair`。分词不兼容时显示 `review_tokenizer`，可以继续排查接口，但不能当作性能验证已就绪。按[换模前分词与容量检查](SWITCH_REWRITE_PREFLIGHT.md)核对实际权重、三臂生效配置和主测、补测的预算。

有视觉输入或草稿原始记录时，使用[私有轨迹复核](SWITCH_AUX_TRACE.md)，将 `--aux-trace` 和绑定摘要连同相同输入用于回放。

开始前查看[换模经验和反例](../.agents/skills/ascend-inference-tuning-loop/references/switch-lessons.md)。`joint` 的报告会列出匹配的经验 ID。区分[服务来源、固定批和混合到达流](SWITCH_SERVICE_SCOPE.md)。采纳流程经验不会把它变成可训练的服务收益。

遇到图像、视频或可复用的 MTP 草稿层时，先看[联合规划反例与复现](SWITCH_AUX_PLANNING.md)。显式扩展只接受离线策略。旧文本配置仍可用，单靠增加 MTP 步数不会得到额外的冷启动加分。

先看[三项算法与十项能力的证据和缺口](SWITCH_READINESS.md)。本地输入可走[权重与分词器核验](SWITCH_CHECKPOINT.md)，已有回执可做[预测校准审计](SWITCH_CALIBRATION.md)。

[混合架构回放](SWITCH_HYBRID.md)演示了上游适配、双阶段源码归因、CPU 算子生成和复采。补丁命中且状态一致时，仍应检查总吞吐与热点变化。

[GDN 配对筛查](SWITCH_GDN_SCREEN.md)从上次失败后的热点出发，独立验证两个候选。短输入 Prefill 在[独立 CPU 复核](SWITCH_GDN_HOLDOUT.md)中未通过时延门槛，Decode 卷积候选未通过初筛。两个补丁均默认关闭。

使用[负收益反馈与下一轮选点](SWITCH_FEEDBACK.md)复用已有 CPU 记录。先看[筛选与净收益的区别](SWITCH_TARGET_NOISE.md)。联合搜索更换对照时，用同一目录下的 `next-case.json`、`next-policy.json` 和对应的复采轨迹继续预览。旧对照和已试配置保留在排除清单，历史增益不进入新对照的预测。

[完整长期目标](SWITCH_GOAL.md) · [接入分流](SWITCH_TRANSITION.md) · [性能、质量和回退验收](SWITCH_P0.md) · [维护者工作流](../.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md)

当前交付覆盖本地规划、CPU 验证、已有记录回放和外部证据校验。CLI 不连设备、不启动服务。输出的 `screen` 仅代表建议下一次测什么。新模型优化版与原生版的差异、换代相对老模型最优版的收益，都需要各自的配对实测。

参阅[接入复核、卡时目标和跨模型回放](SWITCH_ADAPTATION.md)及[混合流量、绝对目标和复采回归](SWITCH_JOINT_CHECKS.md)。

准备接入时可先运行[逐层状态采集和 Qwen3 CPU 回放](SWITCH_STATE.md)，用 `--implementation-effort` 接入[已审接入工时](SWITCH_ONBOARDING.md)。获得独立授权并具备可比服务证据后，`--cost-inputs` 可导出 [task_cost 所需的规范输入](SWITCH_ACCOUNTING.md)。这些入口不分配设备。

## 先看三条不同的决策

| 输入 | 离线结果 | 如何解释 |
|---|---|---|
| 已留存的 Qwen3.6-27B → Qwen3.8-27B 配置与[原实现目录](../configs/switch_cch910.json) | `review_integration`，选择 `reuse-kv`、`reuse-unchanged`、`verify-runtime` | `model` 和 `graph` 仍需复核，未申请新算子。目录中 1.6 小时为估算工时。 |
| [合成通信轨迹](../examples/switch_profile/communication) | 保持四卡，先筛选 TP2 × DP2，回退到 TP4 × DP1 | 只生成配置差异，实际延迟和吞吐未知。 |
| [合成计算轨迹](../examples/switch_profile/compute)和[依赖事件](../examples/switch_attribution/compute.json) | 命中[小模型第 16 行](../examples/switch_graph/modeling.py#L16)的 FP32 16×64 SiLU 门控，生成 CPU 可验证插件 | 8 次调用，关键路径占比 62.5%。另一条路径限制了收益，即使移除整类计算最多释放示例总时长的 43%，加速上限约 1.75 倍。没有测得这项加速。 |

后两行共用[示例搜索空间](../configs/switch_joint.json)。读取已采纳的 [Qwen3.8 复建记录](../.agents/experiments/exp-20261221-qwen38-rebuild.yaml)并匹配四组负载，输入 4096 或 8192，输出 16，批量 1 或 32。历史处理包含多个改动，导入新配置的收益标签数为 0。两个示例各检查 768 个组合，按[混合缓存预算](SWITCH_HYBRID_BUDGET.md)过滤后保留 28 个候选，再应用等卡策略。5 种布局的小张量 FP64 对照最大绝对误差约 2.22e-16。此检查不包含真实通信、服务速度或整模精度。

## 从仓库根复现

使用[可选 CPU 环境](../tests/switch_extras/README.md)，每个输出目录须为新目录。回放使用原命令参数，将 `--out` 换为 `--replay`。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --out ../joint-comm
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --replay ../joint-comm
python -B -X utf8 scripts/switch_loop.py joint demo --trace compute --out ../joint-compute
python -B -X utf8 scripts/switch_loop.py joint demo --trace compute --replay ../joint-compute
python -B -X utf8 scripts/switch_memory.py --cross-model-holdout
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py'
python -B -X utf8 scripts/verify_main.py
~~~

读 `report.json` 看结论，读 `profile.json` 看瓶颈，读 `space.json` 看淘汰原因，读 `decision.json` 看预测、负例、预算和排序。得到候选时 `change.json` 给出改动、回退配置和请求摘要，插件包位于 `delivery/`。先校验原始目录的 `checksums.json`，再重跑对比。只有新进程的 PID 记录不做跨轮字节比较。使用与生成时一致的代码、依赖、历史和输入，旧版回执请切到原提交复核。

### 使用本地新旧模型配置

下列命令仅读取本地已存在的两份配置，提取原有 catalog，不下载权重。缺少原件时使用上面的两个示例。换模型时重建目标 case、实现目录和原件摘要，按[接入分流约定](SWITCH_TRANSITION.md)提供已审核的 `--baseline-evidence`。基线已满足全部要求时，`keep_baseline` 直接结束。质量、接口或目录未通过时先消除对应问题。

~~~sh
python -B -X utf8 -c "import json,pathlib; p=pathlib.Path('configs/switch_cch910.json'); json.dump(json.loads(p.read_bytes())['catalog'],open('../joint-catalog.json','x',encoding='utf-8'),sort_keys=True,indent=2)"
python -B -X utf8 scripts/switch_loop.py joint plan configs/switch_joint.json --source-config ../PRIVATE_DIR/qwen36.json --target-config ../PRIVATE_DIR/qwen38.json --implementations ../joint-catalog.json --out ../joint-transition
~~~

此检出环境有 Qwen3.6 和 Qwen3.8 的配置与历史索引摘要，未校验完整权重分片。Qwen3、Qwen3.5、Qwen4 的目标制品未从本次输入确认。逐一核实型号、参数量、配置、权重、分词器及版本后才可加入比较。历史 [Qwen3.6 的 BF16 分行反例](../.agents/experiments/exp-20261229-switch-cch910.yaml)中六种切分均产生差异，保留其适用范围，不把它当作另一版模型的结果。

### 已完成模型接入时使用本地 Profiling

以下为已有文件的用法示意。替换大写路径，保留原始对照和所有轮次回执。也可以在同一命令中带入前面的新旧配置、实现目录和基线证据。

~~~sh
python -B scripts/switch_loop.py joint plan CASE.json BEFORE --events EVENTS.json --model modeling.py --config config.json --catalog GRAPH.json --out PLAN
python -B scripts/switch_loop.py joint plan CASE.json BEFORE --policy POLICY.json --receipt PAIR1.json --receipt PAIR2.json --after AFTER --phase decode --out FOLLOW
~~~

- 第一行用于源码定位和生成前审查。图目录与换模实现目录分开。可传 `--effort` 校准单一图目录的工时、`--binding` 绑定经审核的[插件身份](SWITCH_PATCH.md)。没有可靠的关键路径、源码或形状映射时只要求补证。可打包唯一匹配的 SiLU 乘法或[限定门控归一化](SWITCH_GATED_NORM.md)。双阶段分开审查成本，其他缺口转人工复核。
- 第二行展示不带事件文件的配对回放。若首轮带事件，后续沿用同一 `--events`、模型、目录和策略，提供 `--after-events`。按轮次追加 `--receipt`。用 `--before YYYY-MM-DD` 冻结历史可见时间。最新配置须通过筛选、取得 `review_candidate`、有配对复采且允许继续筛选，才生成新对照预览。查看 `next-case.json`、`next-policy.json` 和 `next-preview.json`，沿用门槛和剩余预算，清空旧分母下的观测，预览限离线。
- `policy.json` 的示例参考答案和运行时为占位摘要。外部服务记录要求独立核实 `runtime_sha256`、`attestation_sha256`、逐负载参考答案、模型和原始证据来源，含事件时另绑定 `attribution_sha256`。哈希只能检测变化。按 `--proposal` 可对外部回执生成提案。经核实和脱敏后才用 `--proposal --register EXPERIMENT_ID` 登记新记录，再由维护者审阅。登记本身不会产生正向经验。
- 受信执行器的 [trial](../scripts/switch_joint.py) 每次只消费一个计划。它从采集目录复核基线，重算候选，在激活回调中交错运行对照和候选，校验每个 Rank 的证明、答案和释放记录，再单独激活、复采、比较两阶段瓶颈并返回下一轮决策。调用方负责授权、租约、硬超时、实际服务流与各进程采集。服务尝试先持久化占位，失败时保留占位。使用 [reprofile](SWITCH_REPROFILE.md) 的接口约定。合成回调不会导入设备库。

### 单轮实验如何避免跟错瓶颈

在调用 `trial` 前，根据要检验的假设选定 `phase="prefill"` 或默认的 `phase="decode"`。两阶段的比较都保留，所选阶段决定设备侧是否发生瓶颈转移。首轮有关键路径归因时，必须传入 `after_events(folder)`。没有归因时不接受这个回调。它在复采释放并核对身份后执行，返回此次采集对应的本地事件文件路径。事件来源含 `@model` 时还要传 `model_path`。

回放复采回执时，`--phase` 应匹配 `paired.json` 中的 `reprofile_phase`。含事件时 `--after-events` 的证据摘要必须匹配 `after_attribution_sha256`。旧的纯任务表对照没有阶段回执或主机归因，可继续作为静态对照。对缺少绑定的历史复采记录，先回到原始证据复核，不能猜测缺失字段。

[合成反例](../tests/switch_extras/switch_joint_cases.py)保持各窗口时长不变，仅把 Prefill 从通信改为计算。Decode 不变。全窗口主机关键路径由下发变成排队，下一轮按新的排队归因规划，剩余 3 次预算。全窗口主机归因不能代表 Prefill 单独的瓶颈。这一轮只证明能跟踪变化。通过筛查也不会触发独立的质量或服务达标判定。

## 到达时间如何影响两步选点

当 `batch_timeout_ms=0` 时，分散到达和集中到达的组批等待都可能为零。曾出现一个反例，30 个请求在 30 个时刻到达，或者 29 个同时到达、最后一个在 630 毫秒到达。总量、长度和最晚时刻相同，两种流量在旧预测器下得到完全相同的 TP4 和 TP2×DP2 配置距离及通信提示。

现在[流量估算](../scripts/switch_traffic.py)在同一个先进先出队列中按到达顺序分组。到达时刻恰好等于等待截止点时仍可加入本组。组宽受批大小、副本数、并发上限和每副本序列数约束。对每组 n 个请求、d 个副本，计算两个量。

1. 同组可占用的副本比例为 `min(n,d)/d`。按请求求每类均值，再按业务权重汇总。通信启发式使用这个比例，原有的长度不均衡折扣仍保留。
2. 轮转分配同组请求，求各副本首步输入令牌总量的最大值。启用分块时每条只计到首块上限。按请求求每类均值，除以候选的每步令牌预算。[预测器](../scripts/switch_joint_rank.py)把该比值的对数变换和未占用副本比例分别乘以对应类别权重的平方根，加入高斯过程特征。

这些估算描述请求刚到达时能否同组。组间服务重叠、真实缓存命中和实际调度顺序仍需回执。加载器不会人为等待来实现预测分组。改变到达分布不会放宽显存、固定批、计价或验收约束。队列首尾都等量平移时，布局距离和相同训练输入下的预测不变，截止时间和卡时仍须重新核对。

离线用以下命令复核同价异时序、权重、分块、时钟平移与两步预测。没有自然服务样本时只能确认特征和预测响应，不能认定预测误差或实际时延下降。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_arrival_burst_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_traffic_cases.py'
~~~

## 十项能力与可检查的结果

| 项目 | 实现和验证入口 |
|---|---|
| 1 分阶段诊断 | [设备时间线](SWITCH_PROFILE.md)合并重叠区间并对齐各 Rank。结合[主机事件](SWITCH_ATTRIBUTION.md)区分调度、下发、编译、容量、计算、访存和通信。缺证据保留未知。 |
| 2 定位热点 | [依赖归因](../scripts/switch_attribution.py)检查事件依赖、源码摘要、形状、次数和拖尾，分别报告关键路径与未归因比例。 |
| 3 选优化方向 | [联合入口](../scripts/switch_joint.py)先检查换模覆盖，再按热点和收益上限选择配置、内存、通信或[算子融合生成](SWITCH_CODEGEN.md)。 |
| 4 联合搜索 | [候选空间](SWITCH_SPACE.md)联合 TP、DP、PP、批量、并发、三项长度和调度上限、KV、分块、MTP、Graph、GDN 和前缀缓存。用 [CPU 切分对照](SWITCH_SHARDS.md)验证布局数学。 |
| 5 负载覆盖 | [流量模型](../scripts/switch_traffic.py)按 `workloads` 中输入输出、批量和权重固定请求比例。可选 `traffic` 每行包含 `workload_sha256`、`concurrency`、`cache_hit_rate` 和等长有序 `arrivals_ms`。按同一时钟调度所有工况，`batch_timeout_ms` 用于预测组批等待，实际等待和命中率独立核验。 |
| 6 容量与成本 | 校验卡数、分片、上下文、HBM 余量和兼容性。用关键路径及替代路径约束收益。可选 `price` 用 `prefill_tps`、`decode_tps`、`setup_s` 和 `card_seconds` 估算两臂预热、重复与预算。设置 `reprofile_s` 后另计候选复采卡时。 |
| 7 预算内选点 | [排序器](../scripts/switch_joint_rank.py)构造瓶颈和配置的交互特征。冷启动按诊断假设选点。至少两条有效观测后，对最多 12 个候选做多任务高斯过程预测。逐对检查次数和卡秒，只有可支付的后继才参与两步前瞻。 |
| 8 优化后复采 | [复采测试](../tests/switch_extras/switch_reprofile_cases.py)验证采集、漂移、重复和失败。[联合测试](../tests/switch_extras/switch_joint_cases.py)覆盖通信转计算、短输出停止、预热记录改动和换对照后预算继承。 |
| 9 校准与反馈 | [精确历史](SWITCH_MEMORY.md)与[可选跨模型迁移](SWITCH_JOINT_TRANSFER.md)分开。已审失败会影响下一步。跨模型留出本次 8 条全部弃权，不能估计迁移误差或宣称收益。 |
| 10 Monkeypatch | [交付契约](SWITCH_PATCH.md)和[回归](../tests/switch_extras/switch_patch_cases.py)覆盖默认关闭、单开关、执行、卸载重启和恢复。示例 `partial-component` 缺真实镜像摘要，两份静态验证器均拒绝设备放行。 |

## 初版核验记录（提交 2074eb215）

仓库主检查通过 203 项，另用 Python 3.9.13、PyTorch 2.8.0+cpu、SciPy 1.13.1 通过 138 项专项测试。Skill 路由 14/14。保留仓库中两项待审阅经验，未将示例写入实验台账。三次命令行回放一致。CPU 插件在独立进程中关闭和卸载后均未触发，启用时命中一次，最大绝对误差约 2.98e-8，回退通过。以下 SHA-256 仅用于初版代码和相同环境复核。当前脚本摘要与初版不同。原始输出目录和插件包按仓库规则保存在 Git 外。

| 文件 | SHA-256 |
|---|---|
| 本地版本对照 `transition.json` | `24aff16f565dadd312128068e80daa596e28d1fc43d5d0aa660274247205667e` |
| 合成通信 `report.json` | `85d2f17e9a4facf72b7acc68ce243326fdb7bda694e1530347f51a3c6fc0b0bc` |
| 合成计算 `report.json` | `bc70ef29afb0f0027471d45e838230561e1bf6e6bc6430cbe87ee8f5a7c59168` |
| CPU 插件 `mst-switch-gate-1.0.0.zip` | `16d23f5693e9c04381c681847a5cf1e3b159e6016be81431af8cf68da091d9a4` |

## 真机授权后再验收

[四档在线并发](SWITCH_CONCURRENT.md)可用 `joint rewrite concurrent inspect` 先离线核对工作量。正式计时单独核实每轮的原始输入、实际并发、逐 Rank 激活和已付成本。

按[已有性能和精度协议](SWITCH_P0.md)冻结硬件与软件身份、目标、请求集和停止条件。先验证原生、上游和本地插件的确定性短样本、逐层状态和激活。换模时用[指定原文](../benchmarks/query_rewrite/README.md)跑固定 Batch 1、5、8、16，每档完整覆盖 357 行。另测在线并发 1、5、8、16，并独立保留固定 Batch 16 的调度和缓存专项。记录 TTFT、TPOT、吞吐、稳定性、显存和卡时。另起服务配对验证 GSM8K、LongBench-v2 和业务敏感集。逐进程核对禁用、开启、卸载重启和资源释放。用严格留出集比较零迁移、最近邻和校准决策，记录负迁移、接入工时和试验成本。未过门槛时报告差距与下一步，保留失败证据。

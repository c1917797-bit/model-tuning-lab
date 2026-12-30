# Qwen 推理优化与模型切换复盘

## 当前换模必测项

复核换模四档回放时，先核对[先后顺序](../../../../docs/SWITCH_REWRITE_CUTOFF.md)。候选不同也要核对能影响选点的历史质量否决。用 [`review-impact`](../../../../docs/SWITCH_REWRITE_IMPACT.md) 的 `reservation_coverage` 列出缺失和不完整的复测。费用缺口按选点时的报价计算，业务性能只用本轮原始回执。

用原始 `query_rewrite.jsonl` 验收固定 Batch 1、5、8、16 时，检查[逐档报价偏差和中途余额](../../../../docs/SWITCH_REWRITE_RESERVE.md)。分别报告主测、补测、失败费用和未测项。合计预算符合预期时也要检查单档是否低估。预算不足时保留 357 行和全部四档，报告缺口。

复核跨模型迁移费用时，[分开查看目标和仅用于训练的历史来源](../../../../docs/SWITCH_TRANSFER_BUDGET_GUARD.md)。历史租约只在首次依赖时计费。先核对实际分配区间和原件完成日期，再确认费用审核。不得把历史来源加入评分样本或冲抵指定数据集的实测费用。

判断换模能否复用历史收益时，先[核对权重和流水线布局，按模型分组看失败](../../../../docs/SWITCH_TRANSFER_STATE.md)。同权重的别名不能增加独立证据数，目标侧仍适用的失败要保留。历史排序、仿真与筛选结果都不能抵扣指定原文的四档正式验收。

评估“失败经验是否帮我省卡”时，用[按日同预算复盘](../../../../docs/SWITCH_REWRITE_IMPACT.md)。先重建当时可见的候选和已结算费用，再用独立复测原件判断是否重复退化或可能误拦。仅在双方的正式四份回执均完整、同一工作负载和硬件条件可比时列出观测成本差。计划价与未执行分支都不能证明实际节省。

指定的 357 条原文用于计时，空答案不参与精度打分。若性能正常却怀疑业务退化，另取有标注的业务敏感集、GSM8K 和 LongBench-v2，[逐题复算](../../../../docs/SWITCH_REWRITE_QUALITY.md)并核查[分类别得失](../../../../docs/SWITCH_QUALITY_PAIRS.md)。审核后再关联同一份性能观察记录。历史回放先按[实验日和审核日](../../../../docs/SWITCH_REWRITE_CUTOFF.md)筛选，禁止让后来的结论影响当时的候选排序。

对“上次已经退化，下一轮还要不要试”的问题，复查[固定批量经验](../../../../docs/SWITCH_REWRITE_HISTORY.md)。新模型对照失败时保留主测和补测两份原件，与老模型对照时必须重放四份。主测、补测、租约和总账齐备后才可生成待审记录。保留指标、失败档位和审核条件。质量否决须另有独立证据，计时记录不能证明质量通过。复核后只影响完全相同计划的下一次离线筛选。

“用我的数据测性能”“用指定数据集跑性能”和“用我指定的数据跑换模性能”也沿用下方原件。每档分别检查 `new_native.main_reasons` 和 `old_best.main_reasons`。出现 `regression.*` 时，写明固定 Batch、对照、指标和候选与对照的比值。某一档退化不能用其他档位的收益抵消。另查 `tail_reasons`、独立精度和服务结果。见[换代反例与核对方法](../../../../docs/SWITCH_REWRITE_METRICS.md)。

固定 Batch 1、5、8、16 必须各自使用[指定原始数据集](../../../../benchmarks/query_rewrite/README.md)。若调优中途复采失败，先按[失败记录和独立审核](../../../../docs/SWITCH_REPROFILE_RECOVERY.md)逐笔结账，禁止把待处理的筛选流当成通过。复核费用时[区分单次突增和持续上涨](../../../../docs/SWITCH_COST_REGIME.md)。不得为重试缩减正式验收的档位或样本数。

若多轮筛选都超出报价，先在相同已完成回执上[核对低估与误拦](../../../../docs/SWITCH_SCREEN_RISK.md)。核算[独立复采](../../../../docs/SWITCH_SCREEN_REPROFILE.md)时必须为筛选和复采分别保留释放凭证。不得从四档验收预留中支付未登记的复采。迁移对照还需列出[负迁移卡时占比](../../../../docs/SWITCH_TRANSFER_COST_RISK.md)，没有可配对历史就保留未评分。

用户只说“用我给定的数据集进行性能测试”时，也从下列原件开始。先执行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`。以返回的四行、两组对照建立验收表。共享额度下每次选点都[核对已结束的租约](../../../../docs/SWITCH_SCREEN_PREFIX.md)。如果余额不足，列出缺口，保留全部档位和原始行。封账时另[逐笔核对任务日志](../../../../docs/SWITCH_TASK_TIMELINE.md)。

按[固定批量协议](../../../../benchmarks/query_rewrite/README.md)核对仓内原始 `query_rewrite.jsonl`。
每个模型切换都要在固定 Batch 1、5、8、16 下覆盖全部 357 行。先比较新模型原生版和优化版，再与老模型最优版对照。
单独保留 320 行可比主测和 37 行补测，禁止以并发档位、32 行筛选、历史规范化副本或其他同名文件替代。
原始输入没有参考答案，须独立执行质量验收。设备执行需要单独授权。

检查[实际输入与原文的对应关系](../../../../docs/SWITCH_REWRITE_PREFLIGHT.md)。同一分词器下，357 个行号应保留 335 种输入序列和 22 条重复请求。主测和补测一起核对。若不同原文共用同一串输入 ID，即使逐 Rank 记录和行数都对得上，也应停止验收，回到原件重新分词。不同分词器各自核对。

按[整项卡时核对](../../../../docs/SWITCH_REWRITE_TASK.md)取得资源管理方独立保存的清单与摘要。检查所有已中止和完成的诊断、筛选、正式测试及释放记录。交付表附租约实际占用、计费额、已扣筛选差额、剩余预留和最大缺口。仅正式子账足够时仍需核对总账。缺少原始记录时标明未核清，禁止自动进入下一段。

先运行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`。以 `fixed_batch_matrix` 的四行为交付底表。对照列 `new_native` 和 `old_best` 都以新模型优化版为候选，每列使用本次配对独立测得的候选数据。计划和 CPU 演练均填“未测”。两组 `report` 必须从原始回执重算，第二组带上第一组主测与补测。标记 `measured` 仅说明有计时数据，还要检查退化、输出、稳定性、预算与质量。

使用过调优筛选或独立诊断时，按[三类记录分开核对](../../../../docs/SWITCH_REWRITE_SEPARATION.md)给 `budget` 和 `report` 传入实际决策、诊断和账本。检查所有预热、未入选轮次、失败尝试与释放凭据。出现重复记录、时间窗重叠、时钟不可比或原件缺失，保留原因并停止验收。只做过独立诊断时，不能把它的耗时转填到四档成绩中。

四档均须检查[生成期间的激活与参数](../../../../docs/SWITCH_REWRITE_WORKER_GUARD.md)。独立采样按[同一份额度](../../../../docs/SWITCH_REWRITE_PROFILE_SERIES.md)依次核对每次失败和复核记录。上一次支付后若不足以再跑完整诊断，终止计划，保留原始日志及缺口。不得缩减正式计时覆盖率来填补诊断费用。

采样中止后用 [profile-usage](../../../../docs/SWITCH_REWRITE_PROBE_USAGE.md) 复核每一次开始记录。已释放但导出失败时仍扣除该次费用。缺少最终释放凭据时保留未知余额，禁止按零费用重试。独立诊断、四档正式验收和在线筛选分别记账。

逐档列出两个对照阶段的状态。缺档、缺补测或只提供采样结果时，保留未验收项，不能以其他档的平均值填补。对同一原文另做诊断时，将[调用行与输入形状](../../../../docs/SWITCH_REWRITE_SITE_CAPTURE.md)对应到实际下发和设备段，分开报告逻辑调用次数和设备任务数。只有[分配等待记录](../../../../docs/SWITCH_REWRITE_ALLOCATION.md)完整时才将同步归因为显存容量。独立诊断不能计入四档正式性能。

解释每档退化时，先分开主测和补测。只有[逐组主机记录](../../../../docs/SWITCH_REWRITE_HOST_CAPTURE.md)与设备事件、执行步骤及请求完成依赖逐一关联时，才归因给 CPU 下发、调度、排队、同步或图编译。报告[并列关键路径范围](../../../../docs/SWITCH_CHAIN_BOUNDS.md)及未解释时间。两臂区间重叠时保留“方向不确定”。某类事件出现时间长，不能直接证明优化它能节省等量的端到端时间。

每次交付先附四档验收表。表内每行注明固定 Batch、主测和补测覆盖行数、两组对照的状态、TTFT、TPOT、吞吐、峰值显存与失败原因。缺数据填“未测”或“回执无效”，不能留空或写零。核对原文件摘要和 `joint rewrite report` 的四份回执关联结果。单独列出在线并发、精度与回退结果。

正式计时要求每次激活和回执均绑定 `measurement_purpose=benchmark`。以相同输入[另采 msprof](../../../../docs/SWITCH_REWRITE_MSPROF.md)只能定位问题。即使四档、全部 357 行都做了 Profiling，也不得将其计入正式计时。只有诊断记录时保留“未测”，经单独授权后另跑正式对照。

按[逐 Rank 执行核验](../../../../docs/SWITCH_REWRITE_EXECUTION.md)检查所有预热、实测和补位组。确认每个 DP 副本首步共同推进，TP 与 PP 对同一逻辑步的槽位和 token 计数一致。将每次输出与实际算完和交付的时刻核对。仅读到相同输出无法排除串行拆单。将[中止但已释放的租约](../../../../docs/SWITCH_REWRITE_ABORT.md)计入预算，故障复核与重试授权分开保留。

按[固定批量测试预算](../../../../docs/SWITCH_REWRITE_BUDGET.md)预留两组对照的全部四份回执。计入预热、补位、加载与回收。筛选通过后核对候选身份和余额，每完成一部分就核对累计租约。余额不足时报告缺口，不得删批、跳过尾部或缩短请求凑预算。筛选成功、费用预估和账本核对都不能代替四档原始回执及两组 `joint rewrite report`。

先按[分词和容量预检](../../../../docs/SWITCH_REWRITE_PREFLIGHT.md)检查三臂，尤其核对尾部最长请求、整批首块和混合调度预算。不能只信各臂自报一致的输入长度。要求实收 token 序列摘要与原文编码逐行一致，重复提示不能出现输出漂移。即使结束原因写成 `stop`，触顶仍须单列并阻止放行。

这些历史结果来自三个归档提交。用于判断下一次该验证什么，不直接作为新环境基线。下文复核的是已提交的报告和摘要，原始设备日志未在本轮重新测量。

## 先核对基线和门槛

- [早期交接证据](https://github.com/c1917797-bit/model-tuning-lab/blob/620983e207f9f18d77717e392f39043b20c1a6f0/docs/handovers/qwen35-mtp-off/evidence.json)的 T14 两轮都属于对照组。c1 TTFT P95 从 6461.675 降到 840.460 ms，不能归功于候选技术。复验时分开记录启动、编译、预热、首次新形状和热请求。T15 服务退出码为 0，检查目录未找到 benchmark JSON，保留未完成结论。
- 9 月 9 日交接快照采用 40% / 20% 的降幅要求。后续[交付合同与实测摘要](https://github.com/c1917797-bit/model-tuning-lab/blob/d54e01238820773eddf8f56b36f45d13e0e5c06c/qwen35-performance-optimization/QWEN35_PERFORMANCE_LESSONS.md)要求 TTFT P95 降低至少 20%、TPOT P95 降低至少 10%。引用门槛时绑定合同版本。早期 T20 的 6310.576 → 808.224 ms 属于另一组对照，不能和下表叠加。
- [模型身份与干扰案例](https://github.com/c1917797-bit/model-tuning-lab/blob/620983e207f9f18d77717e392f39043b20c1a6f0/docs/LESSONS_LEARNED.md)中，Qwen3.8 复用了 Qwen3.5 的服务别名和架构类。先从运行进程反查挂载路径、来源及权重索引，再核对分片。把大文件校验和编译移出计时段。保留受干扰单元的原件与原因，按冻结协议补测，禁止择优替换。

## Qwen3.5 的成功组件和失败组合

Qwen3.5-27B BF16，vLLM-Ascend 0.23.0，TP4，关闭 MTP，query rewrite。下表均为 c1 的 32 请求筛选，按自然 EOS 结束。完整合同还要求 c1、c5、c8、c16 各三轮、零错误和质量验收。

| 方案 | TTFT P95（ms） | TPOT P95（ms） | 可复用结论 |
| --- | ---: | ---: | --- |
| v14 对照 | 841.073 | 28.909 | 两行候选各与这一对照比较 |
| [T32 融合 GDN 预填充](https://github.com/c1917797-bit/model-tuning-lab/blob/d54e01238820773eddf8f56b36f45d13e0e5c06c/qwen35-performance-optimization/T32_UPSTREAM_FUSED_GDN_PREFILL_FINDINGS.md) | 617.432 | 28.276 | 首字延迟降 26.59%，保留预填充组件。逐字延迟未过门槛 |
| [T36 组合](https://github.com/c1917797-bit/model-tuning-lab/blob/d54e01238820773eddf8f56b36f45d13e0e5c06c/qwen35-performance-optimization/T36_UPSTREAM_FUSED_GDN_DECODE_FINDINGS.md) | 615.101 | 26.529 | 融合解码有实测收益，但逐字延迟仅降 8.23%，组合未通过 |

TPOT 上限为 28.909 × 0.90 = 26.0181 ms/token。T36 仍差 **0.5109 ms/token**。下一方案要扣除集成开销，再判断可消除的时间能否填补缺口。按阶段、秩和流取关键路径时间区间的并集，避免重复计算重叠的 AICPU、AI Core 与通信时长。若独立算子预算不足，不扩大到全矩阵。

### 下次如何筛选

1. **先验证实际执行。** [T27–T29](https://github.com/c1917797-bit/model-tuning-lab/blob/d54e01238820773eddf8f56b36f45d13e0e5c06c/qwen35-performance-optimization/QWEN35_PERFORMANCE_LESSONS.md) 的算子数值对照、公共 ACL 接口和张量生命周期处理可供复用。先对齐负载、布局、队列及符号形状，再证明真实请求在各秩命中。区分首次捕获、图回放和回退。多秩自定义通信需验证缓冲区归属、轮次、全秩一致决策、超时退出和回收。
2. **在首次可定位的数值偏差处停止。** [11 月投影检查](https://github.com/c1917797-bit/model-tuning-lab/blob/620983e207f9f18d77717e392f39043b20c1a6f0/.agents/skills/chicaihong01-host-maintenance/references/qwen35-v023-runtime-lessons.md)在单卡顺序回放四份权重分片建立了参考。原生 rank 0 在 M=1 时 QKVZ 有 2/4096 个 BF16 值不同，BA 为 0/24。复用同一参考定位首差，不能把协议计数正常当作数值通过，也不能外推到实时 TP4。
3. **区分激活、行为和交付。** [T37 工作区复用](https://github.com/c1917797-bit/model-tuning-lab/blob/d54e01238820773eddf8f56b36f45d13e0e5c06c/qwen35-performance-optimization/T37_PA_WORKSPACE_REUSE_FINDINGS.md)已在四个秩激活，但同一确定性提示生成长度从 104 变为 113，响应摘要也改变。正式 c1 在 900 秒内未出结果。这足以拒绝该版本的等价性主张。参考答案为空，无法据此断定哪个答案更好。恢复保留版本，只有在更改兼容性假设后再验证流顺序、缓冲区生命周期和同提示完成时限。

## Qwen3.8 模型切换的证据边界

[最后交接](https://github.com/c1917797-bit/model-tuning-lab/blob/dc2bfdf7b28b74eac603dc1b35b9c13f000564e8/.agents/workstreams/exp-20260910-qwen38-nvfp4-ascend-910b4/HANDOFF.md)的实际任务是比较 Qwen3-32B 与 Qwen3.8-27B BF16。分支名中的 NVFP4 不能用作本次量化结论。

- GSM8K 单模型完整计分。Qwen3.8 严格提取 1282/1319（97.19%），宽松提取 1283/1319（97.27%）。2638 条日志来自同一批输出的两种过滤器。以题目 ID 去重，分别报告，不翻倍计数，也不据此宣布模型切换胜出。
- MMLU 主动暂停前保存了 26841 条缓存记录。恢复时先验证缓存、身份与完整题单，区分操作性中断和模型出错。MMLU、HumanEval 和双模型结论仍缺完整证据。
- 规范化副本从 357 行中的 252 行移除了 530 个空助手轮次。保留原始输入，两个模型均使用同一新摘要，核对逐行差异与顺序，先过 32 行有效性筛选。旧对照不能混入新配对。
- 交接仅记录规范化性能首轮启动，**终态未核实**。恢复前核对原运行目录、服务身份、完成清单和资源释放记录。既不凭历史进程号判断当前占用，也不因缺少结论而重复启动。只在已确认的缺口上继续。

[本地恢复说明](../../../../docs/ACTIVE_WORKSTREAMS.md) · [可复核的历史案例](../../../workstreams/qwen-retention-20261218/test_qwen_lessons.py)

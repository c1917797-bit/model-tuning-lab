# 模型切换时怎样发现后到请求变慢

[固定 Batch 数据集](../benchmarks/query_rewrite/README.md) · [逐轮吞吐](SWITCH_PAIRED_THROUGHPUT.md) · [联合寻优](SWITCH_JOINT_CHECKS.md) · [验收状态](SWITCH_READINESS.md)

在任一档中，若一轮的慢请求足够多，其他两轮即使很快也可能掩盖问题。保留各轮指标，同时把正式请求放回同一排序中复核。固定 Batch 和在线并发使用两套独立协议。两者都只做筛选，不能证明精度、设备收益或部署就绪。

## 指定业务数据的固定 Batch

以 [query_rewrite.jsonl](../benchmarks/query_rewrite/query_rewrite.jsonl) 中的 357 行为准。重复原文保留原行号和顺序。每档独立执行，先对比新原生和新优化，通过后才允许以全新的新优化运行对比旧最优。每臂每档默认预热 1 轮、正式 3 轮。覆盖段独立核验，填充行不贡献性能收益。

| 固定 Batch | 每轮主段组数 | 每轮覆盖组数 | 覆盖段填充行 | 每臂主段正式请求数 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 320 | 37 | 0 | 960 |
| 5 | 64 | 8 | 3 | 960 |
| 8 | 40 | 5 | 3 | 960 |
| 16 | 20 | 3 | 11 | 960 |

[逐请求重算](../scripts/switch_rewrite_metrics.py)保留各臂各轮的 P95 中位数和波动检查，再把该档主段全部正式请求按延迟从小到大排序，取第 ⌈0.95 n⌉ 个值。首字从组开始计到首个可见 token，端到端计到请求结束，TPOT 为首末可见时间差除以输出 token 数减一。输出不足两个 token 时无 TPOT。跨分词器时保留同任务的请求吞吐、首字及端到端比较，TPOT 和 token 吞吐置空。已有输出、安全和稳定性检查仍生效。

两臂分别取分位数。令 C 为对照，T 为候选。延迟余量为 (C − T) / C。按整数纳秒或精确分数判断，最后输出毫秒。任何可比延迟退化会记录原因，已由中位数标出的同一指标只计一次。合并 P95 退化同样阻止首阶段放行。第二阶段的退化保留为换代失败证据。[历史回放](../scripts/switch_rewrite_history.py)只对同一完整计划、稳定有效输出和经独立审核的暂缓结论停选。旧版只核验它原本拥有的字段。固定 Batch 不为在线性能预测生成训练标签。

**边界反例** 使用原数据排程和合成响应时钟。对照首字 2.10 ms，候选通常 2.00 ms，三轮各有 16、16、17 条为 2.19 ms。候选各轮 P95 的中位数改善 4.76%，合并后第 912 个值却为 2.19 ms，退化 4.29%。四档均应拦下。将末轮改为 16 条，共有 48 条慢请求，此时合并 P95 仍为 2.00 ms。该门槛允许尾部少量慢请求，不能当作最坏时延保证。

## 有到达时钟的并发流量

[混合流量采集](../scripts/switch_arrival_capture.py)按计划到达时刻、工作负载序号、该类内请求序号排序。沿这个顺序按对照的并发上限分组。末组可短。两臂和所有轮次使用相同边界，候选调整并发、DP 分派或调度顺序都不改变分组。组只描述提交顺序，组内请求不一定同时在跑。

[首字筛选](../scripts/switch_arrival_tail.py)同时检查每类的逐轮 P95 中位数、每类合并 P95、各提交组内每类的合并 P95。沿用原相对时延上限和已声明的绝对目标。最紧余量进入 [GP 训练及两步前瞻](../scripts/switch_joint_rank.py) 的第一个任务。负值阻止入选，仍记录这次实验、吞吐和消耗。回答或长度不合格另走质量失败流程。小组不足 20 条时 P95 等于最大值，建议结合样本量和多轮复查评估稳定性。

按每类总正式请求数 N，每个分组的每轮最多保留 ⌊N / 20⌋ + 1 个最慢样本，足以重建上述较小分组和全类的降序第 ⌊n / 20⌋ + 1 个值。并列时按同一条记录的等待时间等字段确定代表样本。服务提案绑定原始内容与请求摘要，移除原始轨迹前复核分组。台账重算分位数、余量并核对已有逐轮 P95。独立复核仍需私下保留完整回执，摘要无法证明原始采集真实，也不能从旧摘要倒推出逐请求时钟。

- 在合成两类交错到达中，第三轮有一条首字 100 ms，其中客户侧等待 99 ms，发出后仅 1 ms。每轮 P95 为 1、1、100 ms。旧判定的中位数低于 3 ms 目标，合并后拒绝，优先检查下发并发和排队。
- 在另一组 40 条、并发上限 16 的合成测试中，每轮只有最后一条慢。整体 P95 都为 2 ms，最后 8 条跨轮的 P95 升到 100 ms。分组检查拒绝候选，其他任务的余量不变。

## 哪些时间可以归因

`arrival_tail.worst` 给出约束最紧的那组样本。首字包含计划到达至客户侧派发的等待。用同一条请求的首字减去该等待，得到派发后到首字可见的时长。不可把两个不同分位数相减，也不能把整个剩余时长标作 Prefill。两臂的 P95 代表请求可能不同。

可选离线声明 `case["arrival_steps"] = "switch-arrival-steps/v1"`，变更后重建计划。每次激活包括预热都需在释放时提供 `proof["arrival_steps"]`，包含同名 schema 和 ranks。每个物理 rank 记录 rank、replica、stage、lane、inputs_sha256 和 steps，空闲 rank 也要出现。每一步含相对该臂统一起点的 start_ns、end_ns 与 slots，槽位为全局提交序号、预填充 token 数、草稿数和发出数。生产者需要自行提供同步时钟。参考[完整合成样例](../tests/switch_extras/switch_arrival_steps_cases.py)和[采集回放](../tests/switch_extras/switch_arrival_pipeline_cases.py)。

[逐步核验](../scripts/switch_arrival_steps.py)要求 DP 唯一分派、TP 和 PP 调度一致、输入绑定、上下文与 token 预算、分块与驻留数量、逐步产出和可见时序都闭合。完全缓存命中缺少首 token 来源，暂不支持。释放后绑定激活、请求、运行时和全部 rank。缺步、混用旧摘要、未声明的轨迹或服务模式启用插桩都要拒绝。

派发后到首字之间，仅合并该请求的 Prefill 窗口和同一 DP 副本内其他请求的 Decode 窗口。分别列出仅 Prefill、重叠、仅其他 Decode、未覆盖四部分。TP 同时执行只计一次，PP 空档保留。自身在首字可见前的 Decode 不作其他请求干扰。时钟取整可能产生约 1 ns 误差。这些是调度窗口，无法单独证明算子耗时、争用或关键路径。下一步建议 `arrival_followup` 仅指定应复核的队列、并发或分块设置。生成算子仍需独立热点与关键路径证据。

## 封存历史的可验证范围

仅重读 [APC 封存摘要](SWITCH_PAIRED_THROUGHPUT.md)的 3 对 C16 热请求。每臂 40 条。以下各列为该段候选均值减对照均值，再乘以该段请求数占比，单位 ms。负值表示首字平均耗时减少。此表不使用或相加重叠的运行区间。

| 配对 | 前 16 条贡献 | 中间 16 条贡献 | 最后 8 条贡献 | 整体均值变化 |
| --- | ---: | ---: | ---: | ---: |
| 1 | −9114.82 | +4636.44 | +2803.72 | −1674.66 |
| 2 | −9078.15 | −2737.23 | −1311.03 | −13126.41 |
| 3 | −9054.96 | −2735.23 | −1314.07 | −13104.26 |
| 三对合并 | −9082.64 | −278.68 | +59.54 | −9301.78 |

第一对后 24 条抵消了前 16 条改善的 81.63%。另两对三个分段都改善。缺少原始逐请求时钟和同步调度事件，结论停在 `needs_request_clocks`。此处无业务四档实测、质量准入或跨代结论。

## 离线复现

在仓库根目录执行下列命令。第一条需要本地 Git 已保有 `d2b6037277b54e53b6879a1257bd02e5f00fe376` 的封存对象，缺失时直接报告。测试无需设备、服务或远程访问。

```powershell
python -B scripts/switch_arrival_history.py
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_arrival*.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_latency_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_pooled_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_history_cases.py' -k pooled
```

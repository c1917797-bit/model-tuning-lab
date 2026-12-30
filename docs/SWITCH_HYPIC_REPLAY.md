# 长输入 HYPIC 回放预算与热路径验证

[联合寻优](../scripts/switch_joint.py)支持可选的 `hypic_replay`。仅在已经确定要用同一 HYPIC 实现对比两组配置时提供。该功能只接收离线规划和诊断记录，不启动服务、启用插件或访问设备。

## 先核对现有证据

在仓库根目录执行以下命令，分别复核历史、比较一个候选时的选择、查看可传入 `joint plan` 的示例输入。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint replay-budget
python -B -X utf8 scripts/switch_loop.py joint replay-budget --compare
python -B -X utf8 scripts/switch_loop.py joint replay-budget --example-case
~~~

[历史核算](../scripts/switch_replay_history.py)读取六份仓内 JSON。实验为 Qwen3.6-27B、910B4、TP4、HYPIC 0.8.5。两臂关闭原生前缀缓存，仅候选启用 HYPIC。每轮并发 16，40 个请求，输入 32768，共享前缀 16384，输出 1024。不要把并发 16 当作固定 Batch 16。

| 调度上限 | 观察和适用条件 | 仅性能计时区间的卡秒 |
|---|---|---:|
| [16384](../.agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend/evidence-hypic-formal-npu4-7-tp4.json) | 首轮候选 40/40 成功，但热回放命中 0。仅完成缓存构建。基线三轮、候选一轮，不能计算成对收益 | 3919.401 + 1389.757 |
| [40960](../.agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend/evidence-hypic-formal-npu4-7-tp4-b40960.json) | 两臂相同预算，各自三轮。历史审核通过，摘要仅首轮候选明确写出命中，后两轮逐轮标记留空 | 3977.036 + 2919.031 |

卡秒为每臂各轮耗时之和乘 4，不含启动、预热、质量测试和其他占用。已发生的失败费用单列。不能把提前排除一个候选等同于节省了整个历史实验费用。

[40960 的历史决策](../.agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend/decision-hypic-formal-npu4-7-tp4-b40960.json)按三轮均值对比，TTFT 下降 43.6345%，加权 TPOT 下降 18.9911%，输出吞吐提高 36.0663%。LongBench-v2 每臂 127 题各三轮，平均准确率降低 0.2625 个百分点。GSM8K 每臂 1319 题各三轮，降低 0.1516 个百分点。原决策仅适用于当时的冻结负载。此处未逐题重评、未核对外部原始计时或每次质量评测的热路径，不能推断精度无损或迁移收益。缺独立审核日期，不写入服务预测训练数据。

## 把约束传入寻优

[调度检查](../scripts/switch_hypic.py)按每个工况计算一次必须放进同一调度步的 token 数。私有后缀长度为输入长度减共享前缀长度，再加上需要回放的接缝。采用全部工况的最大值。

- 历史请求需要 32768 − 16384 + 8 = 16392。预算 16384 少 8 个 token。即使预填充可以分块，此次回放仍不能拆分。
- 输入 23552、共享前缀 4096、接缝 2 时，需要 19458。这个输入更短，但决定了与上一条混合时的预算下限。
- 上限满足下限只说明单条有机会被接纳。[配置搜索](../scripts/switch_space.py)仍检查最大上下文、分块、并行拓扑、显存和 KV Cache。无 `hypic_replay` 时普通预填充与前缀缓存的规则保持原样。

在 `switch-space/v1` 中增加 `hypic_replay` 对象，使用 `schema=switch-hypic-replay/v1`，`implementation_sha256` 绑定实施版本，`workloads` 与工况一一对应。每项填写 `workload_sha256`、`shared_prefix_tokens` 和 `seam_sink_tokens`。用 `switch_trial.digest(workload)` 计算完整工况摘要。声明只描述工作量和实现身份，不能证明有实际命中。当前范围是固定文本请求，原生前缀缓存和 MTP 均关闭。混合到达、视觉输入、独立算子对照及正式服务证据需要各自的激活与计量协议。

先在遍历上限生效前剔除不可能装下单次回放的预算。报告中 `hypic_replay.pruned` 记录裁减数量，`evaluated` 只统计实际检查的组合。基线也必须可执行。既有[多任务预测和两步前瞻](../scripts/switch_joint_rank.py)使用每副本的理想调度步数和每步 token 占用比例，按工况权重缩放。它们是预测特征，报价仍覆盖完整请求和预热。

`--compare` 将历史长度投影到仓内合成配置，使用独立的模型、实现和权重占位摘要，仅比较候选选择。基线 40960，候选 16384、16391、16392，限制只评估一个组合。普通分块选 16384，要求 HYPIC 回放时先排除前两项，选 16392。此处没有运行真实模型，也未复现历史收益。

## 逐次核对执行

本节的全命中约束适用于 v1。构建、命中和旁路并存时改用[混合命中协议 v2](SWITCH_HYPIC_MIX.md)。两个版本都在回调释放后生成 `hypic_observation_sha256`，覆盖预热与计时记录。旧版缺少该字段的采集须重新执行，禁止从历史汇总补写。

[采集和复核](../scripts/switch_joint_evidence.py)在请求中保留回放契约摘要。配置身份、采集前的 Rank 激活和采集后的事件分别核对。

1. 预热只允许建立状态。正式计时两臂每次执行都必须提供 `hypic_hits`，按 Rank 字符串编号索引，由激活回调在退出前补齐。各项包含 `replica`、`events`、`trace_sha256`，使用 `switch_hypic.rank_pin` 绑定该次执行。摘要只检查一致性，不能替代独立的原始证据审核。
2. 事件逐条给出请求 `id`、调度 `step`、`restored_tokens` 和 `physical_tokens`。每副本需要 TP × PP 份一致记录。每个请求只归属一个副本，同步检查同一步的序列上限和 token 总量。事件只覆盖回放请求，不能证明其他并行工作也有剩余容量。
3. 缺命中或返回内容错误时停止采集。保留原始失败和费用，禁止当作成功观测。复采事件和回退配置使用同一份激活身份。当前验证采用本地测试回调，真机仍需获得授权、核对逐进程激活、禁用和卸载重启。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_hypic_*.py"
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_replay_history_cases.py"
~~~

任何换模结论仍须单独按[指定业务集协议](../benchmarks/query_rewrite/README.md)跑完 357 行、固定 Batch 1、5、8、16 的两阶段对照，并使用有标注的独立质量证据。

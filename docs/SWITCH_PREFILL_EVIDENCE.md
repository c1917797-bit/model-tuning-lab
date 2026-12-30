# 分块预填充和 TP 热点的证据检查

换模或调优时，先确认调度实际采用什么配置，再判断是否值得为某个热点生成算子。只改配置、原样复用和生成补丁都要保留[原始业务集的正式测试](../benchmarks/query_rewrite/README.md)。

## 每次换模都保留两组四档测试

使用仓内原始 `benchmarks/query_rewrite/query_rewrite.jsonl`，逐档跑固定 Batch **1、5、8、16**。先配对新模型原生版和新模型优化版，再配对老模型最优版和重新运行的新模型优化版。每组的两臂都保留原始行序和重复请求。

- 每档主测前 320 行，单独补测后 37 行。补测尾批按档分别从开头取 0、3、3、11 行填满。补位不增加样本数。补测不能抬高主测收益。
- 同一档即使并发数相同，定时到达的流量测试也不能填入固定批量表。不同模型分别核对分词器，保留各自的输入长度。缺失业务答案时按独立精度协议复核。
- [独立 Profiling](SWITCH_REWRITE_PROFILE_SERIES.md) 与正式性能回执分开。定位到占比高的热点只能决定下一步检查什么。换模达标仍需逐档性能、精度、激活和回退证据。此处复现命令只用 CPU，不产生任何实测放行记录。

## 判断分块是否生效

[当前规划协议](../scripts/switch_joint_contract.py)接受布尔型 `chunked_prefill`。新计划省略时按默认开启建模。显式声明开关时，生成的请求、两臂激活配置、回退配置、复采摘要和下一轮计划必须保持一致。候选 ID 仍按原始旋钮计算，不能用它替代实际激活配置的摘要。实际执行前应显式指定开关，不能从默认规划值推断设备状态。

关闭分块后，`prefill_chunk` 只是兼容字段。枚举时优先保留域内基线值，否则使用最小值。[排名器](../scripts/switch_joint_rank.py)排除该轴的变化、机理计数和预测特征，[四档诊断](../scripts/switch_rewrite_diagnosis.py)也不再推荐修改块长。整段请求仍需满足调度上限、显存和长度约束。

| 离线反例 | 修正前 | 修正后 |
|---|---|---|
| 关闭分块，唯一生效的变化是批次 token 上限由 8192 提至 9000 | 块长域写成 `[1, 2048]` 时继续诊断，反序时排入试验 | 两种写法均为 `profile_review` |
| 固定批量或定时到达，来源开启分块，目标关闭 | 来源可进入跨模型训练集 | `chunked_prefill_mismatch`，最近邻与校准策略均不借用该收益 |
| 关闭分块，同一目标曾因质量失败被拒，只修改失效块长 | 可漏掉这条拒绝记录 | 即使停用跨模型迁移仍拦截，保留失败记录 ID |
| 显式选择开或关，激活回调丢失开关 | 旧证明可被接受 | 停止采集并检查释放，复采和费用核对也检查两臂 |

[迁移筛选](../scripts/switch_joint_transfer.py)和[时间顺序回放](../scripts/switch_joint_holdout.py)共用匹配逻辑。无开关标记的旧协议沿用原摘要，不能当作确认过的正向样本。历史失败仍可阻止等价重试。只在复核同一目标失败时允许忽略已失效的块长，其他配置、模型、硬件、参考输入及实现要求保持原有约束。原始记录不改写。

## 逐秩核对热点

1. [读取 msprof](../scripts/switch_profile.py) 时，对能唯一解析的 SiluMul 和门控 RMSNorm 热点，保留选中窗口跨度及原始区间的排序摘要。单形状[源码归因](../scripts/switch_attribution.py)逐秩检查起止时间。附带阶段时，每个相关事件都需有阶段，且阶段与原始窗口一致。未申报源码的局部图仍可用于诊断。
2. [四档调用关联](../scripts/switch_rewrite_sites.py)按执行记录中的活跃秩和步骤检查。对同一 DP 副本、PP 阶段、步骤、请求阶段内的 TP 分片，比较形状、类型及逻辑调用次数。一次调用可以对应多段设备任务。空闲副本没有执行步骤，不计漏调。
3. 查看 `site_coverage.phases` 的 prefill、mixed 和 decode 明细。若 `missing_steps` 或 `tp_disagreements` 非零，保留诊断，停止推荐单形状算子。主测四档还要满足计算热点、唯一源码和正的可移除时间下界等要求。补测有缺失或出现其他源码、行号、形状、类型时也停止推荐。
4. 通过只允许离线代码评审。真正存在多种合法形状、不同分支或阶段特有调用时，需要分路径提供证据。现有单形状入口不自动外推到其他分片。主测汇总仍要求覆盖所有物理秩。

### 为什么总时长和总次数都不够

仓内四秩合成样例的总窗口为 200000 ns，每秩两段 SiluMul，形状为 16×64。仅重新分配段长，保持每秩总时长和次数不变，旧分析就能把关键路径占比从 62.5% 抬至 72%，将可移除比例从 43% 抬至 52.5%。按 `1 / (1 - 可移除比例)` 得出的加速上限会从约 1.75 倍变为 2.11 倍，直接改变对两倍目标的判断。现在拒绝变更后的区间。原始区间加上正确阶段标签仍得到相同结论。

另一组四秩合成回放中，只在固定 Batch 16 的一次测量中让活跃 DP 副本漏掉调用，或让 TP 的一个分片缺少第一个 Prefill 调用，旧汇总仍能产生算子建议。现在两例及 TP 同一步一对两次调用均阻止推荐。Batch 1 的空闲副本、一次调用跨两个设备段均可通过。上述数字只描述反例，不代表任何真实模型的加速比。

## 本地复现

在仓库根目录执行以下测试。临时账本、分片和回调均为合成输入。原始数据集的完整性由第一项独立检查。

~~~sh
python -B -X utf8 -m unittest discover -s tests -p 'test_switch_rewrite_contract.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_chunk_*_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_joint_cases.py' -k explicit_disabled
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_source_window_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_site_coverage_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_sites_cases.py'
~~~

[联合优化](SWITCH_JOINT.md) · [事件归因](SWITCH_ATTRIBUTION.md) · [离线验收记录](SWITCH_READINESS.md)

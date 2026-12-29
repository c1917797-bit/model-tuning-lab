# 哪些换模经验能用来排下一次实验

先检查[换模必测协议](../benchmarks/query_rewrite/README.md)。历史证据只影响候选顺序和风险判断。两轮正式性能比较都须各自使用 357 行原文和固定 Batch 1、5、8、16，独立记录在线并发。空答案不能证明精度无损。

## 先看三类误判

以 `915a0dbe4` 为修复前版本，下表来自临时台账和 CPU 合成反例。净下界仅用于排序。

| 情形 | 修复前 | 当前处理 |
|---|---|---|
| 同一权重换名，索引和参考集变更。两次收益 0.6、噪声 0.1、门槛 0.26 | 单一来源弃权，两个别名一起却得到净下界 +0.00329 | 视作一个来源，仍为 `uncertain_gain`。改成两份不同权重时，仍保留 +0.00329 |
| 同一目标实现曾失败，仅更新过渡审核标识 | 重新借入正收益，校准预测约 0.5811 | 给出 `negative_veto`，候选标为 `avoid`。没有其他候选则返回 `no_candidate` |
| 64 层的混合注意力模型切到 TP2、PP2，全注意力层从分散改为集中 | 两种布局都得到约 +0.12652 的净下界 | 原布局结果不变，另一布局不借用此先验。详见[分阶段缓存估算](SWITCH_TRANSFER_PIPELINE.md) |

## 证据如何进入预测

1. 按[资格规则](SWITCH_TRANSFER_GUARD.md)检查硬件、框架、工作负载、算子、实现、运行时及日期。逐笔检查否决，再计算均值。精确重测继续走同目标路径。混合注意力跨流水线时核对两臂层序与分段，查看 `pipeline_exclusions`。
2. 有完整权重摘要的来源按权重状态归组，旧索引只在旧协议之间比较。每个状态按特征向量再分组。向量相同的记录先在相同配置、运行时和参考集内求复测均值，再对子组等权平均。审计字段 `source_groups` 保留每条实验号、子组数和向量数。
3. 同一权重有 k 个不同向量时，令 `σ = max(配置噪声, 组间及组内最大样本标准差, 配对重采样标准差) × √k`，缺失的波动项不参与取最大值。按[配对误差协议](SWITCH_TRANSFER_CALIBRATION_GUARD.md)同时缩放特征和响应。这样该权重对截距的总精度最多等于一条配置噪声下的独立观测。保留各向量的差异，不能据此认定不同权重彼此独立。
4. 仅在两侧均有完整权重身份时允许为否决对齐更新后的过渡审核标识。实际权重、实现、分词器、配置、对照、候选、参考集等仍按原规则核对。固定批只改变等比例权重单位，或在相同配置上补录缺失的层序，不能抹去原本适用的失败。检查 `target_vetoes` 和 `blocked_by`。不能反向用这些例外引入正收益。实时借用仍须显式启用。

## 如何看负迁移

[留出回放](../scripts/switch_joint_holdout.py)按目标逐笔比较零迁移、最近邻和校准策略。先看全量 `slices`，再看相同预算可覆盖的 `budget.slices`。

- `by` 分别按模型名、权重身份、结构、硬件、两臂 TP/DP/PP、到达流、工作负载、热点、协议和流水线布局划分。每个维度都包含同一批目标，不能跨维度累加费用。`checkpoint_sha256` 是身份类型和摘要的组合指纹。旧索引只提供分组线索，无法证明权重字节相同。
- 对比逐次统计与 `equal_model`、`equal_checkpoint`。误差只使用三种策略共同可评分的目标。负迁移按各策略实际尝试计，保留没有可用误差的失败。并列报告共同目标、共同模型、尝试模型、未知身份等数量。没有分母返回 `null`。
- 例子中，模型 A 的 10 次尝试全部成功，模型 B 仅有的 1 次失败。按次数计负迁移率为 1/11，约 9.09%。按模型等权计为 (0% + 100%)/2，即 50%。样本少时，两种比率都不能直接外推。
- [负迁移成本](SWITCH_TRANSFER_COST_RISK.md)按卡纳秒核对，只在[可支付的时间前缀](SWITCH_TRANSFER_BUDGET_GUARD.md)内切分。若同日按实验号排序后只有部分可支付，`budget.split_day` 标出日期。编号顺序不能说明当天真实先后。

## 离线复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_state_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_pipeline_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_slices_cases.py' -v
python -B -X utf8 scripts/switch_joint_holdout.py --budget-card-ns 40000000000
~~~

预算仅用于读取已有台账。没有可核验的联合历史时，保留 `no_joint_history`，不从构造样本填补成绩。

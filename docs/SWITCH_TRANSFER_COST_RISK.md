# 一次负迁移占了多少卡时

[联合时间留出](../scripts/switch_joint_holdout.py)在[相同预算的已付费前缀](SWITCH_TRANSFER_BUDGET_GUARD.md)内，同时报告建议尝试的负迁移频率和费用占比。两种指标分别回答多常发生、占用多少卡时。命令和原有账本不变。

~~~sh
python -B -X utf8 scripts/switch_joint_holdout.py --accounting PRIVATE/accounting.json --budget-card-ns 60000000000
python -B -X utf8 tests/switch_extras/switch_transfer_cost_risk_cases.py -v
~~~

## 两个可复现的误读

临时账本用 A 提供历史，随后针对 B、C 各建议一次迁移。B 成功，C 输出不匹配。三项实验共 60 卡秒，首次观测 A 占 20 卡秒。仅交换 B 与 C 的已核准租用时长，所有预测、建议和输出结果保持不变。

| B 租用卡秒 | C 租用卡秒 | 负迁移次数占比 | 负迁移费用占比 |
|---:|---:|---:|---:|
| 36 | 4 | 1/2 | 10% |
| 4 | 36 | 1/2 | 90% |

另一个例子中，A、B 相对各自冻结对照的实测吞吐增益分别为 1 和 3/7。零预测覆盖 A、B，平均绝对误差为 5/7。最近邻只有 B 可预测，给出的增益预测是 1，平均绝对误差为 4/7。若直接比较两组均值，最近邻看起来更准。单看双方都预测过的 B，零预测误差是 3/7，最近邻反而多错 1/7。

以上均为合成协议反例。仓库没有对应的已审联合服务历史时，`budget.stop` 为 `no_joint_history`，费用占比和配对误差差值均为空。

## 读数方法

在 `budget.strategies[策略]` 查看结果。每个下列名称加 `_card_ns` 表示实付卡纳秒，加 `_cost_share` 表示其占该策略 `attempt_card_ns` 的比例。没有尝试时分母为零，占比留空。

| 名称 | 计入条件 |
|---|---|
| `negative_transfer` | 沿用原有拒绝、输出不匹配或收益不高于门槛的判定 |
| `unmatched` | 输出不匹配，保留费用，吞吐收益无法评分 |
| `no_net_gain` | 输出匹配，收益小于或等于 `--cost`，包含刚好达到门槛 |
| `rejected_above_threshold` | 输出匹配、收益超过门槛，仍被独立复核否决 |
| `nonpositive_gain` | 输出匹配，收益小于或等于零 |

前三种具体原因 `unmatched`、`no_net_gain`、`rejected_above_threshold` 互斥，费用之和等于负迁移费用。`nonpositive_gain` 已包含在 `no_net_gain` 中。费用采用已审完整配对租约，包括对照臂、预热和释放。缺少租约时停止共同前缀，不能用混合流测量窗口补账。不同策略可能建议同一次试验，不能将各策略费用相加，也不能把失败开销当作弃权节省。

`paired_targets` 按实验 ID 列出该策略实际建议且可评分的目标。`gain_vs_frozen_control` 取自本次候选和本次对照，固定批按工况加权，混合流按共同墙钟计算。被冻结的对照可能是前一轮优化配置，只有额外证据才能确认其为原生模型。`error_delta_vs_zero` 是该次预测的绝对误差减去同一目标零预测的绝对误差。负数表示该次预测更准。`paired_mae_delta_vs_zero` 对这些差值逐目标取平均，缺少可评分配对时留空。比较三种方法在完全相同的可评分样本上的表现，仍需查看 `budget.common`。

所有预测在关联费用前完成。收益门槛是预设比例，实际账单不参与选点。零预测没有发起迁移建议，不能当作另一条执行轨迹。上述结果不能推断未执行策略的真实收益、额外边际费用或节省卡时。

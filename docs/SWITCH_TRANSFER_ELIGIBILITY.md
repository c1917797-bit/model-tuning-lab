# 联合服务的迁移资格与已付费用

一次预测要能回答三个问题。目标当天有哪些来源可见，哪些资料参与了数值拟合，哪些历史费用要随目标一起付清。先读[日期与精确重测](SWITCH_TRANSFER_GUARD.md)，再按[共同预算](SWITCH_TRANSFER_BUDGET_GUARD.md)对比零迁移、最近邻和校准策略。

## 核查一个目标

通过兼容性检查只产生候选。遇到校准待复核或分轮证据不足的来源，查 [held_sources 和分组复核](SWITCH_SOURCE_REVIEW.md)。它们仍属于历史依赖。比较 `review_comparison` 和 `budget.review_comparison` 的新增尝试，不能把未拟合来源的历史卡时从分母里删去。

在 `trials` 中按实验编号找到目标。实验和审核均须早于目标日，且审核有效期覆盖目标日。同日、未来、未审核和已经失效的来源均不出现在该目标的 `source_audit` 中。对可见的每条来源，按实际决策顺序记录一个结果。无需把私有的业务轨迹、逐轮吞吐或完整运行时资料写进报告。

| 记录 | 如何读 |
|---|---|
| `source_audit` | 每个可见来源的首个筛选结果。命中一个条件就停止，无法据此判定后续检查是否也会失败。 |
| `candidate_ids` | 已构造距离向量的来源。最近邻诊断保留原始数值，是否尝试由 `attempts` 单独决定。 |
| `train_ids`、`source_groups` | 实际送入贝叶斯求解器的记录及其按权重状态和特征合并的观测。相同状态的别名不增加独立证据数。 |
| `blocked_by`、`exact_ids` | 所有适用的否决和精确命中。任一命中都会跳过跨模型拟合。否决优先。 |
| `fit_status` | `not_run` 未进入拟合，`unstable_variance` 方差不可靠，`unstable_fit` 计算不稳定，`insufficient_gain` 保守收益不足，`recommended` 产生校准建议。 |

常见筛选结果如下。

- `same_checkpoint` 对应同权重别名，`checkpoint_evidence_mismatch` 表示一侧只有旧索引。实施、分词器、硬件和主瓶颈不一致分别记录为 `implementation_mismatch`、`tokenizer_mismatch`、`hardware_mismatch`、`bottleneck_mismatch`。
- `protocol_mismatch` 隔离固定批量和混合到达，`traffic_mismatch` 表示到达合同不同。缺少原始混合案例时，目标记为 `missing_executed_traffic_case`，当日可见来源均未评估。禁止从流量摘要猜测到达时间。
- `pipeline_unknown` 表示缺少流水线布局，`pipeline_mismatch` 表示已知布局不一致。前者保留适用的否决。运行时变更需要双方经过独立审核且组件一致，否则记录 `runtime_review_required`。实际规划时，审核须在今天和计划日都有效。历史回放只检查当时的有效期。
- `compatible` 和 `compatible_veto` 都有距离向量。后者、`target_veto` 和 `exact_veto` 会阻止迁移。更换审核编号不能清空同目标、同实施的失败。关闭跨模型借用仍检查这类目标失败，不导入其他模型的收益或否决。

## 对账与决策

`eligibility` 汇总全部目标，`budget.eligibility` 只看预算足够且账单已核验的连续前缀。每次复用同一来源都会产生一个来源与目标的配对，`visible_pairs` 等于 `dispositions` 各项之和。候选、否决、拟合、依赖可以重叠，禁止把这四项直接相加。费用按每个实验首次被依赖时计算。仅被过滤的无关来源不收费。已付目标在后续被用作历史时不再收费。

对每个策略，查看 `budget.strategies.<策略>.attempted_targets`。每条记录给出目标的整数卡纳秒和处置。结果不匹配为 `unmatched`，收益不超过门槛为 `no_net_gain`，超过门槛但仍遭拒绝为 `rejected_above_threshold`。三类之和等于负迁移费用。其余为 `positive`。未匹配不进入误差统计。没有尝试时，负迁移率和费用占比均为空。不同策略和切片分摊同一组历史，不能跨策略或切片累加。

比较收益门槛时，用已验证吞吐和权重的十进制表示计算精确分数。固定负载取各工况相对收益的加权平均，混合到达先分别取两臂总吞吐中位数，再计算相对收益。沿用记录里的浮点收益进行签名复核、拟合和误差统计。只有目标实测收益严格超过成本且后验净收益下界为正，才可以进入下一步审核。这个判断不授予真机或部署权限。

## 离线反例

独立流式协议 `paired-stream-v1` 也按两臂已经核验的吞吐中位数比较，不读取联合协议的工况表或混合流量统计。例如对照为 6400，候选为 8320、8960、10240 时，收益分别为 30%、40%、60%。若门槛恰好相等，三例均须阻止正向建议。门槛降一个浮点间隔时，三例均通过实测收益这一项，仍需独立核查后验下界。参见[流式回执与下一轮选点测试](../tests/switch_extras/switch_p0_cases.py)。

以下均是临时台账和构造回执，无服务收益或节省卡时的含义。

| 条件 | 修正前 | 修正后 |
|---|---|---|
| 两个兼容来源，其中一个质量失败 | 已否决仍报告 2 条训练记录 | 2 条候选、0 条训练、1 条否决，保留两份历史租约 |
| 目标和两份历史各 20 卡秒 | 核对既有费用 | 60 卡秒可一起支付，少 1 卡纳秒时三笔都不扣 |
| 吞吐 100 到 130，门槛 30%，目标 20 卡秒 | 最近邻和校准策略各漏计 20 卡秒 | 两种策略各自识别同一笔负迁移，后续可比目标被否决 |
| 强先验，目标收益刚好 60% | 舍入后进入候选审核 | 固定与混合两种协议均保留复核状态，低一个浮点间隔的门槛可通过 |
| 仅重审同一失败实现，关闭跨模型迁移 | 重新进入筛选 | 拒绝该候选，实施或权重变化后重新判断 |

在仓库根执行以下命令。第一条验证临时台账和回执，第二条只回放现有历史。指定共同预算不分配设备。若没有已审联合服务历史，保留 `no_joint_history` 及空指标。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_transfer -k switch_holdout -k switch_target_noise
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_p0_cases.py' -k paired_
python -B -X utf8 scripts/switch_joint_holdout.py --budget-card-ns 40000000000 --cost 0.3
~~~

正式换代仍按[指定业务数据集](../benchmarks/query_rewrite/README.md)逐档验收。联合回放不填固定 Batch 1、5、8、16 的成绩，不替代质量、激活和回退检查。

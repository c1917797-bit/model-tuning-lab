# 复核下一次选点和四档验收费用

复用相同前缀时，先核对[重复求解的边界](SWITCH_FORECAST_REPLAY.md)。改变积分设计、终验报价或可选后继后须重新计算。

已开启[全量两步前瞻](SWITCH_FULL_LOOKAHEAD.md)时，如果仍有两步路径且合法候选超过 12 项，另读 `shortlist_comparison`。它固定原始积分设计，只改变搜索范围。`status` 描述数值扰动，两者分别报告。

换模始终使用[原始 query_rewrite 数据](../benchmarks/query_rewrite/README.md)。按固定 Batch 1、5、8、16 分别覆盖 357 行，主测 320 行、补测 37 行。先比较新模型优化版和原生版，首阶段主测与补测都通过后，再和老模型最优版对照。正式采集前要按[四段顺序](SWITCH_REWRITE_CAPTURE.md#激活前的四段检查)核对原件。以下命令只运行 CPU 规划与复核，不启动引擎。

## 在什么情况下要复核

如果两个配置的预测分数很接近，或完整终验费用可能改变最后一次继续决策，在原 `joint plan` 命令上添加 `--decision-audit`，保持策略文件、历史前缀、报价册、工具版本和全部 `--receipt` 参数不变。将结果保存到新目录，回放时保留同一个开关。进入调优前仍缺架构集成或 Profiling 输入时，先解决这些缺口。原策略没有启用 `--adaptive-gp` 时，审计也应沿用原算法。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --adaptive-gp --decision-audit --out audit-demo
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --adaptive-gp --decision-audit --replay audit-demo
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_decision_*_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_oracle_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_exact_quote_cases.py'
~~~

演示用合成通信轨迹，无已验证的历史筛选，预期 `not_scored`。上面三个测试命令分别覆盖有历史的选点、独立数值对照和整数报价。所有时钟、分数和费率均为测试输入。

## 如何读报告

先读 `report.json` 的 `decision_stability` 和 `decision_audit_sha256`。再查 `decision-audit.json` 中的原决策、案例、策略、Profiling、已核验观测摘要。原始决策与请求保持不变。复核只针对最后一次决策返回的候选，最多 12 项。只读复算不产生新请求，不改变校准历史，也不消耗实验额度。

| 状态 | 如何处理 |
|---|---|
| `action_changed` | 首选配置或停止决定改变。核对相同候选的分差与独立参考。 |
| `pool_changed` | 首选未变，但返回的候选集合不同。先核对入围边界。 |
| `primary_tie` | 至少一组主分数相同。列明打破平局的次级判据。 |
| `near_tie` | 对同一对手的最小优势不超过三次分差的极差。保留相近候选。 |
| `stable` | 三次复算均保持首选且超过上述阈值。仍需独立验收。 |
| `no_alternative` 或 `not_scored` | 无同组对手或没有可重算的 GP 评分，缺乏排序证据。 |

三次复算按候选身份配对。主分数取一步概率、两步概率、单位卡秒过线概率，或最后一次继续的净值。仅在后一种情形加入净值为零的停止选项。比较的是每个对手与原首选在**同一次复算**中的分差。候选换位时不能拿两份表里相同行号直接相减。状态是数值敏感性提示，不给出置信区间或全局最优保证。

## 两个首选翻转的反例

原策略使用种子 7、参数 `draws=128`。第二次只改为种子 31，第三次使用种子 53、参数 256。自适应积分的第三次还提高求积阶数，替换高维联合积分的两组扰动并将收敛容差缩为四分之一。保持单组上限 8192。确定性的低维计算在只换种子时可能没有变化。

[独立参考](../tests/switch_extras/switch_oracle_cases.py)从三组输入重新构造后验，使用两组各 65,536 点的 Sobol 序列对首轮结果抽样，保留失败事件。用 Plackett 降维求后继的三元正态联合概率。表内数字是候选 0 减候选 2 的两步概率差乘以一百万。正数偏向 0，负数偏向 2。只改变第一条观测的第三项余量。

| 余量 | 原策略 | 仅换种子 | 加密复算 | 两组独立参考 |
|---:|---:|---:|---:|---:|
| 0.0051 | −37.403 | +19.432 | −12.642 | −9.190，−8.799 |
| 0.0052 | −13.939 | +42.235 | +10.523 | +13.714，+15.342 |

两例均报告 `action_changed`。本例加密复算方向都与参考一致，独立参考本身也存在误差。不能据此自动替换主策略或宣称真实业务收益。

## 终验费用改变时是否还值得继续

[筛选报价](../scripts/switch_traffic.py)按十进制费率计算请求、预热、两臂卡数、到达时间、可选视觉和草稿开销以及单次复采。整次筛选合计后才向上取整到卡纳秒。筛选准入、回执核算和风险预留使用同一 `screen_quote_ns`。旧接口可显示秒数，核账要传完整报价对象。报价册和预检绑定脚本摘要，旧证据用原提交回放，新任务重新生成报价和预检。

[边界测试](../tests/switch_extras/switch_exact_quote_cases.py)固定两组请求和每次预热一轮、重复三轮。以下对照以 `1312c2a45` 为旧版，设终验预留 600 卡秒，筛选三次。

| Prefill 与 Decode 速率、准备秒数 | 旧单次卡纳秒 | 新单次卡纳秒 | 总预算（卡秒） | 修正后的准入 |
|---|---:|---:|---:|---|
| 1019，713，1 | 276050127521 | 276050127522 | 1428.150382563 | 差 3 卡纳秒，拒绝 |
| 10000，1000，0.1 | 49510400001 | 49510400000 | 748.5312 | 正好付清，允许 |

单次筛选费用是整数卡纳秒。最后一次继续时，固定失败前的单位卡秒收益阈值 `r`、本次筛选预留 `s` 和当前条件通过概率 `p`。终验费用为 `v`，两项费用换算为卡秒后检查 `p > r × (s + p × v)`，沿用相对容差 1e-12，边界同分停止。另须满足完整筛选与终验都付得起。按整数卡纳秒二分查找同时符合两项条件的最大费用。

`fee_limits` 逐候选列出可付上限 `affordable_through_ns`、同时符合继续条件的上限 `profitable_through_ns` 及相对现价的余量 `headroom_ns`。余量为负表示当前报价过高，上限为空表示即使终验免费也不值得继续。若 `rewrite_reserved=false`，零终验费用仅刻画未绑定报价册的策略，不代表已经预付四档测试。以上分析固定其他条件，费率、预算或策略真实变化后仍须完整重算。

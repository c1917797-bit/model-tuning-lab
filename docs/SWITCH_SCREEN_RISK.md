# 在选点前估计下一次筛选的费用风险

[固定报价](SWITCH_SCREEN_USAGE.md)只描述预先声明的吞吐、加载、复采等费用。已花掉的卡时按[关闭的租约](SWITCH_SCREEN_PREFIX.md)逐笔核对。若相同运行条件下连续出现费用低估，下一次报价也可能偏低。此时可以先对已完成的试验逐笔回放，再决定是否启用额外预留。

## 先比较，再决定是否启用

从[四档协议](../benchmarks/query_rewrite/README.md)和[筛选账本](SWITCH_SCREEN_PREFIX.md)开始，冻结 `rewrite_reserves_sha256`、`screen_allocation_sha256` 和原策略。每一步都给出原始回执，账本只包含已结账的内容。以下命令使用示例路径，命令行摘要须来自登记方。增加 `--receipt` 时按原顺序排列。独立诊断沿用原参数。命令只回放本地材料。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --policy ../private/policy.json --rewrite-reserves ../private/reserves.json --screen-allocation ../private/closed.json --screen-allocation-sha256 CURRENT_DIGEST --receipt ../private/stream-0.json --receipt ../private/stream-1.json --screen-cost-audit-bp 8000 --out ../private/audit
~~~

`--screen-cost-audit-bp` 仅在 `report.json` 输出 `screen_cost_audit`，不会给旧请求新增字段。三种估计都使用同一批已付费的实际选项，每笔仅使用当时已结账的历史。[第三种策略](SWITCH_COST_REGIME.md)用来区分孤立高峰和持续涨价，默认关闭。失败复采实付计入余额和准入判断，单独列出，不训练正常费用预测。没有记录时损失为 `null`。计数为零不能证明策略有效。

| 字段 | 解释 |
|---|---|
| `matched` | 有同组历史可参考的观测数 |
| `fixed`、`risk`、`regime` | 同一观测分别按原报价、分位预留和考虑近期涨价的预留计分 |
| `underestimates`、`underestimated_ns` | 低估次数及总额 |
| `overreserved_ns` | 多预留的总额，没有发生这笔额外扣费 |
| `mean_pinball_ns` | 平均分位数损失，低估乘 q，高估乘 1−q |
| `admitted_shortfalls` | 当时能按该报价放行，但实际费用挤占了假设本轮获胜时所需的完整验收额度 |
| `would_defer_affordable` | 该预留会暂停、本轮实际费用仍能承担完整验收的次数 |

默认策略保持固定报价。若决定采用风险预留，在**新策略**文件中加入整数 `"screen_cost_quantile_bp": 8000`，本例 q 为 0.8。可选值 1 至 10000，单位为基点。必须绑定已核验的筛选账本和四档预留。若同时使用审计参数，两个值须相同。策略改变后要从新请求开始，不能用原来签收的请求接续。不得按目标结果反复调 q 再把同一批记录当留出集。

## 计算和决策

[预测器](../scripts/switch_screen_risk.py)仅在同一案例及策略内学习。固定硬件、原生对照、输入流、费率和重复协议。按候选 TP、DP、PP、Graph、MTP、GDN、算子摘要、前缀缓存、Batch 和并发量匹配历史。允许同组的 Prefill 分块和调度上限不同。此处仍可能有费用差异。跨模型的收益和[负迁移代价](SWITCH_TRANSFER_COST_RISK.md)独立评估。

1. 令每步原报价为 C，完整结算额为 P。P 取该步计费下限与筛选、[复采](SWITCH_SCREEN_REPROFILE.md)两笔实际租用总和的较大值。未使用设备的时间间隔不计费。只收集此前已核对的完整试验的 P/C。中断和独立诊断全额计入既有支出，不充当完整试验的价格样本。
2. 对 n 个同组比率升序排列。取第 `min(n, ceil((n+1)q))` 个值，序号从 1 开始。没有同组历史则用 1。目标序号超出已有数据时使用样本最大值，并标记 `maximum_fallback`。全部使用整数和有理数计算，最后一次向上取整到卡纳秒。自适应选点和小样本条件下，这个分位数没有覆盖率保证。
3. [选择器](../scripts/switch_joint_rank.py)用调整后的筛选费用检查候选、短名单、两步后继、每卡秒通过概率和继续试验的门槛。成功只给一个胜者计完整正式测试。先选 i，失败再选 j 时须分别能负担 i 加 i 的验收，以及 i 加 j 加 j 的验收。预算不足时保留完整测试，查看 `screen_cost_risk.newly_excluded` 与 `minimum_deficit_ns`。
4. 发出的请求保存 `screen_cost_forecast_sha256`。入选候选的 `screen_cost_forecast` 记录原价、预留、分组和历史量。结账时仅按原始回执和实际占用扣款。启用效率目标后，`expected_total_card_seconds` 计入已经核对的独立诊断、中断及实际筛选追加费用。额外预留只约束未来，不会再次扣款。

## 正反例

在 `75be371ff` 上，已复核的前两轮报价各 87.04 卡秒，实际各 97.04 卡秒。中断复核后，余量约为 231195.65 卡秒。使用仓内原始 357 行、测试词表与合成租约，运行[回归案例](../tests/switch_extras/switch_screen_risk_cases.py)。

| 口径 | 固定报价 | 8000 基点预留 |
|---|---:|---:|
| 同一批三条回执低估次数 | 3 | 1 |
| 同一批三条回执低估累计卡秒 | 30 | 10 |
| 各自单独重跑时第三轮选择的 Prefill 分块 | 2048 | 4096 |
| 按各自合成回执结账后的四档缺口，卡纳秒 | 9999999996 | 0 |

前两行只比较相同的已执行选择。后两行重新创建两份独立策略和对应回执。选项不同后，不能用其中一项的真实回执推断另一项的性能。反例中两笔历史的费用倍数为 1000 和 1，下一笔实际与原报价均为 5 卡纳秒。取历史最大值会多留 4995 卡纳秒，导致一次本可执行的筛选被暂缓。费用不稳定或上下文变化时先检查这种误判。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_screen_risk_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_screen_reprofile_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_cost_risk_cases.py' -v
~~~

以上均为离线算法反例。不能据此推断某个分块在生产环境更快或实际节省了卡时。

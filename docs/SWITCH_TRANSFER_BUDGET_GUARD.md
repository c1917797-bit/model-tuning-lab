# 用相同卡时比较三种迁移预测

在同一段历史上，再检查[每种策略负迁移的实付卡时及占比](SWITCH_TRANSFER_COST_RISK.md)。预测误差只在同一目标配对比较。各自可评分样本集合不同，直接比较两组均值可能选错策略。

[联合时间留出](../scripts/switch_joint_holdout.py)可在同一段已审实验上比较零迁移、最近邻和校准先验。预算限制的是三种方法共享的历史评估样本。预测时只用实验及审核均早于目标实验日的来源。实际租约成本在预测完成并通过[成本核对](SWITCH_ACCOUNTING.md)后才进入预算计算。

~~~sh
python -B -X utf8 scripts/switch_joint_holdout.py --accounting PRIVATE/accounting.json --budget-card-ns 40000000000
python -B -X utf8 tests/switch_extras/switch_transfer_budget_guard_cases.py -v
~~~

Python 接口为 `holdout(root, accounting=bundle, budget_card_ns=40_000_000_000)`。上限是非负整数，40 卡秒对应 400 亿卡纳秒。原 `--cost` 仍为最低收益比例。需要混合流时按原约定提供 `--case`。只有提供预算上限才会增加 `budget` 字段。顶层 `strategies`、`common`、`trials` 保留全量口径，固定预算比较请读取 `budget.strategies` 和 `budget.common`。

## 为什么全量负迁移率会误导预算比较

在 `fb070fbaa` 上，用临时台账依次构造 A、B、C 三个目标，每条租约 20 卡秒。A 提供首次来源，B 成功，C 质量失败。原回放虽已核准各笔成本，但只给出全量统计。预算只有 40 卡秒时，C 尚未进入共同样本。

| 共同评估预算 | 已观察目标 | 最近邻和校准策略各自建议的尝试数 | 各自负迁移率 | 各自负迁移对应的租约成本 |
|---|---|---:|---:|---:|
| 40 卡秒 | A、B | 1 | 0/1 | 0 卡秒 |
| 60 卡秒 | A、B、C | 2 | 1/2 | 20 卡秒 |

零迁移对每个目标的预测收益固定为零，没有建议迁移，负迁移率为 `null`。C 计费并计入负迁移次数，输出不匹配使它不参与数值误差。以上数字仅为可复核的离线反例，未使用真实硬件测量。

## 预算和证据的边界

- [历史来源的有效期](SWITCH_TRANSFER_GUARD.md)可能早于报告日期结束。若一笔预测实际使用的训练来源、精确命中或否决记录没有进入已计费前缀，在该目标之前停止，标记 `unpaid_history`，并列出 `unpaid_history_ids`。此时全量报告仍展示当时的预测。不能把未核账的来源视作零成本，也不能把部分历史当作全部卡时。
- 当前核账只接收报告目标的租约。可用[日期反例](../tests/switch_extras/switch_transfer_dates_cases.py)复核此限制。假设来源 1 日完成、4 日到期，目标 4 日实验，报告截止到 12 日。单独提供目标的租约会停在 `unpaid_history`。在相同测试中将 `self.data.account(target)` 改为 `self.data.account(source, target)`，独立列出来源费用也会被拒绝，提示 `unknown or unreviewed joint experiment`。保留两份原件待核对，不能修改有效期让来源重新进入计分集。

- 先按实验日期、实验 ID 排序。每条已审核实验均按分配到释放的完整区间收取 `(release_ns − allocate_ns) × cards`。逐臂分配时累加全部区间，含预热。直接从同一份经核验的日志计算整数卡纳秒，避免浮点卡秒转回整数时跨越预算边界。测量窗口不能代替完整租约，也不另加一次。
- 共同样本包含冷启动、迁移策略弃权及失败记录，确保已使用的早期训练历史也被计费。下一笔超过余额或缺少可核验租约时停止。不会跳过中间实验去挑后面更便宜的样本。相同日期的实验不相互训练，编号顺序只用来确定截断位置。
- `stop` 区分无联合历史、历史结束、预算用尽、下一笔超额和缺失已审租约。结合 `first_excluded`、`charged_card_ns`、`spent_card_ns` 和 `remaining_card_ns` 可逐项复核截止点。没有共同标签时 `common.mae` 各项为空。遇到缺失租约时已计费的前缀依然可查，未观察部分的成本和表现未知。
- `attempt_card_ns` 和 `negative_transfer_card_ns` 分别统计建议尝试和其中负迁移的实验租约。它们都是共同开销的子集，不应跨策略相加。接入工时和卡时单列，只有相关样本非空且逐笔都有已核准完整工单，才合计 `onboarding_hours` 或 `attempt_onboarding_hours`。缺少任一工单时保留逐笔明细，总额为 `null`。

此回放用已知支出截断历史，不能预知下一次试验的费用。三种预测使用同一份历史，不能由此推出各自独立调度时的首达标成本、节省的卡时或未执行候选的收益。未经核验的实验不会进入历史，单独的提前中止租约也不能在本报告中代替有回执的实验。

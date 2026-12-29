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

## 已过期的历史来源如何计费

在 `761b8d821` 上，若来源 A 于 1 日完成、4 日到期，目标 B 于 4 日实验，报告截至 12 日，只提交 B 的账单会得到 `unpaid_history`，补交 A 又会得到 `unknown or unreviewed joint experiment`。现在先按[实验当天的可用性](SWITCH_TRANSFER_GUARD.md)冻结每份预测，再核验[同一成本包](SWITCH_ACCOUNTING.md)中的全部关联实验。A、B 各 20 卡秒时，40 卡秒可计入 B 一个目标。少 1 卡纳秒时，A 和 B 均不计入此前缀。缺少 A 的租约仍会停止。

1. 取每笔预测实际使用的候选、精确命中和否决记录的并集，分别见 `candidate_ids`、`exact_ids` 和 `blocked_by`。即使没有拟合，最近邻诊断仍使用候选。禁止仅按 `train_ids` 计费。参见[逐来源和逐笔费用核对](SWITCH_TRANSFER_ELIGIBILITY.md)。从并集中去掉已有的报告目标，剩余项记为 `history_only`。仅被过滤的无关来源不能凭费用包重回历史。成本审核不能重新开启推荐资格。
2. 依目标时间顺序，在首次用到某个来源时，将该目标与尚未支付的直接来源一起核账。只要有一份费用未核实，或整体超过余额，就在该目标之前停止。已经支付的来源、先前的目标、同一实验的多项否决均不重复收费。
3. 只有目标进入评分、分组、尝试和负迁移分母。来源开销计入共同预算，按首次使用的目标记录归属。缺少工单时保留未知，不能用零人时补齐。

| `budget` 字段 | 复核方法 |
|---|---|
| `charged_card_ns` | 所有已计入的实验号和整数卡纳秒。总和等于 `spent_card_ns` |
| `history_card_ns`、`history_first_used_by` | 仅作历史来源的费用子集和首次使用它的目标。不能再加到总费用上 |
| `target_spent_card_ns`、`history_spent_card_ns` | 两者相加等于总费用。每个分组维度内部的费用之和只等于目标费用 |
| `unpaid_history_ids`、`shortfall_card_ns` | 前者列出缺少可核验租约的来源，后者仅在 `insufficient_budget` 且已核清费用时给出新增缺口 |
| `history_onboarding_hours`、`target_onboarding_hours` | 分别计算完整的接入工单。共同的 `onboarding_hours` 覆盖两类已入账实验 |

## 预算和证据的边界

- 先按实验日期、实验 ID 排序。每条已审核实验均按分配到释放的完整区间收取 `(release_ns − allocate_ns) × cards`。逐臂分配时累加全部区间，含预热。直接从同一份经核验的日志计算整数卡纳秒，避免浮点卡秒转回整数时跨越预算边界。测量窗口不能代替完整租约，也不另加一次。
- 共同样本包含冷启动、迁移策略弃权及失败记录，确保已使用的早期训练历史也被计费。下一笔超过余额或缺少可核验租约时停止。不会跳过中间实验去挑后面更便宜的样本。相同日期的实验不相互训练，编号顺序只用来确定截断位置。
- `stop` 区分无联合历史、历史结束、预算用尽、下一组超额、缺失目标租约和缺失历史租约。结合 `first_excluded`、`charged_card_ns`、`spent_card_ns` 和 `remaining_card_ns` 可逐项复核截止点。没有共同标签时 `common.mae` 各项为空。遇到缺失租约时已计费的前缀依然可查，未观察部分的成本和表现未知。
- `attempt_card_ns` 和 `negative_transfer_card_ns` 分别统计建议尝试和其中负迁移的实验租约。它们都是共同开销的子集，不应跨策略相加。接入工时和卡时单列，只有相关样本非空且逐笔都有已核准完整工单，才合计 `onboarding_hours` 或 `attempt_onboarding_hours`。缺少任一工单时保留逐笔明细，总额为 `null`。

此回放用已知支出截断历史，不能预知下一次试验的费用。三种预测使用同一份历史，不能由此推出各自独立调度时的首达标成本、节省的卡时或未执行候选的收益。未经核验的实验不会进入历史，单独的提前中止租约也不能在本报告中代替有回执的实验。

## 复核首次使用与重复使用

~~~sh
python -B -X utf8 tests/switch_extras/switch_transfer_history_cost_cases.py -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_holdout_cases.py' -v
~~~

下列代码在仓库根目录运行，只使用临时合成台账。A 和 B 仅作来源，X、Y、Z 为目标。完整账单下，X 首次使用 A，累计 72 卡秒。Y 复用已付记录并引入 B，累计 192 卡秒。Z 只增加自身租约，累计 268 卡秒。穷举 32 种审核组合和 10 档预算，共 320 次核对，预测值应保持不变。

~~~python
import sys
import json
sys.path[:0] = ["scripts", "tests/switch_extras"]
from copy import deepcopy
from switch_holdout_cases import JointHoldout, digest
from switch_joint_holdout import _budget

f = JointHoldout()
try:
    f.setUp()
    ids = [f.add(i, k, implementation='active') for i, k in zip((1,2,3,4,6), 'AXBYZ')]
    a, x, b, y, z = ids
    ledger = json.loads(f.f.ledger.read_text())
    ledger[a]['review_by'] = '2026-11-05'
    ledger[b]['review_by'] = '2026-11-06'
    f.f.ledger.write_text(json.dumps(ledger))
    base = f.account(*reversed(ids))
    amounts = dict(zip(ids, (28,44,52,68,76)))
    for item in base['entries']:
        k = item['experiment_id']
        start, alloc, release, end = item['reservation']['events']
        release['ns'] = alloc['ns'] + amounts[k] * 10**9 // 4
        end['ns'] = release['ns'] + 1
        base['reviews'][k]['sha256'] = digest(item)
    groups = [(a,x), (b,y), (z,)]
    limits = [0] + [v * 10**9 + d for v in (72,192,268) for d in (-1,0,1)]
    checks = 0
    answers = None
    for mask in range(32):
        book = deepcopy(base)
        missing = {k for i,k in enumerate(ids) if mask & (1<<i)}
        for k in missing:
            book['reviews'][k]['state'] = 'pending'
        full = f.report(before='2026-11-13', accounting=book)
        scores = [t['predictions'] for t in full['trials']]
        if answers is None:
            answers = scores
        assert scores == answers
        for limit in limits:
            paid = _budget(full['trials'], book, limit, 0, full['history_only'])
            expected = {}
            n = 0
            for group in groups:
                nxt = {k:amounts[k]*10**9 for k in group}
                if missing.intersection(group) or sum(expected.values()) + sum(nxt.values()) > limit:
                    break
                expected.update(nxt)
                n += 1
            assert paid['targets'] == n and paid['charged_card_ns'] == expected
            assert paid['spent_card_ns'] == sum(expected.values())
            assert paid['remaining_card_ns'] == limit - sum(expected.values())
            checks += 1
    print(checks, 'prefix checks passed; all forecasts stable')
finally:
    f.doCleanups()
~~~

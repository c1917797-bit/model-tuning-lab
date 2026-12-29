# 在每次换模选点前留足四档性能测试费用

[维护者换模流程](../.agents/skills/ascend-inference-tuning-loop/SKILL.md)要求使用[原始 query_rewrite.jsonl](../benchmarks/query_rewrite/README.md)。固定 Batch 1、5、8、16 都要测。新模型优化版先与新模型原生版比，再与老模型最优版比。每组分别覆盖 320 行主测、37 行补测，独立计时。缺少任何一档都保留未验收状态。筛选、在线并发、Profiling 和质量评估各自保留原始记录。

## 为什么要在选点前复核

若筛选后独立复采中断，按[失败原件和独立释放记录逐笔扣费](SWITCH_REPROFILE_RECOVERY.md)。未审核时停在 `reprofile_review`，不能用早先的筛选流绕过待审状态。

在 `591a045eb` 上，筛选后的正式交接能核对额外占用，但下一次选点仍只使用筛选报价和回执下限。离线反例用同一份原文、测试词表、五个可行配置和合成时钟。两轮未达标后，每轮扣费下限均为 87.04 卡秒。下表模拟从 100 万卡秒的上限中继续选择 Prefill 分块大小，所有数字仅用于验证决策，不代表设备实测或推荐配置。

| 两轮后额外占用（卡秒） | 可用卡秒 | 下一步 |
|---:|---:|---|
| 0 | 999825.92 | 两步前瞻首选 2048 |
| 800000 | 199825.92 | 2048 的完整验收需要 231108.61 卡秒，改选 4096，完整验收约需 196994.95 卡秒，另付本轮筛选 |
| 810000 | 189825.92 | 保留完整测试计划，返回 `budget_review` |

上表采用两轮未达标程度不同的模拟回执，分别为 `(1.15, 1.4)` 和 `(1.15, 1.15)`。[原有的等幅失败回执](../tests/switch_extras/switch_screen_prefix_cases.py)仍单独核对。两轮均为 `(1.15, 1.3)` 时，2048 与 4096 的单步概率相同，[两步概率](SWITCH_ACQUISITION.md)也相同，优先选择完整验收报价较低的 4096。复核实际费用时仍须保留原始筛选的完整租约。

同一笔 80 万卡秒若由已复核的中断消耗，接下来也要重新选点，并扣一次尝试次数。中断不产生新的性能观测。当前测试还覆盖共享总额恰好够用和少一个卡纳秒的情况。

## 外部保留两份摘要

先运行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`。确认数据摘要与[四档协议](../benchmarks/query_rewrite/README.md)一致，按[正式预留](SWITCH_REWRITE_BUDGET.md)冻结每份计划和价格。以下文件均保存到仓库外的私有目录。默认关闭，命令只检查已有原件，不申请资源。

1. 预算登记方在选点前冻结 `header`，将其 [digest](../scripts/switch_trial.py) 写入案例顶层 `screen_allocation_sha256`。随后冻结策略。整个任务都使用同一份头部。
2. 每次回放携带由 `header`、`leases`、`screen_failures` 三个字段组成的完整 JSON，以及登记方独立保存的当前完整 JSON 的摘要。命令行的 `--screen-allocation-sha256` 随已结束的租约更新，和案例内固定的头部摘要分别核验。初始两个列表为空。
3. 每次完成筛选，在 `leases` 追加一项[逐次激活租约](SWITCH_SCREEN_LEASES.md)。每个已完成的回执对应一笔。单独复核每次激活的起止边界、请求完成时间、Rank、硬件与释放凭据。失败中断按[任务清单](SWITCH_REWRITE_TASK.md)追加到 `screen_failures`，绑定当时的原始请求摘要、释放和独立复核。复核通过后才能重试。没有完整账本不得猜测余额。
4. 保留每次受理的请求和报告。请求中的 `screen_prefix_sha256` 只绑定当时已结账的前序记录。后到的租约可以改变下一步，不能更改已执行的候选。每次回放重新验证旧请求，直至最后一笔。

| 头部字段 | 约束 |
|---|---|
| `schema` | `switch-screen-allocation/v1` |
| `allocation_sha256`、`hardware_sha256`、`clock_sha256` | 独立分配、同一硬件及单调时钟的标识，与最终清单一致 |
| `limit_ns` | 任务共享上限，正整数卡纳秒，含诊断和正式测试 |
| `rewrite_reserves_sha256` | 与案例中冻结的四档预留一致 |
| `diagnostic_sha256` | 无先前独立诊断时为 `null`，否则绑定包含前序尝试的诊断或经复核失败的摘要 |
| `diagnostic_review_sha256` | 仅当最后一轮独立诊断失败且已复核时必填。用 [profile-usage --reviewed](SWITCH_DIAGNOSTIC_REVIEW.md) 核对完整复核记录，其余情况省略 |

~~~sh
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --rewrite-reserves ../private/reserves.json --screen-allocation ../private/closed.json --screen-allocation-sha256 CURRENT_DIGEST --out ../private/round-0
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --rewrite-reserves ../private/reserves.json --screen-allocation ../private/closed-1.json --screen-allocation-sha256 NEXT_DIGEST --receipt ../private/stream-0.json --out ../private/round-1
~~~

多笔回执按顺序重复 `--receipt`。复查原目录时以 `--replay` 代替 `--out`。如果案例以 `rewrite_profile_sha256` 绑定独立诊断，第二个位置参数须为该诊断目录。其余独立诊断用 `--screen-diagnostic DIR` 传入。按需传入本地 `--model`。原件必须已释放、复核完成且在筛选前结束。已失败的单独诊断可计费，不能作为优化信号。

## 计费和交接

- [选点器](../scripts/switch_joint_rank.py)从已核验的回执重算每步筛选下限。每步按该下限与实际租约取大值，再加上中断占用。先取筛选子额度与扣过独立诊断的共享余额两者中较小者，再减筛选累计。当前额度同时约束首步和失败后的可选后继。只给胜出的一个候选预留两组完整对照。
- `screen_budget.spent_ns` 保存原筛选下限之和。绑定后读取 `settlement.settled_spent_ns` 和 `remaining_ns`。中断和额外费用已包含在结算值中。保留早期记录的原口径，未绑定的旧回放不会得到已结账标记。
- [试验入口](../scripts/switch_joint.py)仅在另有授权时由运行方提供 `settle_screen(request, receipt)`，返回只追加本轮一笔的新账本和独立摘要。失败后保留原始记录，不能继续复采。额外[独立复采](SWITCH_SCREEN_REPROFILE.md)需要正报价、充足余额和 `settle_reprofile(request, paired_receipt)`。后续用 `paired.json` 和附有复采租约的账本回放。
- 选中后用原始已结账列表生成 `--screen-ledger`，绑定最终决策和胜出计划。将中断列表原样填入 `--task-manifest`。按[整项流程](SWITCH_REWRITE_TASK.md)给 `budget` 或 `report` 附上同一任务的全部原件，正式上限填交接的 `remaining_ns`。再次验证所有前序摘要，不重复扣除已结清的筛选费用。封账时另按[任务时间线](SWITCH_TASK_TIMELINE.md)逐笔复核。
- 摘要只能比较给定文件。未登记的执行、凭据来源和实际资源使用须独立审计。默认只计算已有费用。另可[评估下一次筛选的费用风险](SWITCH_SCREEN_RISK.md)。未知中断和费率变化仍须外部控制。合成时钟、筛选结果或已核对的任务账本均不能证明模型性能、精度或人工工时。

## 离线复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_query_rewrite_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_screen*_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_task_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_task_timeline_cases.py'
~~~

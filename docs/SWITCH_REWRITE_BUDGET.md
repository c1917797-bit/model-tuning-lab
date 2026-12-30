# 用固定批量验收成本约束换模选点

需要复用[上次四档回退记录](SWITCH_REWRITE_HISTORY.md)时，建报价册用 `reserves --history` 附独立复核。筛选后 `budget`、`report` 均用 `--history-reserves` 交回同一份私有报价册，核对已用过的执行标识。上次任务的费用只列作历史信息，不重复计费。

原始 [query_rewrite.jsonl](../benchmarks/query_rewrite/README.md) 是换模性能验收的必测输入。新模型优化版先与新模型原生版配对，通过后再与老模型最优版配对。每一组分别保留固定 Batch 1、5、8、16 的主测和补测。每档每臂按原顺序执行 320 行和余下 37 行。尾批补位占用资源，计费时保留，统计独立样本时剔除。并发、精度与插件回退分别验收。

## 先看哪一步能承担完整费用

逐段复核 `cost_variance`。完整四段的净误差接近零，也可能在第一段完成后无力承担剩余三段。离线选点可用 [`--reserve-history --before`](SWITCH_REWRITE_RESERVE.md) 纳入同一计划上次遇到的资金缺口。该预留只约束选点和交接，结算仍按已用租约和未执行部分的原报价。

用同一笔额度做筛选和正式测量时，在生成第一份请求前[冻结任务头部和筛选账本](SWITCH_SCREEN_PREFIX.md)。每轮重算剩余额度，再选择候选。以下未附筛选账本的例子只演示报价与回放下限。带有 `screen_allocation_sha256` 的案例需要同时提供已核对的完整历史和独立摘要。

下文不带资源清单的示例仅核对正式子账。启动下一段须按[整项卡时流程](SWITCH_REWRITE_TASK.md)提供 `--task-manifest`、`--task-sha256` 和所有实际使用的阶段记录。经过筛选时附 `--screen-ledger`。只有完整复核才能同时判断阶段和总额度。正式引擎缺件时返回 `task_unverified`。

有筛选或诊断时，执行[跨用途核对](SWITCH_REWRITE_SEPARATION.md)。从第一笔正式预留开始保留同一份决策和诊断摘要。用过独立诊断的正式引擎账本须为每笔成功和失败租约附独立的 `release_sha256`。复用同一凭据或同设备租约重叠会拒绝整份核账。

1. 在本地运行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`。按[预检](SWITCH_REWRITE_PREFLIGHT.md)冻结逐请求 token、模型、词表、三臂运行身份、硬件和配置。每个要进入筛选的配置准备一份独立的 `checked.json`。缺少原始文件、生产分词器、权重或布局证明时，保留缺件状态。
2. 按[估价说明](SWITCH_REWRITE_COST.md)为每份计划建立对应的 `price.json`。逐档填写保守吞吐、加载、回收、整批开销和启用 MTP 时的代价。费率必须有适用条件，不能把候选的预测提速当成保底吞吐。统一保留两个对照臂的费率与身份，优化臂可分别定价。变更配置必须更新运行摘要。涉及 Monkeypatch 时一并绑定候选的 `operator_sha256`。
3. 在仓外私有目录准备文件。以下命令使用示例路径，所有输出路径须为新路径。预估和回放均不会激活设备。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite reserves --entry ../private/a-checked.json ../private/a-price.json --entry ../private/b-checked.json ../private/b-price.json --out ../private/reserves.json
~~~

将命令打印的 `rewrite_reserves_sha256` 固定到案例顶层。摘要按仓库 `switch_trial.digest` 计算，覆盖计划、报价、重算结果和实现版本。报价册包含逐条输入摘要，仅保存到私有目录。另在案例的 `price` 设置筛选用的 `prefill_tps`、`decode_tps`、`setup_s` 和总额度 `card_seconds`，复采另填 `reprofile_s`。筛选臂与完整验证的开销分开核算。需要提高单位卡时的筛选成功概率时，给策略设置 `objective = pass_probability_per_card_second`。完成案例后再冻结策略与接入证据。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --rewrite-reserves ../private/reserves.json --out ../private/round-0
~~~

以上是普通配置案例的最小命令。使用[换模入口](SWITCH_JOINT.md)时保留原来的新旧模型目录、实现清单、基线及策略参数。每轮追加原始筛选 `--receipt`，回放把 `--out` 改为 `--replay`，其余参数不变。调用 Python 的 `trial` 或 `collect` 时将相同对象作为 `rewrite_reserves` 传入。

缺报价的候选被搁置。摘要不符、前后使用不同原生配置、换了对照费率或改动制品时，停止并重建。服务范围还要有两套完整制品和匹配的原生运行身份。未使用报价册的通用离线探索仍可运行，不能据此认定已为换模验收留足费用。

## 选点与反馈

用 B 表示扣除[筛选历史](SWITCH_SCREEN_USAGE.md)后的余额，Sᵢ 是筛选费用，Vᵢ 是该配置两阶段全量验证费用。硬约束以整数卡纳秒计算，十亿卡纳秒为一卡秒。

| 可能发生的路径 | 需要的余额 |
|---|---|
| 先选 i，命中后做两阶段验证 | Sᵢ + Vᵢ ≤ B |
| i 未命中，再选 j 并验证 j | Sᵢ + Sⱼ + Vⱼ ≤ B |

所有首选都需能独立完成。第二步只在首步未命中时启动。由此 i 后可选 j，反过来可能没有足够余额。进入前瞻的 12 个候选中保留便宜的完整路径和可行的首步。冷启动优先保留重试机会，已有正向迁移证据时按原来的可信度排序。

有两次以上观测时，复用多任务 GP 对每个首步抽样。在单位卡时目标下，对每个未命中的样本比较停止和后继 j 的净值 `pⱼ − λ(Sⱼ + pⱼVⱼ)`，其中 pⱼ 是条件筛选通过率。用 Dinkelbach 迭代更新 λ 为策略总通过率除以期望耗时。首步耗时包含 `Sᵢ + pᵢVᵢ`，后继费用只在首步失败且选择继续时计入。这里预测的是筛选通过概率，四档性能和模型质量仍需独立验收。超预算、质量失败或额度用完都会保留观测。切换对照后仍要携带已用次数、失败配置和剩余额度。

## 从筛选结果到四份回执

只有 `decision.action = screening_pass` 且 `rewrite_validation.deficit_ns = 0` 才能交接。重放原始筛选记录，核对返回的候选和费用。使用 `decision.json` 的 `decision.screen_budget.remaining_ns` 作为下文的 `LIMIT_NS`，每次都传同一份筛选余额。把文件名换成胜出配置对应的计划和价格。省略 `--decision` 仅用于独立预算核对。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite budget ../private/a-checked.json ../private/a-price.json --decision ../private/winner/decision.json --limit-ns LIMIT_NS --out ../private/budget-0.json
python -B -X utf8 scripts/switch_loop.py joint rewrite budget ../private/a-checked.json ../private/a-price.json --decision ../private/winner/decision.json --limit-ns LIMIT_NS --receipt ../private/front.json --receipt ../private/front-tail.json --ledger ../private/leases-2.json --previous ../private/leases-1.json --out ../private/budget-2.json
~~~

按新模型主测、补测、换代主测、补测的顺序，每次追加一份原始回执，传入从开始至今的[已关闭租约](SWITCH_REWRITE_USAGE.md)。首次传总账，追加时带独立保存的旧账。每次从头核验，不允许改写已封账记录。上层应保留原始签收、账本来源及摘要。若跨阶段共用未关闭的租约，就不能在该阶段边界做封账复核。

- `paid_ns` 是完整已交前缀的成本，`outstanding_ns` 只包含尚未执行的部分。两者合计超过额度时 `shortfall_ns` 给出缺口，已超支额见 `overrun_ns`。不可在扣除前缀后再传缩水的额度。
- 单纯主测性能回退仍需保留新模型补测。输出无效、跨回执漂移、触顶或预算不足时停止。主测不通过时不能进入老模型对照。四份收齐后按[指标与验收](SWITCH_REWRITE_METRICS.md)分别执行两次 `joint rewrite report`。不能用筛选回执、预算文件或估价代替。
- `eligible_for_review` 只表示存在下一步可供审核。经独立授权的调用方可用 `switch_rewrite_budget.collect_next` 向既有引擎传递一次采集请求。它不负责分配卡、审查授权、强制终止超时租约或验证账本签发方。运行中止、缺失回执、额外占卡等成本必须独立核对，在缺口解决前暂停。计时和租约均不能单独作为服务质量、生产收益或工时证据。

## 未收齐回执就发生中止

一旦产生已关闭的失败租约，先保存[失败账本](SWITCH_REWRITE_ABORT.md)。只给前面已完成的部分提交 `--receipt` 和 `--ledger`，可从零份回执开始。每次传入累计 `--failures failures.json`。复核和续账时同时传入独立保留的 `--previous-failures old-failures.json` 和 `--previous-account old-budget.json`，禁止覆盖原文件。成功部分扩展时照常使用 `--previous` 绑定旧成功账。成功部分未变时，使用原成功账，不再传同一份给 `--previous`。

`paid_ns` 等于 `completed_ns + failure_ns`。失败不推进成功回执数，下一段仍按整段预留。引用旧预算后，`incremental_paid_ns` 表示本次增加的卡时。尚未复核时 `failure_review` 会阻止继续。仅补录复核不会重复收费，`retry_authorized` 始终为假。若原始租约未关闭、时钟不能互认或独立保管的旧记录缺失，先停排并核实。离线文件无法发现上游从未提交的租约。

## 离线复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_rewrite_budget_cases -k switch_rewrite_usage_cases -k switch_rewrite_cost_cases -k switch_screen_usage_cases -k switch_screen_budget_cases -k switch_rebase_cases
~~~

[联测](../tests/switch_extras/switch_rewrite_budget_cases.py)使用仓内原始语料、本地字节词表、极小测试权重及合成时钟。默认一轮预热、三轮重复，四份回执累计 128 次臂激活、7,952 组、23,120 个请求位置，含 272 个补位。三项可变配置里只有两项有报价，第三项被搁置。测试分别覆盖余额低 1 卡纳秒、旧账被改、胜出者被换、补测缺失、主测性能回退和欠费。测试词表与合成时钟不用于生产估价。

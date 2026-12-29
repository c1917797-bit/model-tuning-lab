# 在同一笔卡时内完成一次换模验收

如有[复采中断](SWITCH_REPROFILE_RECOVERY.md)，对应的筛选租约还需保留 `reprofile_failures`。每次失败在任务清单中各占一段独立的 `purpose=screen` 租约，顺序为筛选、各次失败、最终成功复采（如有）。失败实付在正常计费下限之外逐笔追加，不得用成功尝试覆盖。最后一次复核完成前不能进入正式验收。

若筛选后进行了[独立复采](SWITCH_SCREEN_REPROFILE.md)，`screen-ledger` 中该步保留嵌套的 `reprofile`。任务清单则按时间顺序增加一条 `purpose=screen` 的独立区间，与原筛选区间各自登记租用和释放。区间之间未租卡的空档不计入费用。将两段实际占用相加，再与单步计费下限取大值。不得漏登第二段或重复追加报价。

正式验收开始前，先核对调优筛选、独立 Profiling、失败消耗和剩余四份回执能否同时放进额度。固定 Batch 1、5、8、16 均使用[原始 query_rewrite.jsonl](../benchmarks/query_rewrite/README.md)，每阶段每臂每档均为 320 行主测、37 行补测，补位另外计费。预算不足时保留完整计划和缺口。

## 一次失败如何影响后续验收

如果要从筛选第一步就考虑这些费用，先[冻结共享额度并逐次重算](SWITCH_SCREEN_PREFIX.md)。已结账的筛选交接必须提供整项清单，含全部原始中断记录。此时 `previously_debited_screen_ns` 包含已核对的额外费用与中断占用，`additional_screen_ns` 为零。任务结束时可传入 `--task-journal`、`--task-clock` 和 `--task-clock-sha256` [逐笔核对](SWITCH_TASK_TIMELINE.md)。已封账的未完成任务保留 `task_closed`，不得继续执行下一段。

在 `fb070fbaa` 上，若正式四份回执预留刚好用满总额，中途失败的独立采样只参与凭据去重，正式预算仍显示可容纳全套回执。用原始请求、测试词表、模拟的 6 卡租约和合成时钟复现如下。

| 数值 | 卡纳秒 | 口径 |
|---|---:|---|
| 任务上限 | 211775120000000 | 本例同时作为正式测试上限 |
| 四份回执预留 | 211775120000000 | 当前尚未执行任何正式计时 |
| 诊断租约占用 | 126 | 6 张卡各 21 纳秒，仅用于检查区间算术 |
| 诊断计费 | 46485600000 | 本次已经开始的激活按冻结报价保留最低费用 |
| 剩余可用 | 211728634400000 | 从任务上限扣除一次诊断费用 |
| 整体缺口 | 46485600000 | 仅看正式子账的缺口仍为 0 |

以上数值不表示任何真实硬件的速度或卡时。完整的[回归测试](../tests/switch_extras/switch_rewrite_task_cases.py)还覆盖中止后复核、独立重采、联合筛选与主测四笔租约。模拟计算热点下，候选分块 8192 在单步预算 16384 时因整批首步不足被拒。将单步预算改为 32768 后重新预检并重建报价，再进入对照。不能把该配置用于推断生产分词器的成本或实际收益。

## 先取得独立的资源清单

由掌握全部分配记录的资源管理方在每次封账后保留完整清单及其摘要。不要从提交给验收器的几份回执反推“完整清单”，否则漏掉一整笔任务时没有独立依据。每次传入仓外私有文件，先复核原始联合决策、诊断、成功及失败账本，外部独立保留各版原件。摘要一律指 `switch_trial.digest` 的规范 JSON 对象摘要。文件空白与换行不参与计算。数据集本身仍按原始字节核对。

| `switch-rewrite-task/v1` 清单字段 | 来源 |
|---|---|
| `schema`、`allocation_sha256` | 上述版本和已审资源额度凭据，分配身份独立于任何一次租约 |
| `plan_sha256`、`price_sha256` | 本次获选的完整预检计划及正式报价 |
| `hardware_sha256`、`clock_sha256` | 同一物理资源身份和同一单调时钟来源，不能拼接不同进程重置后的计时 |
| `limit_ns`、`benchmark_limit_ns` | 整项上限及正式子账冻结额度。后者等于命令行 `--limit-ns`，有筛选时必须是原决策中扣过筛选的余额 |
| `decision_sha256`、`screen_ledger_sha256` | 独立重放后的完整获选决策和[已完成筛选的资源账本](SWITCH_SCREEN_LEASES.md)，无筛选时两者均为 null |
| `diagnostic_sha256` | [独立采样](SWITCH_REWRITE_SEPARATION.md)的完整包摘要或中止尝试摘要，无采样时为 null |
| `diagnostic_review_sha256` | 仅当最后一次诊断失败且已复核时必填。与筛选额度中的[完整复核摘要](SWITCH_DIAGNOSTIC_REVIEW.md)相同，其他情况省略 |
| `ledger_sha256`、`failures_sha256` | 截至本次核账的累计正式成功及失败账本摘要。尚无对应记录时分别为 null |
| `leases` | 按开始时间排序的全部已关闭租约，无记录时为空数组 |
| `screen_failures` | 最终完成的筛选步骤之前，独立复核过的中断尝试。无中断时为空数组 |

每条 `leases` 包含 `purpose`、`lease_sha256`、`release_sha256`、`start_ns`、`end_ns`、`devices`。用途为 `diagnostic`、`screen`、`screen_failure`、`benchmark` 或 `failure`，分别对应完整及失败诊断、已完成筛选、未完成筛选、正式成功、正式中止。全部原账均须带唯一的租约和释放凭据。相邻区间可首尾相接，不能重叠。为选点提供依据的诊断必须在相应筛选之前结束。先完成筛选及诊断，再开始正式验收。遇到额外占用、不可比时钟或不支持的混用方式，暂停核账并核查原始记录。

每条 `screen_failures` 复用该笔租约除 `purpose` 外的五个字段。增加从零起的 `step`、该步完整请求的 `request_sha256`、独立的 `failure_sha256`、`reason`、`sample_proofs`、`review_sha256` 及 `reviewed_ns`。所有已产生的动态样本和 Rank 凭据逐一列入 `sample_proofs`，激活前即中止可为空。原因取 `timeout`、`oom`、`activation`、`engine`、`interrupted`、`release` 或 `aborted`。核验先释放、后复核、再独立获准重试的时序。未取得决策的中止筛选无法办理正式交接，保留原始账本待复核。

## 从总账到下一步

以下命令只回放本地原件。替换示例路径和大写占位符。没有某种活动时省略对应参数，清单中仍需注明空值。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite budget checked.json price.json --limit-ns BENCHMARK_NS --decision winner/decision.json --screen-ledger screens.json --diagnostic profiles/pass2 --task-manifest task-0.json --task-sha256 PIN_0 --out budget-0.json
python -B -X utf8 scripts/switch_loop.py joint rewrite budget checked.json price.json --limit-ns BENCHMARK_NS --decision winner/decision.json --screen-ledger screens.json --diagnostic profiles/pass2 --task-manifest task-1.json --task-sha256 PIN_1 --receipt first.json --ledger leases-1.json --previous-account budget-0.json --out budget-1.json
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json first.json first-tail.json --price price.json --limit-ns BENCHMARK_NS --decision winner/decision.json --screen-ledger screens.json --diagnostic profiles/pass2 --task-manifest task-2.json --task-sha256 PIN_2 --ledger leases-2.json
~~~

继续逐份执行 [budget 续账](SWITCH_REWRITE_BUDGET.md)，每次包含全部已有回执、当前清单和匹配摘要。成功账扩展时携带 `--previous` 及上次成功账。失败账按原有规则传入 `--failures`、`--previous-failures`。续账始终保存并传入 `--previous-account`，禁止改动额度、任务身份、既有租约和已核对的筛选记录。换代阶段用 `--prior first.json --prior-coverage first-tail.json` 携带前两份回执，按同样方式传入四份对应的总账。

- `task.actual_ns` 是逐笔时长乘预留卡数的和，含闲置、预热、释放和失败。筛选每步按已扣费用与实际租约较大者计入，诊断沿用含前次失败的累计收费，正式按完整租约计入。`task.charged_ns` 与实际值是两个口径，不能相加。
- 总账先扣全部准备费用。筛选交接的余额只追加超出已扣金额的部分和中断的租约。取两个剩余额度中较小者，再扣除已完成的正式租约并预留剩余部分。保留各阶段细目、总额和当下缺口。后续低成本运行不能掩盖以前启动时的不足。
- `benchmark_shortfall_ns` 只看正式子账。`shortfall_ns` 为当前、启动时和独立诊断各项缺口的最大值。各额度独立生效，不能拿其他额度的余额抵销。检查 `reasons` 及 `task` 中各项明细。额度足够仍须通过输出、复核和设备授权检查。
- 仅有正式回执仍可复算性能。正式引擎缺少整项核账时，禁止 `collect_next` 启动下一段，`report.ready_for_old_best` 保持为假。回放夹具永不授予设备权限。预算审核和账本不能验证签发方身份，无法识别资源管理方本身漏登的活动，不能替代[全任务日志](../scripts/task_cost.py)、实际人工工时与服务质量证据。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_task_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_screen_leases_cases.py' -v
~~~

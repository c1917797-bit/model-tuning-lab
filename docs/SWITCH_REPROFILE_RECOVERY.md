# 复采中断后如何查账和恢复

已绑定[筛选账本](SWITCH_SCREEN_PREFIX.md)的任务，在筛选释放后可能还要做一次[独立复采](SWITCH_SCREEN_REPROFILE.md)。导出、释放、配对或归因失败时，保留已经生成的文件，先核对占用和责任边界。以下步骤只读原件并生成私有回放输入，不授权设备访问。

## 在换模周期中接续

[换模周期](../scripts/switch_cycle_engine.py)调用[恢复校验](../scripts/switch_cycle_recovery.py)，只对当前宿主已确认结清的独立复采生效。筛选流、开始记录、失败原件、Rank 和引擎退出记录、计量器关闭的最后一笔租约必须相符。单独的 `released=true` 不足以恢复。缺少任何必要证明时保留中断状态，核实资源后再处理。

1. 运行返回 `action=reprofile_review` 时，调度方独立保存 `screen_sha256`、`reprofile_failure` 和结算摘要。核对该次尝试的 `attempt_sha256`、原请求、阶段、释放时间、失败次数与累计 `failed_card_ns`。此时没有下一项派发请求。仅查看时沿用原工单、初始空账本与研究目录，传入 `expected_sha256` 和 `max_trials=0`。
2. 需要补采时，独立复核人按下文生成四字段 `review`，指定 `allow_retry=true`。使用原计量时钟，复核时间须晚于本次真实释放且不得在未来。调度方重新核实现场独占、剩余预算、硬截止和审批。只在这些条件满足后向原宿主传入下列选项。没有重试批准时保留失败记录，不能用新研究编号绕过待审状态。
3. 每次重试使用新的 `run_id` 和同阶段的独立目录，例如 `trial-0000.reprofile-0001`。原始结果留在 `trial-0000`。重试同样可能失败，每次都要单独复核，旧批准无效。成功后仍只有一个筛选观测，失败开销逐笔保留。历史回放不再次执行计算。

~~~python
# failed 取自上次返回。review 和 review_pin 由独立复核方提供。
retry_options = dict(
    expected_sha256=failed["screen_sha256"],
    reprofile_review=(review, review_pin),
    max_trials=1,
    max_sections=0,
)
~~~

`max_trials=1` 在这次接续中只允许一次补采。周期会重算原始选择与预算，保留正式验证的费用，再申请独立的 `reprofile_only` 授权。授权不允许再发筛选请求。若本次进程在完成失败登记前异常退出，不自动接管遗留租约。下面的单独查账流程仍可用于诊断。

## 周期日志晚于宿主结账时

先以 `max_trials=0, max_sections=0` 查看周期头，与调度方单独保存的账本、授权、工单和退出审计逐项比对。只读查看不补登记。确认完整释放、同一份有效分配和未变化的最新头后，使用相同参数、`expected_sha256`、`max_trials=1, max_sections=0` 恢复已确认中断的末项。不要将这组可执行参数传给尚未开始的普通任务。先处理历史账，再决定是否申请下一次运行。

| 中断位置 | 恢复所需原件与返回值 |
|---|---|
| 基线已付，日志止于 `baseline_started` | 复核第一笔费用、原批准、采集回执和各 Rank 导出。返回 `baseline_recovered`。基线需要独立源码归因时保留中断，交由审核方核实原始事件。 |
| 失败复采已付，登记或日志写入前停机 | [恢复模块](../scripts/switch_ascend_resume.py)核对最后一笔占用、原筛选、失败记录、释放事件与时钟。补齐待审记录后返回 `reprofile_review`，当次不执行补采。 |
| 补采审批已存，写入 `reprofile_retry` 前后停机 | 只有审批与最新账本相符、无尝试标记和目录、没有未释放资源时才允许接续。再次传入原始独立复核材料、相同超时与当前周期头。宿主复查授权有效期和余额，沿用同一未消费的运行编号。已启动过的尝试不得套用此路径。 |
| 已成功配对，登记或 `result` 写入前停机 | [成功复采复核](../scripts/switch_ascend_profile_settlement.py)先只读对账，按原负载重算报价、筛选归因、原始采集与下一步决策。核对通过后补登记，返回 `reprofile_recovered`。保留所有历史失败，下一次调用再做选点。 |

发生状态冲突、活动锁、缺少原始证据或释放不完整时保留中断并单独核账。恢复流程不重新结算已关闭的占用，不将失败的导出计入成功。没有配对和完整失败记录的孤立筛选流仍须人工复核。代码或控制器身份变化时用原提交回放旧记录，新试验重建工单、报价与审批，禁止复制旧授权。

## 先辨认现有记录

| 目录中已有的记录 | 下一步 |
|---|---|
| `reprofile-review.json` | 检查原因。若未启动复采且生成了 `screened.json`，使用该文件。普通未绑定流程继续使用原有原件。 |
| `stream.json` 中含 `reprofile_pending` | 这份原始筛选流尚不能作独立结账凭证。禁止删去标记继续使用。 |
| `reprofile-start.json`、`reprofile-incident.json` | 对照分配方留存的摘要与[复采失败原件](SWITCH_REPROFILE_INCIDENT.md)。采集器有输出时保留 `after/receipt.json` 和原始目录。按下文登记。 |
| `paired.json` 已写入，结账失败 | 单独核实这次实际完成的复采及其租约。用原配对回执重放，不能再算成一次中断，也不要重复采集。 |
| 进程意外终止，缺少失败原件或独立释放证明 | 余额未知。冻结恢复，保留开始凭证、原目录和资源管理方的记录，人工复核。禁止补造回执。 |

## 先登记已经释放的费用

保留上一次完整的 `allocation.json`。首次中断使用筛选结束后的账本。重试中断时使用已包含前次失败和复核的账本。命令行的外部摘要由资源管理方独立保存，均使用 [switch_trial.digest](../scripts/switch_trial.py)。原始业务内容、租约、运行目录和生成的所有文件留在仓外。

资源管理方提供 `closed.json`，严格包含下表字段。缺少任意一项都不能核算。

| 字段 | 约束 |
|---|---|
| `incident_sha256` | 取失败原件中同名字段。覆盖该次请求、运行、阶段和原始筛选流 |
| `prior_sha256` | 同一次开始记录的 `source_sha256`，绑定已结清的前序筛选和失败历史 |
| `lease_sha256`、`release_sha256` | 独立分配、释放凭据。采集器显示已退出也必须核对。若自动释放失败，只能在资源管理方确认实际释放后登记 |
| `hardware_sha256`、`clock_sha256` | 与所属筛选一致 |
| `start_ns`、`end_ns`、`devices` | 同一单调时钟上的整数区间和预留卡数。起点不早于筛选释放，重试严格晚于前次复核，卡数匹配候选臂 |

~~~sh
python -B -X utf8 scripts/switch_loop.py joint recover-reprofile ../private/broken --screen-allocation ../private/closed-screen.json --screen-allocation-sha256 PRIOR_PIN --closed ../private/closed.json --closed-sha256 CLOSED_PIN --out ../private/pending
~~~

命令返回 `attempt_sha256`，在新目录保存 `allocation.json` 和 `recovered.json`。登记方需独立核对新账本摘要。用原案例、策略、报价册、诊断和依次排列的先前 `--receipt` 做 [joint plan](SWITCH_JOINT.md) 回放。本次只用 `recovered.json` 替代该步原件，不能把同一次筛选追加两次。完整重放才核验整个历史、余量和审批状态。未审核时，结果为 `reprofile_review`，无下一项请求，不得启动正式验收。

## 复核后再选择下一步

复核人对照原始记录和释放凭证，提供四字段 `review.json`。其中 `attempt_sha256` 绑定前一步闭合的具体失败，`review_sha256` 标识独立复核，`reviewed_ns` 必须严格晚于释放，`allow_retry` 是布尔值。关闭重试时仍可保留原筛选结果，不能据此宣称瓶颈已经消除。

从相同的原始输入重新生成审核后的版本。保留待审版本，不覆盖旧目录。这里传入的是该次中断以前的账本，不是已追加同一笔扣费的待审账本。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint recover-reprofile ../private/broken --screen-allocation ../private/closed-screen.json --screen-allocation-sha256 PRIOR_PIN --closed ../private/closed.json --closed-sha256 CLOSED_PIN --review ../private/review.json --review-sha256 REVIEW_PIN --out ../private/reviewed
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --policy ../private/policy.json --rewrite-reserves ../private/reserves.json --screen-allocation ../private/reviewed/allocation.json --screen-allocation-sha256 REVIEWED_LEDGER_PIN --receipt ../private/reviewed/recovered.json --screen-cost-audit-bp 8000 --out ../private/replay
~~~

示例只含第一笔筛选。有多次筛选时先传所有较早回执。恢复后仍要检查 `budget_review`、质量和[四档原始测试](../benchmarks/query_rewrite/README.md)要求。独立复核和设备授权分别执行。

若 `allow_retry=true` 且另获明确授权，调用方可用 `switch_joint.trial(..., resume_reprofile=True)` 单独重试最后一次复采。传入上述完整的 `history`、账本及摘要、相同阶段、全新运行编号、新输出目录、持久化 `attempt_dir`、独立的 `settle_reprofile`。省略 `settle_screen`。保留原基线、原策略和回调签名。流程不再调用筛选引擎。独占标记按请求和已复核次数写入，不能通过更换目录或删除标记重复重试。每次失败都要保留新原件并再次登记、复核。

## 费用口径和边界

单步结算额为原计费下限与正常筛选加成功复采占用两者的较大值，再加所有失败复采实付。各次占用只按各自卡数乘实际租用区间计费，间隔不计费。失败未改变原始筛选样本数。把 `reprofile_failures` 列表原样保留在对应筛选租约内，[任务清单](SWITCH_REWRITE_TASK.md)则按时间顺序为每次失败登记独立 `purpose=screen` 租约。缺项、重复、重叠、早于复核的执行或变更历史都不能交接。已经付过的费用不会在交接时再次扣除。

`settlement.reprofile_failed_ns` 逐步列出失败费用。计算[筛选成本变化](SWITCH_COST_REGIME.md)时单列这部分，费用预测的训练和误差只使用正常费用。可付性复核使用完整实付额。无法从本地摘要发现签发方漏登的尝试，权限、时钟、设备释放和硬超时仍由实际运行方负责。

## 离线复现

[周期用例](../tests/switch_extras/switch_profile_cycle_cases.py)以四个合成 Rank 和本地单调时钟复现了一个漏记问题。原流程中，基线、筛选、失败复采均已结账，失败历史条数仍为零。重启只显示 `interrupted`。修复后，先让两个副本在 Decode 步错位，连续两次保留已释放的失败，再分别复核并单独重采。最终应有基线一笔、筛选一笔、失败复采两笔、成功复采一笔。原筛选结果只有一份。修改旧审批、尝试标记或失败记录后，不能恢复或复用后续成功结果。

用原代码版本回放原档案。若要回退控制器，先停止本次派发并验证本次资源释放。保留全部账本和失败原件，恢复对应的控制器与独立签发的审批。不同实现的周期记录不可混用，不能删除费用后重新发起筛选。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_reprofile_*cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_profile_cycle_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_settlement_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_replica_profile_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_screen_risk_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_cost_regime_cases.py' -v
~~~

[恢复案例](../tests/switch_extras/switch_reprofile_recovery_cases.py)在虚拟四 Rank 上模拟导出失败。原筛选 40000 卡秒，失败占用 8 卡秒，审核后单独复采再用 4 卡秒。最终仅一份筛选观测，三笔租约共计 40012 卡秒。另测两次连续中断和账本漏项。以上为合成时钟，不代表真机性能、可节约卡时或服务质量。

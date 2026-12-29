# 复采中断后如何查账和恢复

已绑定[筛选账本](SWITCH_SCREEN_PREFIX.md)的任务，在筛选释放后可能还要做一次[独立复采](SWITCH_SCREEN_REPROFILE.md)。导出、释放、配对或归因失败时，保留已经生成的文件，先核对占用和责任边界。以下步骤只读原件并生成私有回放输入，不授权设备访问。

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

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_reprofile_*cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_screen_risk_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_cost_regime_cases.py' -v
~~~

[恢复案例](../tests/switch_extras/switch_reprofile_recovery_cases.py)在虚拟四 Rank 上模拟导出失败。原筛选 40000 卡秒，失败占用 8 卡秒，审核后单独复采再用 4 卡秒。最终仅一份筛选观测，三笔租约共计 40012 卡秒。另测两次连续中断和账本漏项。以上为合成时钟，不代表真机性能、可节约卡时或服务质量。

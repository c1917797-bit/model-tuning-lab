# 用任务日历日志复核单调时钟租约

[核对器](../scripts/switch_task_timeline.py)用于已经结束的任务。调用方先按[整项租约复核](SWITCH_REWRITE_TASK.md)核对独立资源清单及其外部保留的摘要，再调用 `verify(manifest, events, mapping, mapping_sha256)`。它复用 [task_cost.measure](../scripts/task_cost.py) 检查事件序列，用[时钟锚点算法](SWITCH_REWRITE_CLOCK.md)核对两套记录的每笔租约。没有独立清单、原始日志或可审核的时钟证据时，不能宣称两账一致。

## 总额相同仍会错账

在 `591a045eb` 上，分别输入一笔 4 卡和一笔 2 卡租约，各持有 1000 纳秒。互换两笔的卡数，或将首笔整体平移 1 纳秒，保持任务首尾不变。三份日志的 `task_cost.measure` 结果完全相同，合计均为 6000 卡纳秒。逐笔核对能拒绝卡数错配。时钟偏差已知且无漂移时也能拒绝平移。以上为合成反例，未产生实际费用。

## 三份输入及独立摘要

- `manifest` 是完整的 `switch-rewrite-task/v1` 清单。按其 `leases` 顺序，与每一对分配、释放事件一一对应。已关闭的中断和失败同样核对。空清单只允许无分配的任务日志。
- `events` 是 [task_cost.py](../scripts/task_cost.py) 原始 JSONL 逐行解析出的列表。开始事件的 `workload` 等于清单的 `plan_sha256`，`skill` 等于已核准的技能文件摘要。结束事件为 `first-pass` 或 `not-first-pass`，其 `evidence` 等于完整清单的规范 JSON 摘要。为与 task_cost 的文件摘要一致，开始时的计划文件和结束时的清单文件需用 `json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))` 输出，UTF-8 无 BOM、无末尾换行。不得从清单补写缺失的日志。
- `mapping` 是独立确认的时钟与身份映射，字段见下表。调用方用事先另存的 `mapping_sha256` 核对它。对象摘要均用 [switch_trial.digest](../scripts/switch_trial.py)。不能用本次收到的映射重新生成外部可信摘要。

| 映射字段 | 核对内容 |
|---|---|
| `schema` | `switch-task-timeline/v1` |
| `manifest_sha256`、`events_sha256` | 独立清单、完整有序日志列表的摘要 |
| `clock_sha256` | 与清单相同的任务单调时钟身份 |
| `skill_sha256` | 开始时使用的技能文件摘要 |
| `calibration_sha256` | 独立时钟校准凭据摘要，不能借用任务或租约身份 |
| `max_drift_ppm` | 任意两点之间的相对速率偏差上限，整数 0 至 999999 |
| `anchors` | 至少两个严格递增的同步读数，每条含 `task_ns`、`calendar_ns` 和日历域绝对误差上限 `error_ns` |

任务读数来自与清单一致的单调时钟，日历读数来自记录日志的 Unix 纳秒时钟。所有时刻和误差上限为非负整数且小于 2⁶³。校准记录应在任务开始前和结束后各覆盖一次，并保留中间校准点。校时误差需覆盖采样不同步和读数量化。速率上限及零误差都需要外部依据。出现跳时、重启或时间源不明时停止复核。

## 核验与结果

全部同步锚点共同约束每个日历端点的可取范围。单独检查端点仍可能放过相互矛盾的偏差，因此还逐段检查每笔持有时长和相邻租约间隙。设两端点相隔的任务时间为 Δx，日历时间为 Δy，要求 `|Δy − Δx| × 1000000 ≤ max_drift_ppm × Δx`。计算只用整数。零间隔必须在两套时钟上一致。

此方法检查是否存在同时解释全部观测的时钟。它要求日志准确记录相同的分配与释放边界，不能将人工补记延迟混入时钟漂移。若只知道事件大约何时发生，没有可比的原始边界，不宜使用。映射和摘要不能自行证明来源真实或独立。

报告中 `actual_ns` 是单调清单的卡纳秒，`calendar_card_ns` 是同一批租约按日历时钟复算的卡纳秒。两者允许在已核准漂移内不同，`additional_charge_ns` 恒为零。最大端点误差 `max_endpoint_error_ns` 是从各日志时间到对应锚点可行区间最远端的距离上界，向上取整。任务起止时间差 `elapsed_ns` 包括等待，`onboarding_hours` 保持为空。日志中的首次通过标记和干预计数只用于复核，不替代实际精度和性能验收。

## 在预算和报告命令中核对封账

在原有 `joint rewrite budget` 或 `joint rewrite report` 命令上同时添加 `--task-journal`、`--task-clock` 和 `--task-clock-sha256`。还须保留 `--task-manifest`、`--task-sha256` 和对应的全部成功、失败、诊断和筛选材料。日志逐行解析，空行或同一对象中的重复键会被拒绝。时钟文件用 JSON，日志用 JSONL。命令示例假定第一次比较完成后任务就已结束，且本次只有首轮主测及补测两份回执。请用真实私有文件和独立摘要替换占位符。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite budget checked.json price.json --limit-ns LIMIT --receipt main.json --receipt tail.json --ledger leases.json --task-manifest register.json --task-sha256 MANIFEST_PIN --task-journal task.jsonl --task-clock clock.json --task-clock-sha256 CLOCK_PIN --out closed.json
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json main.json tail.json --price price.json --limit-ns LIMIT --ledger leases.json --task-manifest register.json --task-sha256 MANIFEST_PIN --task-journal task.jsonl --task-clock clock.json --task-clock-sha256 CLOCK_PIN
~~~

程序先核对完整任务清单和原有账本，再比较时间线的 `actual_ns` 与原账实占卡纳秒。预算文件在 `task.timeline` 给出复核结果，报告中对应 `separation.task.timeline`。既有费用、首次通过标志的原始含义和 `task_cost_evidence` 保持不变。

封账后尚未完成四份回执时，预算拒绝原因增加 `task_closed`，`eligible_for_review` 为假。报告不能据此继续换代测试。四份全部完成时不再添加此原因，仍无下一次执行授权。通过 `--previous-account` 复查封账必须重放同一份时间线，缺失、改写或用新日志替换均拒绝。尚在执行的任务保持原有过程账，在真正结束时再使用本核对器。历史封账记录与摘要由外部单独留存，不能仅凭当前输入推断是否有人隐去了旧账。

在仓库根目录运行 `python -B -X utf8 tests/switch_extras/switch_task_timeline_cases.py -v`。测试中的 `example_timeline` 仅生成临时夹具，不能用于真实任务。

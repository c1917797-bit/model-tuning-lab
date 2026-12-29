# 接入工时如何改变下一次模型切换

[联合流程](SWITCH_JOINT.md)的 `--implementation-effort` 只校准模型接入候选和候选之间的增量人时。[图算子工时](SWITCH_COST.md)仍通过 `--effort` 输入。二者沿用相同的估时公式，证据包分开保存。没有合格记录时沿用原目录和请求摘要，方案变化仍须通过原有接入、质量和性能门禁。

## 记录一项实际工作

1. 从 `joint plan` 的 `integration-request.json` 取接入工单。保存 `transition.json` 中的 `request_sha256`，它是 [switch_trial.digest](../scripts/switch_trial.py) 对该工单对象的摘要。保留当时使用的原始实现目录、模型配置和权重索引版本。
2. 每条记录对应一名作者、一个任务和一项成本。将下列模板填为 `workload.json`。`id` 在整个历史包内唯一，`task` 标识这次接入，`author` 用稳定的人员别名。`terms` 只能来自选中的实现。两项配合额外发生的人时用 `incremental` 和两个实现 ID，不能和单项重复。

~~~json
{
  "schema": "switch-onboarding-work/v1",
  "id": "item-1",
  "task": "onboard-1",
  "author": "builder",
  "terms": ["implementation-id"],
  "basis": "standalone",
  "manifest_sha256": "<request_sha256>"
}
~~~

3. 开始时用 [task_cost](../scripts/task_cost.py) 固定文件摘要。在实际投入或中断时记录 Unix 纳秒时间戳，可用 `python -c "import time; print(time.time_ns())"` 读取。上线前应保留原始时间记录供独立复核。若任务实际占卡，按原流程另记分配与释放。

~~~sh
python -B scripts/task_cost.py task.jsonl start --workload workload.json --skill SKILL.md
~~~

4. 将实际工作区间写入 `active.json`。`workload_sha256` 取日志首行的 `workload`。以下字段值是占位符，两个纳秒字段须换成整数。所有区间按开始时间排列、左闭右开，可以有空档。`development`、`compile`、`integration`、`rework` 分别记录开发、编译操作、集成及返工的人工投入。排队、无人值守编译、机器运行和其他等待不得计入。缺少原始区间时保留未知，不能按总耗时或卡秒换算。

~~~json
{
  "schema": "switch-active-effort/v1",
  "kind": "actual_human_work",
  "workload_sha256": "<start.workload>",
  "intervals": [
    {"phase": "integration", "start_ns": "<start>", "end_ns": "<end>"}
  ]
}
~~~

5. 任务关闭时根据首次通过情况选用 `first-pass` 或 `not-first-pass`。替换命令中的路径及截止日期，再生成一份新的待审包。`--out` 拒绝覆盖已有文件。

~~~sh
python -B scripts/task_cost.py task.jsonl first-pass --evidence active.json
python -B scripts/switch_onboarding.py implementations.json integration-request.json --journal task.jsonl --workload workload.json --evidence active.json --before YYYY-MM-DD --out pending.json
~~~

## 复核、应用与重放

`pending.json` 沿用 `switch-effort/v1`，增加了工单映射 `manifests` 和证据映射 `journals`。日志中的两个文件按 `task_cost` 的 UTF-8 文本与换行规则复核。程序重新检查时间顺序、首尾摘要、未关闭分配、工单、权重索引及目录，逐项从实际区间算出 `hours` 和 `total_hours`。同一人跨任务的重叠区间、同一任务内重复计费的无序候选组合以及自行修改的总额都会被拒绝。

复核者应对照受信的原始文件、任务与工单版本，检查作者身份、实际投入和成本归属。摘要能检测文件变化，无法认证身份或证明填报属实。测试、估算或模拟数据不能获批。原件和人员别名保存在获准的本地目录，不提交到 Git。

在独立副本 `reviewed.json` 中保留 `reviews[id].sha256`，由非任务作者将 `state` 改为 `adopted`，补齐 `reviewer`、`reviewed_on` 和 `review_by`。日期使用 `YYYY-MM-DD`。完工日按日志末尾 UTC 时间计算。生效日须在完工日及之后，早于排他截止日 `before`。有效期含 `review_by` 当天，按截止日前一日检查，最晚检查到今天。`--before` 只可收紧窗口。待审、未审、拒绝、撤销、尚未生效或当时已过期的行列入 `excluded`。

~~~sh
python -B scripts/switch_loop.py joint plan case.json --source-config old.json --target-config new.json --implementations implementations.json --implementation-effort reviewed.json --out run-2
python -B scripts/switch_loop.py joint plan case.json --source-config old.json --target-config new.json --implementations implementations.json --implementation-effort reviewed.json --replay run-2
~~~

检查 `transition.json` 的 `implementation_effort.changes` 和 `selected`。每项保留一份原估时权重，再加入合格任务数乘以实测人时中位数，最后除以总权重。求解器在原有兼容和互斥约束下重选最小成本覆盖。校准后的 `cost_hours` 仍是计划值。核算实际发生的人时应使用 `switch_onboarding.reviewed(...)` 返回的 `total_hours`。

新工单再次产生工时时，在生成命令中追加 `--existing reviewed.json`，使用最初的实现目录和新的输出路径。已校准工单会带上原目录摘要、当时采用的记录 ID、截止日与复核结果摘要。程序重建当时的定价，阻止工单引用未来的工时。后加待审行不改变已选定的请求身份。完整回放还会检查原包和代码，须保存每次运行的原始快照。

## 本地验证

~~~sh
python -B -m unittest discover -s tests/switch_extras -p 'switch_onboarding_cases.py' -v
~~~

合成反例中，13 小时任务窗口只有 11 小时的有效区间。A 原估时 1 小时，复核后变为 6 小时，因此求解器改选 5 小时的 B。这个例子只验证计价和重选逻辑，未测得任何生产接入节省。

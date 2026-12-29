# 固定批执行中止后的租约核对

当引擎加载失败、超时或运行中断时，可能已经占用资源，却没有一份完整回执。原[成功账本](SWITCH_REWRITE_USAGE.md)会拒绝空回执前缀，也不能把一条没有完整激活记录的租约附在已完成的回执后。[失败账本核验](../scripts/switch_rewrite_abort.py)保留这部分独立费用，失败不推进成功进度。

**复核记录不等于授权。** 自报的签收、故障或复核摘要不能证明真实审批、设备身份和实际释放。重试仍须先独立检查故障、清理、剩余额度和执行条件，另行取得授权。核验器不启动引擎、不申请资源，始终返回 `retry_authorized=false`。

## 两份账分别保存

进入 [`collect_next`](../scripts/switch_rewrite_budget.py) 时，先按完整任务清单复算最早允许启动的单调时刻，再在调用采集器前读取一次同源 `perf_counter_ns()`。下一笔租约允许紧接上一笔的释放时刻。最近一次失败复核、独立诊断复核必须严格早于启动。筛选复采中断则沿用已核验的复采时间边界。没有成功回执的首段失败也适用。

例如失败租约为 `[10,110)`，下一笔开始于 960。复核在 959 时符合时序，复核在 960 或 1001 时必须等待。旧流程只能在补录下一笔租约时发现冲突，可能白花一次费用。现在这两种情况都在采集回调前拒绝。[重试反例](../tests/switch_extras/switch_rewrite_retry_clock_cases.py)使用合成时钟，不产生业务测量。离线 `account` 仍只回放凭据，不读取当前时钟。调用方须独立核实时钟来源与新租约的实际开始时间，不能用启动检查替代租约凭据。

~~~python
from switch_rewrite_abort import verify

first = verify(plan, [], None, failures)
reviewed = verify(plan, [], None, reviewed_failures, previous=failures)
later = verify(plan, [main], main_ledger, reviewed_failures, previous=reviewed_failures)
~~~

`receipts` 是完整回执从头开始的有序列表。没有完整回执时 `ledger=None`，否则提供与这些回执对应的已关闭成功账本。公开的 `verify` 会重新核验成功账本。内部 `_verified` 仅供同一次[预算回放](SWITCH_REWRITE_BUDGET.md)复用刚刚重算的结果，不能接收文件中的自报汇总。

`failures` 是累计的失败账本，`previous` 为独立保留的上版失败账本。仅当确实存在失败成本时传入失败账本。没有失败时由预算入口省略该参数，空记录不能代表一次已核验的失败。

## 失败账本字段

根对象含 `schema="switch-rewrite-failures/v1"`、`plan_sha256=digest(plan)`、`clock_sha256`、非空数组 `attempts` 和数组 `reviews`。使用 `switch_trial.digest` 计算 JSON 摘要。所有时刻使用与成功回执同源的单调纳秒时钟，时钟来源摘要必须一致。

| 尝试字段 | 要求 |
|---|---|
| `step` | 0 新模型主测，1 新模型补测，2 换代主测，3 换代补测。等于故障发生前已完成的回执数 |
| `receipts_sha256` | `digest([digest(r) for r in receipts[:step]])`。首段为 `digest([])` |
| `ledger_sha256` | 事故前该成功前缀的完整已关闭账本摘要。首段填 `null` |
| `failure_sha256` | 独立故障调查记录的摘要，不复用任一激活、租约、样本或复核身份 |
| `reason` | `aborted`、`timeout`、`oom`、`activation`、`engine`、`interrupted`、`capture` 或 `release`。排查日志和业务内容留在私有目录 |
| `failed_ns` | 失败时刻，严格落在该次尝试最后一份租约的分配与释放之间 |
| `leases` | 一次未完成尝试的全部顺序租约，包括本次已执行的前半段 |

每份失败租约含 `lease_sha256`、`clock_sha256`、`hardware_sha256`、`devices`、`start_ns`、`end_ns`、`released=true` 和 `samples`。卡数按实际租用计且不得少于计划用卡，释放时刻必须晚于分配。若清理曾失败，需先核实最终释放，费用一直计到实际释放时刻。

每个已尝试的样本含 `batch`、从零开始的 `round`、`arm`、`sample_sha256` 和 `activation_sha256`。所有租约中的样本合起来必须从该段第一档、首轮、首臂开始，沿固定顺序执行，预热和交替次序不变。最后一次激活未能产生证明时，仅最后一个样本允许 `activation_sha256=null`。若分配后在形成首个样本前中止，最后一份租约可填 `samples=[]`。租约本身不能省略。

## 复核、续跑和计费

1. 失败只能发生在已完成前缀之后、下一份成功回执的首份租约之前。核验器会从当前成功账本重建故障当时的前缀摘要。输出无效、换代前置门槛未满足或阶段缺失时，拒绝越过该步骤。主测只有性能回退、输出仍有效时，原协议仍要求补测。
2. 失败租约彼此不能重叠，也不能与成功租约重叠。若一份成功租约跨越两段，其间时间已经计费，不能从中再切出一笔失败租约。遇到共享未释放租约、无法确定先后关系或缺原始证明，暂停预算推进并核对外部账单。
3. 复核按尝试顺序向 `reviews` 追加记录。每项含 `attempt_sha256=digest(attempt)`、独立的 `review_sha256` 和 `reviewed_ns`。复核必须严格晚于最终释放、早于下一次分配。只有最后一次失败可待审，待审时不能出现随后已完成的回执。
4. 旧尝试和旧复核必须逐项原值保留。仅追加复核或仅推进成功前缀时，同一笔失败成本的增量为零。预算系统需独立保存旧摘要和签收记录，防止同时替换新旧文件。

`total_ns` 只累计失败部分，按所有失败租约的 `(end_ns - start_ns) × devices` 计算整数卡纳秒。租约内已包含加载、部分执行、等待与最终清理，不再叠加任何估价或组内时长。`failure_count` 为失败尝试数，单次尝试可有多份租约。`incremental_ns` 为相对上版失败账本的新增额。总预算中将成功账本与失败账本的累计费用各加一次，未完成的阶段仍完整保留预算。该结果不充当任务工时、服务收益或质量凭据。

## 离线反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_abort_cases.py' -v
~~~

[测试](../tests/switch_extras/switch_rewrite_abort_cases.py)的 `example_failures` 仅接受 `fixture`。它构造了在固定批执行初期中止、复核后独立重试、随后按四段逐一推进的算术样例。每次失败占用 100 纳秒、4 张卡，计 400 卡纳秒。四次失败累计 1,600 卡纳秒，再交付最终成功回执时失败账本不追加费用。以上均为合成时钟。

# 已完成联合筛选的租约核验

[筛选用量](SWITCH_SCREEN_USAGE.md)根据两臂完成时钟计算卡时下界。该下界看不到装载、闲置、预留未用卡和释放尾段。跨阶段对账还需要资源管理方独立保存的完整租约与释放记录。

`switch_screen_leases.verify(plan, decision, ledger, *, executions)` 读取私有账本。调用前须重放原始联合回执并完成候选四档交接校验。传入新建的 `switch_rewrite_separation.Executions()`，核验全部通过后才登记各段租约。筛选样本和各 Rank 凭证继续由 `separation.screen(decision)` 处理，不作为租约重复登记。

## 账本约定

| 对象 | 必需字段及含义 |
| --- | --- |
| 账本 | `schema` 为 `switch-screen-leases/v1`。以 `switch_trial.digest` 计算完整计划的 `plan_sha256`、完整决策的 `decision_sha256`，并记录共同的 `clock_sha256` 和按步骤排序的 `leases`。 |
| 单步租约 | `step` 从 0 起，对应一个候选的完整筛选步骤。`lease_sha256` 和 `release_sha256` 分别绑定分配、释放凭证，均须独立且唯一。`hardware_sha256` 对应计划的 `new_native` 硬件身份。`clock_sha256` 与账本一致。`devices` 是本段预留卡数。`start_ns`、`end_ns` 覆盖全部 `activations`。 |
| 单次激活 | `sample_sha256` 等于 `decision.screen_proofs[step][i][0]`。`ranks_sha256` 为同项 Rank 字典的 `digest`。`start_ns`、`end_ns` 是该次激活的起止时间。包括每一对预热和所有正式测量。 |

各段使用同一时钟域的绝对纳秒整数，范围为 0 至 2⁶³−1。不可在每段重新置零。区间左闭右开，时长必须为正，依次排列，不能重叠。每步对应一段连续租约。资源管理方若分段、变更卡数或时钟，不能自行拼接填入该格式。各步骤可以预留不同卡数。单步须足以同时容纳任一臂的全部 Rank。

固定工作负载各自从 AB 预热开始，再按 BA、AB 交替。混合到达流只计一个共同窗口。校验器按激活实际 Rank 数乘区间时长，分别检查两臂的预热下界、总下界与二者之差对应的测量下界。额外预留卡和激活之间的空闲不能补足测量。旧决策中每臂只有汇总下界，独立向上取整使测量差值最多少一纳秒。

## 每轮选点前复核单步

在原始回执通过 `switch_joint_evidence.verify` 和 `switch_screen_usage.assess` 后，将用量保留在 `row["screen_usage"]`。传入已冻结的请求、核验结果、按原顺序排列的样本和 Rank 凭证，以及对应的单步租约。

```python
bill = switch_screen_leases.verify_step(
    request, row, separation.identities(receipt), lease,
    hardware_sha256=hardware_pin, clock_sha256=clock_pin, receipt=receipt,
)
```

无需等待候选获胜。已完成但未达标的试验同样产生费用。硬件和时钟身份要来自独立冻结的来源。调用方负责检查历史顺序、跨步身份重复与租约冲突。单步返回 `actual_ns`、`screen_charge_ns`、`charged_ns`、`step`、`activations`、`devices` 及 `activation_floor_checked`。只能将 `charged_ns` 作为这一步的完整扣款，保留原始下界以便重放。

传入原始回执时，逐次核对请求、协议、实际样本和内容摘要，再逐次核对包含预热的激活区间。固定批使用同一激活内最大的 `end_ms`。混合到达流取所有类别中最大的 `arrival_ms + end_ms`，保留初始等待和调度延迟。两种口径均用精确十进制换算，不能用其他激活的富余时间弥补。验证成功时 `activation_floor_checked=true`。

只有既有决策摘要时，省略 `receipt` 将返回 `activation_floor_checked=false`。此时和完整链的 `verify` 一样，只能核对激活顺序、卡数、身份、租约覆盖与分臂累计下界。例如把相邻两次对照激活的一纳秒从前者移到后者，汇总仍相同，逐次下界才能发现不足。正式逐步审核应保留每轮原始回执。单步检查不授权启动后续试验。

## 总账的两个数值

- `total_ns` 累加每段完整时长乘预留卡数，单位为卡纳秒。段内空闲和未用卡计入，已释放后的段间空档不计。
- `charged_ns` 对每步取完整租约卡时与原 `screen_charges_ns[step]` 的较大值，再逐步相加。某一步节省的卡时不能抵消另一步超支。若总账已经扣过原筛选费用，只补两者之差。不得将完整租约和原估价直接相加。

只接收最终达到筛选门槛且没有硬失败的完整链。之前未达性能指标但已完成释放的步骤也计费。缺件、异常中止、未释放或无法绑定的记录应阻断交接并另行核账。此接口无法认证外部凭证的来源，也不把离线筛选升级为服务证据。测试辅助函数 `example_screen_ledger` 只接受 `fixture` 计划，使用合成时钟，不可生成正式账单。

```sh
python -B -X utf8 tests/switch_extras/switch_screen_leases_cases.py -v
```

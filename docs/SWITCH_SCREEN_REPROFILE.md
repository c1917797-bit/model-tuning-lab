# 筛选后的独立复采

若原始 `stream.json` 含 `reprofile_pending`，不得单独用它放行。启动前被预算等条件挡下时用 `screened.json`，已完成则用 `paired.json` 和独立结账记录。运行中断时按[失败登记和审核](SWITCH_REPROFILE_RECOVERY.md)处理，只重试已获准的复采。重试开始须严格晚于前一次复核。

适用于已绑定 `screen_allocation_sha256` 的 [联合试验](SWITCH_JOINT.md)。原有未绑定试验沿用原流程。调用方负责授权、租约、时钟、硬超时与原始凭证。脚本只能核对提交的资料。

## 先保住验证预算

`switch_joint.trial` 在筛选流结束后保存 `stream.json`，由 `settle_screen(request, receipt)` 返回更新的分配记录和独立摘要。先核对完整前缀，重放筛选并结算。此时最新筛选租约必须已关闭，不能预填尚未发生的复采。

只有决策为 `screen` 或 `screening_pass`、`case.price.reprofile_s` 为正、提供 `settle_reprofile` 回调，并且下列预算检查通过时才可调用复采激活器。设最近一次筛选的整段实付和已计费用分别为 A 与 C，单位均为卡纳秒。报价使用十进制精确换算后向上取整一次。

```text
Q = ceil(reprofile_s × treatment.tp × treatment.dp × treatment.pp × 10⁹)
追加预留 = max(0, A + Q − C)
空余额 = rewrite_validation.available_ns − rewrite_validation.total_ns
```

追加预留不能大于空余额。对于 `screening_pass`，须保住获胜候选的四档正式验证。对于 `screen`，`available_ns` 已提前减去下一候选的筛选费用，还须保住对应的完整验证费用。原报价若仍有足够余量，复采无须重复预留。例如最后一个筛选步骤实付和已计费均为 350 卡秒，四档验证需要剩余的全部 100 卡秒，四卡复采每卡需要 2 秒。即使原报价曾包含复采，当前还需追加 8 卡秒，不能在这次预算内启动。

未通过检查时保留 `decision.json`，并把原因写入 `reprofile-review.json` 和返回值的 `reprofile.reason`。

| 原因 | 处理 |
| --- | --- |
| `screen_stopped` | 按 `screen_action` 复核原决策，含质量及预算停止。 |
| `missing_reprofile_quote` | 缺少正的复采单卡秒报价。变更报价需重建相应的计划绑定。 |
| `insufficient_reprofile_budget` | 检查 `quote_ns`、`extra_ns` 和 `free_ns`，单独处理差额。 |
| `missing_reprofile_settlement` | 没有接入独立的复采结账回调。 |

## 复采后再结算

已授权调用方通过 [复采接口](SWITCH_REPROFILE.md) 完成独立激活、采集和释放。脚本保留 `paired.json` 后，将请求和配对回执的深拷贝交给 `settle_reprofile(request, paired_receipt)`。回调返回 `(source, pin)`，其中 `pin` 是完整新来源的独立摘要。只允许在上一版最后一条已关闭筛选租约上新增一个 `reprofile` 字典，其他内容不得改变。

| 子单字段 | 约束 |
| --- | --- |
| `lease_sha256`、`release_sha256` | 独立分配与释放证明，不能与已登记身份复用。 |
| `hardware_sha256`、`clock_sha256` | 与所属筛选租约一致。 |
| `devices` | 等于候选臂的实际卡数。 |
| `start_ns`、`end_ns` | 同一绝对时钟中有正时长的独立区间。开始时刻不早于筛选释放时刻。 |
| `request_sha256` | 对应本步筛选请求。 |
| `after_profile_sha256`、`reprofile_phase` | 唯一的复采证据摘要以及 `prefill` 或 `decode`，均与配对回执一致。 |

重放时传入 `paired.json` 和完整更新账本。原始配对回执与子单必须成对出现，未绑定旧路径除外。只核对决策汇总的场景须先独立完成原始回执重放。总账中父、子租约各占一段，均列入 `screen`，两段之间没有预留的间隔不计费。实际费用按两段实付之和与原筛选费用较高者结算。超额会影响新决策，不能沿用复采前的余额或建议。

若复采完成后结账或重新核验失败，保留原始流和已生成的配对回执，不发布新的决策或预测。调用方仍须如实登记所有发生的开销，不能以失败或缺少记录为由按零计费。

```sh
python -B -X utf8 tests/switch_extras/switch_screen_reprofile_cases.py -v
```

此测试使用合成时钟、四个虚拟 Rank 的本地 CSV 与离线回调，不提供硬件性能或生产资格证明。

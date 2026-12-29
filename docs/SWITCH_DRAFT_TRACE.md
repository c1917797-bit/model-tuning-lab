# 从逐轮草稿记录复算 MTP 历史

[核验器](../scripts/switch_draft_trace.py)在内存中对照原生逐 token 输出、目标验证、草稿回退和独立参考答案，再重算[历史直方图与成本](SWITCH_SPECULATION.md)。仅适用于离线复核。原始 token、请求标识和逐轮时钟应留在受控目录，不随计划归档。

~~~python
from switch_draft_trace import verify

audit = verify(case, private_trace, vocab_size=processor_vocab_size)
consumed_arm_ids = set(audit.pop("sample_ids"))
~~~

完整记录采用 `switch-draft-trace/v1`。顶层包含 `schema` 和 `packets`。每包按照 `case.speculation.history` 原顺序排列，字段为 `context_sha256`、`settings`、`workload_sha256`、`measured_on`、`reference` 和 `runs`。每个包代表固定工况和完整配置。至少需要一个有记录的包。每次重复由原生臂 `native` 和处理臂 `treatment` 构成。

| 对象 | 必要内容 |
|---|---|
| 参考行 | 唯一 `id`、`prompt_sha256`、`answer_sha256`。答案摘要覆盖从首 token 到最后一个 token 的完整整数列表。参考列表摘要必须与该工况冻结值相同 |
| 每臂 | 独立非零 `sample_sha256`、`runtime_sha256`、实际 `settings`、按参考顺序排列的 `requests`。原生设置仅将 `mtp` 置为 0 |
| 每请求 | `id`、`prompt_sha256`、`input_tokens`、`first_token`、`first_ns`、`finish="stop"`。首 token 由 Prefill 产出。原生请求另有 `steps`，处理请求另有 `rounds` |
| 原生单步 | `token` 和 `end_ns`。逐步拼接并核对完整参考摘要。固定长度必须达到声明值，自然长度要求完整结束且不超出上限 |
| 草稿验证轮 | 提案 `draft`、目标逐位置预测 `verified`、连续前缀长度 `accepted`、实际提交的 `emitted`、丢弃槽数 `rollback`、`draft_end_ns` 及 `end_ns` |

如果提供 `vocab_size` 或 `case.model.vocab_size`，两者同时存在时须一致。所有 token 都须为左闭右开区间 `[0, vocab_size)` 内的整数，包括未提交的草稿和首个拒绝之后的验证分支。未给词表时仍要求非负且不大于 32 位有符号整数上限，无法进一步核对真实词表。

## 接受和回退

当前实际剩余输出为 r，草稿长度为 p。目标验证长度应为 `min(r, p+1)`。比较草稿和目标预测，到第一处不同即停止。设连续相同前缀长为 a，本轮丢弃量须为 `p-a`。提交结果必须同时等于目标验证和原生输出接下来的 `min(r, a+1)` 枚 token。

例如有三枚草稿，首枚正确、第二枚错误、第三枚碰巧相同。本轮只接受一枚，丢弃两枚，并提交正确前缀及第二枚的目标纠正结果。若全部正确且仍有空间，可额外提交一枚目标奖励。若仅剩一格，即便提交三枚草稿并且首枚正确，也只能输出一枚并丢弃两枚。空草稿按回退一步处理，仍计验证成本。整轮重复没有任何实际提案时不能形成 MTP 观测。

## 计时和绑定

- 每包使用同一单调纳秒时钟，原生先行和处理先行按 AB、BA 轮换。两臂与相邻重复的测量窗口不能交叠。同一臂内不同请求可并发。
- 每请求从 `first_ns` 到首次结束，随后从上轮结束到本轮结束。草稿截至 `draft_end_ns`，验证包含其后的纠正、回退和同步。仅空草稿允许草稿时长为零。原生总步耗时除以总步数后向下取整，草稿和验证各自总耗时除以总验证轮数后向上取整。该口径用于请求级成本核验，不能推算服务墙钟吞吐。
- `summarize_run(raw, settings=..., runtime_sha256=..., reference=..., input_tokens=..., output_tokens=..., output_mode="exact", vocab_size=...)` 可独立重算一次重复。结果仅含该重复的摘要、三项成本和按剩余量降序、提案数与前缀长升序排列的直方图。
- 使用 `switch_trial.digest` 计算规范化摘要。每次历史重复的 `sample_sha256` 对应完整双臂原始记录，每包 `evidence_sha256` 对应完整私有包。取样标识不能跨臂、重复和工况复用。仅改变标签而复用整臂请求也会被拒绝。须在独立审查时固定这些摘要，核验器不会重新签发历史或审批。

通过检查只能说明记录内的 token、顺序、时钟和已审摘要一致。实际缓存是否恢复仍需独立的状态证据，计时器和身份真实性也需采集方核实。服务与设备授权保持关闭。

从仓库根执行 `python -B -X utf8 tests/switch_extras/switch_draft_trace_cases.py -v`。其中 `trace_for` 只为本地测试构造合成数据，不能用于恢复丢失的真实原始记录。

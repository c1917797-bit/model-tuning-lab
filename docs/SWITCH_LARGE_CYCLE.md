# 大模型换模的四段采集与恢复

受信任的本机调用者在[单段派发](SWITCH_LARGE_DISPATCH.md)之上使用
`scripts/switch_large_cycle.py`。默认不连接设备，代码不创建授权或从计划估算实付。
实际采集须由调用者提供获准的引擎、审计和托管结算接口。

继续使用已审核的 `dispatch.replay(**job)` 输入，保留原始筛选记录、旧模型
`old_best` 证据和预先封存的报价。CPU 演示、合成轨迹、缺少独立最优臂证明的
`old_native` 均不能替代这组输入。

```python
import switch_large_cycle as cycle

initial = dict(task_manifest=manifest, task_sha256=manifest_pin, screen_ledger=screen_ledger)
args = dict(job=job, initial=initial)
adapters = dict(factory=factory, audit=audit, authorize=authorize, settle=settle)
first = cycle.run(private_dir, **args, **adapters, max_sections=1)
# 把 progress_sha256 保留在目录以外的受信审计位置。
checked = cycle.run(private_dir, **args, expected_sha256=first["progress_sha256"], max_sections=0)
result = cycle.run(private_dir, **args, **adapters, expected_sha256=checked["progress_sha256"])
```

每次从原始 `initial` 和同一个 `job` 复算。默认最多派发四个新段。
`max_sections=0` 仅读原件，不进行结算、授权或生成。每段都要由
`authorize(request)` 独立检查授权并返回准确的 `switch_trial.digest(request)`。
禁止直接把摘要函数当成真实授权。引擎和审计接口沿用单段约定。

四段依次为新原生对新优化的主测、覆盖，再到旧最优对新优化的主测、覆盖。
每段都执行 [query_rewrite 原始规则](../benchmarks/query_rewrite/README.md)
中相应部分，固定 Batch 1, 5, 8, 16。原始 357 条按 320 条主测和 37 条尾部
划分，尾部和补位均不进入主测。第 2 段复核不通过即停止，不能用前两段代替旧最优。

## 托管结算

`settle(request)` 接收当前 `section`、`plan_sha256`、原始 `receipt`、
各臂逐次 `activations`、已采各段 `receipts_sha256` 和 `previous`。
`previous` 持有原筛选账本、最近任务清单和独立摘要，以及已有的累计 `ledger`。
托管方按 `idempotency_key` 防重复结算，必须从真实租约和释放凭证取回新累计账本，
更新同一任务清单，并仅返回 `ledger`、`task_manifest`、`task_sha256` 三个字段。
不能用报价、引擎峰值或最后一枚 token 的时钟填补租约缺口。

每段复核原引擎生命周期、采集身份、逐批记录、既有账本前缀、全链费用和剩余预算。
`settlement_pending` 会先重试同一笔结算，绝不重新派发该段。
`interrupted` 表示已批准或已开始但缺少完整收尾，须在外部核对释放、计费与失败审阅。
本接口不自动重跑这种执行。拒绝授权或无法继续时查 `blocked`、`budget_reasons`
与审计记录。已确认退化时查 `performance_veto` 或 `quality_veto`。

## 质量与回放

当目标 case 含 `concurrent_validation` 时，四段通过还须完成[独立服务核验](SWITCH_CONCURRENT.md)。受管宿主自动传入 `advance_concurrent`。固定周期只封存终态服务头，部分进度由独立账本及父账保存。使用同一固定周期重放时还需保留私有服务原件。质量合同使用服务释放后的时间边界及服务摘要，旧的固定批质量合同不能替用。

只有四段正式性能均通过才可进入质量采集。给 `run` 传
`quality_request=dict(spec=spec, paths=paths)`，可另带 `sensitive_categories`。
在 `need_quality` 时核对返回的 `quality_contract` 并独立固化其摘要。
再次传入含已核准 `contract_sha256` 的 `quality_request` 及
`quality_activate`，由 [switch_cycle_quality.collect](SWITCH_CYCLE_QUALITY.md)
执行三臂原始答案核验。可用 `switch_cycle_quality.bind(factory, audit=save_private_run)`
绑定独立的同步质量引擎与私有归档。
也可以用 `quality` 传已有完整原件，或 `freeze_quality` 仅生成合约。三种方式互斥。

返回的 `plan`、`performance`、`quality` 和 `evidence` 仅供私有复核。
`evidence` 在完成可核对的两段或四段后形成，可交给 `switch_large_evidence.evaluate`
与原始 checkpoint 和分词器重新核验。仅当 `completed_sections == 4`、性能和质量均通过，
才得到 `review_engine_candidate`。该状态不授予部署或服务训练资格。

目录只允许一个写入者。每笔记录采用原子新增和前项摘要。独立保存最新
`progress_sha256` 并在续跑时使用 `expected_sha256`，以发现目录被回滚。
目录与返回对象可能包含私有路径、原始答案和运行凭据，均不可提交到仓库。
无外部摘要和授权记录时，文件链本身不能证明来源可信。

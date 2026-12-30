# Ascend 单机资源占用与结算

[主机计量器](../scripts/switch_ascend_lease.py)和[结算适配器](../scripts/switch_ascend_settlement.py)为[换模周期](SWITCH_CYCLE.md)记录同一主机时钟下的实际租约。没有设备库依赖，不枚举或申请设备。外部调度方负责授予、隔离、核实物理资源和强制截止。本地互斥仅约束遵守协议的进程，无法排除其他用户或容器直接启动的任务。

## 宿主接线

由调度方预建所有参与任务可见的同一私有持久目录。Linux 使用同一运行账户、权限 0700 和支持原子排他创建、硬链接以及 fsync 的本地文件系统。根目录须由可信调度方固定，不能让不同任务各选一个互不相干的临时目录。容器内的资源编号先映射到宿主物理编号。所有入口都须使用调度方从外部独立保留的授权原件和摘要。

~~~python
from switch_ascend_settlement import Settlement

billing = Settlement(shared_root, grant=grant, grant_sha256=pin, approve=authorize_operation)
allocation = billing.allocation_for(prepared["reserves"])
~~~

`prepared` 来自既有的 `switch_large_dispatch.prepare`。将 `allocation` 交给 `switch_cycle.run` 的 `engine` 参数。恢复时使用同一个初始空前缀和同一份审核报价，协调器会从工作目录复核已有步骤。只读查看已结算开销可调用 `billing.report()`。

授权结构为 `schema=switch-ascend-grant/v1`，并包含以下全部字段。单纯提供摘要不构成授权。

| 字段 | 核验依据 |
|---|---|
| `allocation_sha256` | 调度方唯一分配原件的摘要，跨重启保持稳定 |
| `hardware_sha256` | 现场审核过的硬件及拓扑身份 |
| `review_sha256` | 本次换模审核文件摘要 |
| `resources` | 调度方独占分配的物理资源整数编号列表，禁止重复 |
| `limit_ns` | 总卡纳秒额度，含基线诊断和独立质量采集 |
| `expires_unix_ns` | 授权截止的 Unix 纳秒，不能拿它替代实际执行间隔 |
| `scope` | `ascend` 只接受具有独立引导时钟身份的 Linux 宿主。`cpu_test` 只供测试，无法登记正式计划 |

`authorize_operation(request)` 在运行器中独立复核当次审批、资源编号、时间窗、价格、模型和代码。通过才返回请求原件的 `digest`。生产中不能以摘要函数代替审批。

- 将主机的 `authorize`、`register`、`settle`、`settle_screen`、`settle_reprofile` 和 `failed_reprofile` 委托给同名方法。正式派发之前调用原生预算复核。登记表中包括筛选和复采的实际开销。基线和独立质量采集记入宿主总账，不夹进性能计时。
- 创建引擎之前用 `billing.session(inert_owner, name, sid)` 或 `billing.profile(inert_owner, run_id)` 装饰**尚未启动**的对象。启动、就绪、退出和释放在本地 `perf_counter_ns` 时钟域内记录。引擎组时钟必须位于激活窗口中。生成期间主动调用 `billing.guard()`，并由主管进程处理阻塞调用的超时和取消。
- 在生成和复采的审计回调中先私有持久化原件，再调用 `billing.observe(record)`。使用 `billing.screen(activate, arm, cfg, sid)` 和 `billing.quality(factory, name, arm, binding)` 管理筛选和精度会话。所有 Rank 释放记录齐全后才能认可收尾。
- 每个执行周期结束时调用 `billing.assert_released()`，独立留存 `head_sha256` 与账本摘要。费用按每段实际占用时长乘预留资源数量收取，见 `by_purpose_card_ns`。超支保留真实数额并阻止下一次开工。
- [失败复采结算](../scripts/switch_ascend_recovery.py)检查计量器中的实际租约、启动批准、释放摘要和原始 Rank 记录。将已付费用关联到最后一次筛选时不重复结账。只有[独立重试审核](SWITCH_REPROFILE_RECOVERY.md)通过后才能单独复采。登记正式任务时，同一筛选下按原顺序列出筛选、每笔失败复采和最终成功复采。
- 若遇中断，先停止本次工作并按独立调度权限核实真实进程，然后调用 `billing.abort()` 保留需人工核账的状态。硬中断可留下 `.busy` 原件。启动时不会清空旧锁、根据进程号回收或把未确认释放的占用算作零。由调度方核实所有权、停机、账本末端与实际费用后再处理。不能只删除文件继续。
- 同一段已结算的完全相同请求可在恢复后再次读取，不会重新执行或重复收费。内容不同、跨主机时钟或缺失原始释放证明时终止复核。摘要链检查分配原件和顺序，仍需外部保存最新摘要以发现整段历史被截断。

## 在首次选点前核清基线

[基线核验](../scripts/switch_ascend_baseline.py)在释放时将原批准、采集摘要、运行编号和已付租约一并落账。按调度总额与审核价格册额度的较小值，扣除基线实际卡纳秒，得到 `post_baseline_limit_ns`。首次选点、两步前瞻、复采和正式登记均用同一个余额起点。重启仍传最初的空账本，禁止用今天的余款重算昨天的决定。后续筛选、失败和成功复采的费用由已关闭的前缀逐笔计入。原分配总额和实际总费用继续保留，形成可复核的两种口径。

[周期反例](../tests/switch_extras/switch_profile_cycle_cases.py)用四个模拟 Rank、合成计价和可控的租约时钟进行精确验算。预留下一次筛选与完整四段业务验证后，复采还需要 8,000,000,000 卡纳秒。可用 7,999,999,999 时，周期在申请授权前返回 `insufficient_reprofile_budget`。余额正好相等时只批准补采。此例使用真实的报价、排序与计费代码，不代表实际设备价格或运行时间。

[成功登记](../scripts/switch_ascend_profile_settlement.py)要求核对已付筛选原件、复核历史、授权、导出摘要、激活、时钟、布局以及独立的完成事件。单独的退出证明只用于核账。缺少采集完成证据、跨副本时间错位或改动原始请求的回执不能转成成功结果。

[中断恢复](SWITCH_REPROFILE_RECOVERY.md)区分补登记和执行新操作。接入宿主时保留同一结算器的 `after_baseline`、`recover_baseline`、`recover_failed_reprofile`、`recover_paired_reprofile` 与 `pending_reprofile_retry`。恢复已释放的工作无需重新创建引擎。独立复核并批准的重试仍须满足现场独占、硬截止和预算条件。

## 筛选派发和缓存核验

基线扣费前冻结审核、负载、原始额度和否决名单。扣费后把筛选输入的摘要写入同一条基线记录。派发时复核日志链和扣费后的输入，只有已经结算的额度允许变化。即使没有否决项，也拒绝旧余额。若有部分配置已被否决，其他配置仍可参选。全部被否决时不启动基线。

宿主通过 `Runtime.settle_screen` 核验后才调用计量器。逐臂核对租约、样本、Rank、输入、实际接入顺序、副本、调度步和每个请求的缓存命中数。原始进程记录留在私有目录。拿掉任一臂的 `screen_cache`、交换两个请求的命中数、替换租约或更改副本路由都不能结算。通用离线回放兼容完全没有这一字段的旧样本，不能补作新宿主的结算凭据。

到达流若要求正命中率，至少一侧应启用前缀缓存。外置 DP、正式固定批与独立诊断保留各自的冷缓存限制。更换控制器后重新生成工单并审核。回退时将控制器和配套工单恢复到同一版本，保留付费账本，禁止沿用过期授权。

## 本地验证边界

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_settlement_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_baseline_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_profile_settlement_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_profile_cycle_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_profile_veto_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend*screen_cases.py'
~~~

[专项测试](../tests/switch_extras/switch_ascend_settlement_cases.py)用真实子进程争用、关闭、硬中断和系统单调钟验证目录锁和账本。CPU 子进程的单段样例仅缩短准入，用原仓库用量核算器复核观察到的时间窗。四 Rank 筛选采用既有合成会话和受控评分，计量、前缀校验和采集后重新结算均走实际代码。测试没有产生设备用量或正式服务结论。

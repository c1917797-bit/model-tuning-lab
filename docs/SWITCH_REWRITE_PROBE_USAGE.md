# 独立 Profiling 如何保留中断费用

本页用于[四档诊断](SWITCH_REWRITE_MSPROF.md)，只涉及另行预算的采样。正式计时仍需[四份配对回执](../benchmarks/query_rewrite/README.md)及[正式计时的失败记录](SWITCH_REWRITE_ABORT.md)。两类账本分开核对。这里的回放不会启动引擎、请求卡或自动重试。

## 采集与中断

[采集入口](../scripts/switch_rewrite_probe.py)须使用新的本地私有目录。目录已存在且可写，尚无同名日志和回放清单。将 `clock_sha256` 设为独立时钟证据的摘要，证明资源分配、采集及释放时间都已对齐到同一单调纳秒时钟。不能以随意字符串、主机名或请求摘要代替。真实的激活、导出、超时强制执行及卡数硬限额由另行授权的外层调度器负责。

1. 采集前保存冻结的 `probe.json`。以独占新建模式写入 `rewrite-profile-events.jsonl`，先写请求和时钟摘要。每次事件均绑定上一项的摘要，刷新并同步到磁盘。日志不存提示词、输出、原始异常或原始文件名。日志开销纳入独立采样成本，不能用于正式性能。
2. 每次调用激活器前保存 `begin`，依次记录已核对的激活、释放和已通过原始导出审核的回执摘要。用冻结的四档、预热、实测顺序还原批量、轮次与运行臂。异常时保存停止原因。中断后先查看原目录，不能删除或覆盖旧日志。
3. 成功时将返回的 `bundle` 原样保存为私有 `rewrite-msprof.json`，保留独立日志和所有原始导出。正式引擎回放要求磁盘日志和包内 `journal` 一致，逐项核对时间、样本、激活及回执摘要。合成测试允许独立构造无日志的 `fixture`。合成样本不能转为设备证据。

在仓库根目录读取中断或完成的尝试。先按[跨次预算流程](SWITCH_REWRITE_PROFILE_SERIES.md)冻结单一预算、目录和时钟。每次尝试将账单存入该次的 `passN/leases.json`。用新文件名保存每份报告。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-usage ../private/probe.json ../private/pass1 --out ../private/open.json
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-usage ../private/probe.json ../private/pass1 --leases ../private/pass1/leases.json --out ../private/settled.json
~~~

| status | 复核动作 |
|---|---|
| activation | 第一份有效激活证明尚未形成，仍要核对是否已分配资源。 |
| unconfirmed_release | 激活已发生，缺少可靠的释放证明。保留到故障观测时刻的预留，核实最终清理时间。 |
| capture | 执行或采集失败，引擎清理后提供了释放标志。仍需独立租约。 |
| export、audit | 引擎已经释放，导出或导出复核失败。保留本次激活费用。 |
| budget | 前缀已用费用加未执行报价超出额度。在下一次激活前停止。 |
| interrupted | 仅有可读的日志前缀。最后一行不完整或链断裂时拒绝读取，需保存损坏原件并与调度方核账。 |
| complete | 所有预定记录已通过采集时核对。另需回放原始文件和检查独立租约。 |

## 资源账单

[核对代码](../scripts/switch_rewrite_probe_usage.py)要求 `leases.json` 顶层恰有四个字段。以下字段均来自外层记录或首份报告。

- `schema` 固定为 `switch-rewrite-profile-leases/v1`。
- `journal_sha256` 与首份报告相同，覆盖整次尝试的事件列表。
- `clock_sha256` 对应本次日志声明的时钟证据。
- `leases` 为按分配顺序排列的闭合租约。每项含独立且唯一的 `lease_sha256` 和 `release_sha256`、匹配的 `hardware_sha256` 和 `clock_sha256`、实际预留卡数 `devices`、整数 `start_ns` 和 `end_ns`、`released=true` 及 `samples`。最后一项是有序的 `sample_sha256` 字符串数组。所有租约拼接后要按顺序且恰好覆盖每一次开始记录，包括失败的最后一次。不同租约不得重叠。单份租约可以包含多次激活，须覆盖相应的起始及释放观测。若发生释放异常，还要覆盖最后的中断观测，直到外部真正清理完毕。

最终费用 `lease_card_ns` 将每份闭合租约的实际卡数乘完整租期再求和。共用租约中的等待、额外保留的卡、导出及尾部清理均计入一次。租约已结束后发生的 CPU 导出时间不额外计卡时。每次激活的预算扣减先取报价和观测卡时的较大者，每份租约再取对应扣减合计和租约实际费用的较大者，累加为 `charged_floor_ns`。这一数值含预算预留，可能高于实际用量。无独立账单时，实际租期和余额保持未知。

成功包核账后，将完整 `leases.json` 对象加入 `bundle["leases"]`，连同原始记录一起计算新的 `rewrite_profile_sha256`。再次运行 `joint rewrite profile`。原始回放可报告最后一次动作造成的超支。若中途就已不足却仍继续执行，回放拒绝越界记录。未核账的真实采样、未完成的记录以及任何超支都不能进入 `joint plan` 的选点和学习。

**边界**　同一冻结请求的不同尝试共享诊断额度，每次按原始日志和外部租约重算前次支出。外层预算系统仍须独立保存历史摘要、复核凭证、授权和真实资源限额，防止整套记录被替换或相同经费被重复发放。日志在异常断电或磁盘写失败时可能不完整。回放只检查提交材料的一致性，不能确认授权、外部账单的真实性或优化收益。报告始终保留 `retry_authorized=false`。

## 本地反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_probe_usage_cases.py' -v
~~~

[测试](../tests/switch_extras/switch_rewrite_probe_usage_cases.py)复用原始输入与测试词表，分别检查首组超时、清理、导出及复核失败、凭证重复、日志被替换、漏记和最后一笔超支。独立设备时钟与卡时都是合成样本。旧版在第二次导出失败时只留下第一次费用。新账本保留两次尝试，只有第一份导出通过复核。另一组在第一笔后已无法承担余下报价，旧版仍能回放 32 次激活。新版在第二次前停止。

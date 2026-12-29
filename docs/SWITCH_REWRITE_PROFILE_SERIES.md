# 同一份 Profiling 额度如何覆盖多次尝试

适用于[独立采样](SWITCH_REWRITE_MSPROF.md)。每次尝试都从冻结的四档预热开始，保持原始分组和两臂顺序。中断后完成一次审核仍须重新取得运行授权。正式性能、在线筛选和诊断分开计费。余额不足时不能挪用正式性能预算，也不能缩小四档验收范围。

## 准备可核对的独立预算

[计划入口](../scripts/switch_rewrite_probe.py)接收独立预算凭据摘要 `budget_sha256`。它必须对应已审总额度和适用条件，不能复用请求、模型、执行或时钟摘要。外层资源管理方独立保存额度标识、计划、时钟、每次核账结果和历史摘要。真实运行必须另有授权和硬性资源限制。

在受信任的本地私有目录中，保留一份 `probe.json` 和按顺序命名的 `pass1`、`pass2` 等独立子目录。采集前创建当前空子目录。计划绑定输出文件所在的父目录，保存规范路径与文件系统身份的摘要，不能把同一计划移到新的父目录重新取得额度。允许将整套材料复制到别处只读回放。拒绝链接目录、缺号、前导零和未封存的前次记录。

以下为仓库根目录下的 PowerShell 示例。变量分别来自已审预算、独立时钟证据、总卡纳秒和每次激活额外预留。路径仅供示例，命令只读写本地材料。更新采集器或工作负载后先[重新预检](SWITCH_REWRITE_PREFLIGHT.md)。带 `--host-events` 等采样选项时，在首次计划中一并冻结。

~~~powershell
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-plan ../private/checked.json ../private/price.json --budget-sha256 $budget --limit-ns $limit --overhead-ns $overhead --out ../private/probe.json
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-balance ../private/probe.json ../private/pass1 --clock-sha256 $clock --out ../private/before1.json
~~~

`profile-balance` 从原始文件重算，不读取旧摘要中的可用余额。输出 `previous_attempts`、`previous_charged_ns`、`previous_lease_card_ns`、`full_retry_ns` 和 `deficit_ns`。后续尝试沿用同一请求、预算、时钟与报价。外层逐项核对已保存的历史及复核凭据，再独立确认 `history_sha256`。即使 `fits=true`，报告仍标记 `retry_authorized=false`。

## 采集与核账

经单独授权后，按[采集契约](SWITCH_REWRITE_MSPROF.md)传入本次目录、独立时钟和已核对的 `history_sha256`。采集器在首次调用引擎之前重新检查目录、时序、余额和外部摘要，并以独占方式创建本次日志。目录已使用时拒绝重新开始。旧日志不覆盖。两次尝试之间不能重启单调时钟或更换时钟域。

按[中断核账格式](SWITCH_REWRITE_PROBE_USAGE.md)检查本次日志。取得资源方最终闭合账单后，将其保存成该目录的 `leases.json`。不能将事件时钟直接当作租约。以下 `$previous` 为本次开始前外层确认的历史摘要。

~~~powershell
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-usage ../private/probe.json ../private/pass1 --history-sha256 $previous --leases ../private/pass1/leases.json --out ../private/settled1.json
~~~

| 字段 | 解释 |
|---|---|
| `lease_card_ns`、`total_lease_card_ns` | 此次及累计的闭合租约用量，未取得本次账单时均未知 |
| `charged_floor_ns`、`total_charged_ns` | 此次及累计预算扣减，每份租约取实际费用和所含激活预留总额中的较大值 |
| `prefix_deficit_ns` | 任一激活开始前，已发生费用与剩余完整报价之和超过上限的最大差额 |
| `overrun_ns` | 累计预算扣减超过上限的部分 |
| `attempt_sha256` | 冻结请求、完整事件日志和独立账单的联合摘要，缺账单时为空 |

[核账算法](../scripts/switch_rewrite_probe_usage.py)逐份累计已闭合租约。共享租约中，比较此前激活预留之和与从租约开始到本次启动已消耗的卡时，取较大值再加剩余报价。租用的备用卡、开机等待和保留期间的导出空档都占用额度。一旦某一时刻已无力支付余下计划，即使最终提早退出且总费用未超限，也不得将该次采样用于学习或重试。

## 失败后的历史衔接

当最后一次失败需要随筛选或正式账本交接时，按[末次复核步骤](SWITCH_DIAGNOSTIC_REVIEW.md)运行 `profile-usage --reviewed`，核对整份复核记录。原始尝试摘要和完整复核摘要分别保留。

失败时必须保留原始记录。独立复核材料放在 `pass1/review.json`，只含三个字段。

- `attempt_sha256` 与已结算报告一致，任何中途截断或替换都会改变它。
- `review_sha256` 指向独立复核凭据，不允许与任一尝试中的样本、激活、回执、租约、释放及既有复核复用标识。
- `reviewed_ns` 严格晚于故障观测和最终释放。同一时钟下，下次租约与开始事件均须严格晚于本次复核。

[历史重建](../scripts/switch_rewrite_profile_series.py)按编号从头检查。第一次从冻结请求、预算与时钟生成历史摘要。每次将前一摘要与完整复核记录共同计算下一摘要，每次启动日志头再绑定本次历史。缺少任何一次原始日志、账单或复核均不允许进入下一次。已经完整采集的尝试不得以失败名义再次申请。

~~~powershell
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-balance ../private/probe.json ../private/pass2 --clock-sha256 $clock --out ../private/before2.json
~~~

成功后保留完整 `journal`，把同目录下的整份 `leases.json` 对象加入 `bundle["leases"]`，将最终包保存为 `rewrite-msprof.json`。按[原始导出回放](SWITCH_REWRITE_MSPROF.md)执行 `joint rewrite profile` 与 `joint plan`。两者同时核对当前原始记录和此前每次失败。已封存的总包摘要覆盖本次日志中的历史摘要。旧提交下采集的资料必须用原代码回放。

经费发放和外部凭证真实性仍由可信调度方负责。单机文件无法识别整套历史连同外部凭证一起被替换，也无法发现另一个系统重复发放同一额度。缺少最早的日志或只有空日志头时，保留原件和独立资源账单，交由外层复核，不推断零费用。

## 最后一条采集记录已验收，但日志缺少结束标记

先核对冻结的批组、轮次、两臂顺序和每个 `accept`。如果全部记录已验收，在写入 `done` 前中断，`profile-usage` 仍保留中断状态和已付租期。缺少完整记录不能交付诊断结果，也不能把该轮登记为可在原额度内重新采集的失败尝试。保留日志、账单和导出原件交由独立复核。禁止手工补写 `done` 或将诊断计入固定批量性能成绩。

回归用例在相同的已释放租约、足额预算和独立复核下，对比 32 组测试记录中已验收 31 组与 32 组两种情况。前者仍可计算扣除前次开销后的余额，启动须另获授权。后者在创建下一份采集日志前被拦截。两者都没有完整的诊断证据。此处 32 是测试夹具的调度次数，与业务数据的 357 行及四档验收分别计算。

## 可复现反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_profile_series_cases.py' -v
~~~

[自动化用例](../tests/switch_extras/switch_rewrite_profile_series_cases.py)复用四档原始组批、测试词表与构造的时钟。整轮报价为 11,105,129,600,000 卡纳秒，首臂报价 46,485,600,000 卡纳秒。总额只有一轮时，首次激活失败后无法再次承担完整报价。另一次复核给足两次失败及完整重试所需额度，重复核账不会再次扣减。同一租约、释放或样本跨次重用都会被拒绝。数字只验证预算计算。

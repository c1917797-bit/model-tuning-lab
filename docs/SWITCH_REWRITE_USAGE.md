# 固定批回放的租用成本核对

[核算器](../scripts/switch_rewrite_usage.py)把[四份配对回执](SWITCH_REWRITE_METRICS.md)和外层已关闭的资源租约逐项核对。计费从实际分配到最终释放。只累计组内推理时间会遗漏加载、回收、空闲和额外保留的卡。只按主测中位数还会遗漏预热、补测、补位和离散重复。

## 调用与追加

~~~python
from switch_rewrite_usage import verify

first = verify(plan, [main], first_ledger)
next_result = verify(plan, [main, tail], cumulative_ledger, previous=first_ledger)
delta_card_ns = next_result["incremental_ns"]
~~~

`receipts` 是按实际执行顺序保存的原始回执前缀，依次为新模型主测、新模型补测、换代主测、换代补测。允许 1 至 4 份。上层先执行[换模验证](../benchmarks/query_rewrite/README.md)的预检和前置门槛。核算器复用原有指标回放逻辑，用同一份时钟、输入和身份记录核对全部已交付的回执。即使只有前三份，也能发现新模型补测与换代主测之间的时间重叠和样本复用。

只接受 `offline_engine` 或标明 `fixture` 的算术测试，拒绝给 `cpu_diagnostic` 虚构租卡成本。核算器不连接设备，不启动引擎，不扣减外部额度。

## 租用记录

输入为 `switch-rewrite-ledger/v1`。所有摘要使用小写十六进制 SHA-256。下表的 `digest` 使用仓库 `switch_trial.digest`。

| 层级 | 必需字段和含义 |
|---|---|
| 账本 | `schema`、`plan_sha256=digest(plan)`、`receipts_sha256=digest([digest(r) for r in receipts])`、`clock_sha256`、按时间排列的非空 `leases` |
| 租约 | `lease_sha256` 对应外部独立租约记录。另含 `clock_sha256`、`hardware_sha256`、实际预留卡数 `devices`、分配时刻 `start_ns`、完成释放时刻 `end_ns` 和非空 `activations` |
| 激活 | `sample_sha256`、`activation_sha256` 对应回执中的独立样本与生效证明。另含 `start_ns` 开始加载、`ready_ns` 已就绪、`close_ns` 开始回收、`end_ns` 回收完成 |

时刻必须使用回执所属的同一单调纳秒时钟，取值为非负有符号 64 位整数。由运行方独立保存的时钟来源摘要为 `clock_sha256`，每份租约都须一致。租约顺序不重叠。每次激活必须完整落在一份租约内，各组的共同放行时刻至最迟结束时刻均须位于就绪和回收之间。不得用系统日历时间替换单调时钟。回执本身没有可独立证明时钟来源的签名，运行方仍须核对调度记录与采集环境。

每份租约可覆盖一批或多批激活，也可跨回执。按回执、批宽、轮次、臂的实际顺序一一匹配，不允许跳过、重排、重复、额外激活或漏记空闲期。不同租约须用不同的租约证明，且不能借用样本、激活或硬件等已有身份。预留卡数可多于计划的用卡数，少于计划则拒绝。

## 成本怎么分摊

总额 `total_ns` 的单位是**卡纳秒**，等于各份租约的 `(end_ns - start_ns) × devices` 之和。所有扣费运算均为整数。与卡数无关的已租用时长为 `billed_wall_ns`。释放到下次重新分配之间的空档列入 `unleased_ns`，不计费。

租约内每次激活承担前一次回收结束至本次加载开始之间的间隔。首个激活从租约分配时刻算起，最后一次激活承担回收到完整释放的尾部。此约定使每个计费时段只出现一次。将一个连续租约拆为两个独立租约会改变中间空闲期的费用，必须查验调度方实际释放和重新分配的记录。

| `parts_card_ns` | 互不重叠的计费部分 |
|---|---|
| `load`、`release` | 加载到就绪、开始回收到完成，分别乘计划使用卡数 |
| `warmup`、`measured` | 预热轮、计量轮各组的真实批次窗口乘计划使用卡数，含相应补测和补位 |
| `idle` | 已租用区间内其余时长乘计划使用卡数，包含组间、轮间与最终释放的等待。可能含主机工作，不能据此推断硬件利用率 |
| `spare` | 全部已租用时长乘预留卡数超过计划使用卡数的差额 |

`leases`、`receipts`、`activations` 三种明细的 `card_ns` 分别求和都等于总额。每次激活保留 `reserved_devices`、`active_devices` 以及按组对应的 `group_ns`、`group_card_ns` 和 `group_clock_sha256`。每份回执的 `warmup_ns` 与 `measured_ns` 按所属轮次汇总，包含分摊的加载、回收、闲置和多租卡费用。只有计算吞吐、延迟时才单独使用组内时钟。

## 封账和证据边界

提供独立保留的旧账本 `previous` 时，旧回执必须是当前回执的严格前缀。旧账全部租约要逐项保留，禁止更改价格基础、时段、时钟、激活列表或重新打开已释放的租约。新回执只能追加新租约。返回 `previous_ns`、`incremental_ns` 及两次账本摘要。未提供旧账时按首次核算处理。预算系统应另行保留旧账摘要和已扣减身份，原子地核验旧摘要、扣减增量并保存新摘要。仅凭一次函数调用无法发现调用方删除历史或同时替换两份账本。

[task_cost](../scripts/task_cost.py) 对一次完整任务的 `allocate` 至 `release` 计卡秒，并同时记录实际工作负载、技能和结束证据。此处复核的是回执的同源单调时钟，缺少独立的完整任务日历时间日志和人力工时，固定返回 `task_cost_evidence=false`、`service_evidence=false`。有缺失回执、尚未释放、独立失败尝试或额外租用时，仍需查对外层真实账单。不能把没有记录的开销当成零，也不能把同一租约的任务成本与本项核算相加。

## 本地反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_usage_cases.py' -v
~~~

[测试](../tests/switch_extras/switch_rewrite_usage_cases.py)的 `example_ledger(plan, receipts)` 仅生成 `fixture` 示例。测试分别核对四种回执前缀、跨回执留用、同一回执多次分配、非整数或重复身份、超出浮点精确整数范围的卡纳秒、旧账被改写以及与 `task_cost.measure` 的区间算术一致性。测试不会写入真实成本日志。

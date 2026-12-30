# 固定批的阶段暴露与 Rank 拖尾

[时序分析](../scripts/switch_rewrite_timing.py)接收已经通过[执行轨迹核验](../scripts/switch_rewrite_execution.py)的单批数据。它回答两个问题。整批时间里，有多少纳秒落在某阶段的调度步内？同一 TP 组的最后一条通道比其余通道多独自工作了多久？

这些窗口只能给出可能影响整批关键路径的时间上限。仅凭它们无法确认算子依赖、设备利用率、同步原因、CPU 瓶颈或实际可节省的时间。沿用[固定批协议](../benchmarks/query_rewrite/README.md)的同一单调时钟。分析器不读取提示或 token 序列，也不触发采集。

## 按同一时钟切分

使用左闭右开区间。批次从 `group.start_ns` 开始，到最后一个请求的 `end_ns` 结束。每个副本的每一步只统计一次逻辑工作量，PP 和 TP 的物理副本不增加 token 计数。只看当步仍活跃的槽位。已完成的请求不能继续占据后续步骤，空闲 DP 不贡献窗口。

| 阶段 | 该步的槽位 |
|---|---|
| `prefill` | 全部仍在处理输入，允许同时产生首枚输出 |
| `decode` | 全部不再处理输入，草稿长度和提交长度分开统计 |
| `mixed` | 有的槽位处理输入，另一些槽位已经解码，整步只记到混合阶段 |

对所有 Rank 的起止点统一排序。两个相邻端点之间，按实际活跃的阶段集合累计时间。这个做法保留 PP 流水、DP 副本和 TP 通道并行，也保留同一阶段内部的空档。

- `wall_ns` 是完整批次时长。`active_union_ns` 是任一 Rank 处于调度步中的时间并集。首个步之前的 `leading_gap_ns`、最终步之后的 `trailing_gap_ns` 和中间没有活动步的 `internal_gap_ns` 与并集之和等于批次时长。首尾空档可能包含输入处理、排队、下发、传输或回收，还需额外证据才能归因。
- 每个阶段的 `exposure_upper_ns` 是该阶段有活动步的时间并集，`exclusive_ns` 只含没有其他阶段同时活动的部分。`phase_overlap_ns` 记录至少两种阶段同时活动的时间，三种阶段同时出现也只计一次。三个独占时长加上这项重叠量等于 `active_union_ns`。各阶段上限不能直接相加。
- 每个阶段还记录逻辑步数、输入、草稿和提交计数。首枚 token 计入产生它的那个步。只有执行轨迹明确记录的提交才算输出。

## 混合步与分块

`switch-rewrite-timing/v2` 在[执行协议](SWITCH_REWRITE_EXECUTION.md)核实原始调度之后，按每个 DP 副本内的逻辑槽位跟踪请求。每个新批次重置槽位。PP 和 TP 的物理副本只影响时钟。

| 字段 | 计数口径 |
|---|---|
| `continued_prefill_tokens` | 同一槽位首个输入块之后处理的输入位置，含最后仅剩 1 个位置的尾块 |
| `first_output_tokens` | 完成输入时实际提交的首个输出，输入完成却无输出时记 0 |
| `decode_scheduled_tokens` | 每个已开始解码的槽位本步调度的 1 个基础位置与所有草稿位置 |
| `decode_committed_tokens` | 解码实际提交的输出，不含首个输出 |

首个输出数与解码提交数之和应等于原提交总数。例中一个槽位解码，调度 3 个位置并提交 1 个，另一个槽位处理最后 1 个输入位置并交付首个输出。混合步共提交 2 个，5 ns 仍只记一次。未提交位置可能来自提前停止，不能直接当作草稿拒绝数。

[配对复核](../scripts/switch_rewrite_feedback.py)先按互斥墙钟判断重点。只有同一阶段、同一批宽上超过全部计量配对轮的一半同时出现对应现象，才把分块或 MTP 提到复采建议前列。跨代、补尾及输出不一致时不给出此类建议。保留完整 v1 配对的原有墙钟建议。混版与残缺记录拒收，旧报告须用对应提交回放，不能为缺失字段补零。新计划重新冻结代码和证据摘要。

## 识别拖尾

每次仅在相同 DP 副本、PP 阶段和逻辑步内比较 TP 通道。分别报告开始时刻、结束时刻和持续时间的最大极差。若多个通道同时最后完成，本步没有唯一拖尾。若只有一个末位通道，取其开始时刻与倒数第二个结束时刻中较晚者，到其结束时刻为止。这样不会把没有任何通道工作的间隔归给最晚启动的 Rank。

`tp_tail_upper_ns` 是这些尾部区间的并集。`tp_solo_tail_ns` 进一步要求整批只有这一条通道仍在执行。阶段级和整批级分别求并集，不跨副本累加重叠时间。`worst_tail` 只保留最长单次尾部及对应 Rank、DP 副本、PP 阶段和 TP 通道编号。没有可比较的 TP 同伴时，尾部与偏斜为 `null`。有可比较通道且末位全都并列时，尾部为零。

## 汇总和复核

[回放入口](../scripts/switch_rewrite_metrics.py)按每臂、每轮、每档分别汇总串行执行的批次。确认它们不重叠，再调用如下接口。

~~~python
from switch_rewrite_timing import analyze, aggregate

summary = aggregate(analyze(group) for group in verified_groups)
~~~

`status` 可以是 `complete`、`partial` 或 `unavailable`。旧回执没有 `execution` 时，仅保留已知批次数和主机端时长，不推测设备活动。部分覆盖时，`groups` 与 `wall_ns` 计入全部批次，阶段与空档只对 `traced_groups` 和 `traced_wall_ns` 有效。计算占比应除以可核验总时长，不能平均批次百分比。畸形轨迹必须拒绝，不能借缺失模式通过生产证据核验。

在[合成反例](../tests/switch_extras/switch_rewrite_timing_cases.py)中，三种阶段的活动上限分别为 30、45、23 纳秒。真实并集只有 60 纳秒，含 30 纳秒跨阶段重叠。另一个例子中，三个 TP 通道各工作 10 纳秒，结束极差却有 30 纳秒。最后一个通道的 10 纳秒才是尾部候选，前面的 15 纳秒空档单列。两例仅检查时钟算术。

~~~sh
python -B -X utf8 tests/switch_extras/switch_rewrite_timing_cases.py -v
~~~

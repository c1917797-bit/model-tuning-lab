# 固定 Batch 下 msprof 与执行步的联合计时

[分析器](../scripts/switch_rewrite_exposure.py)把已校准的任务区间叠加在[已核验的逐 Rank 执行步](SWITCH_REWRITE_EXECUTION.md)上。它回答某类任务在整批中单独出现了多久、与其他类同时出现了多久，以及 TP 拖尾期间最后一个 Rank 上能看到什么。所有数字都是观测窗口。它们不能证明依赖关系、通信瓶颈、CPU 忙闲、可节省时间或提速。

## 输入边界

1. 调用方核验同一批、同一激活、同一份采样回执和物理 Rank 映射。在整批的单调时钟域中完成[时间换算和任务归属](../scripts/switch_rewrite_clock.py)。先处理校时误差、缺失的导出和跨步歧义。分析器没有校准能力，也不会裁剪越界任务。
2. `aligned[rank][step]` 由物理 Rank 和该 Rank 的步索引定位。两层均从 0 开始，可用列表或完整的整数键映射。每一步含若干 `(start_ns, end_ns, family, name)`，区间左闭右开且以整数纳秒表示。只接受[仓内分类器](../scripts/switch_profile.py)处理后的设备任务与脱敏标签。没有观测到任务的步仍传空列表，空闲 DP 对应空步列表。
3. 同一轮、同一臂、同一批宽内，按已核验的无重叠批次汇总。先分开预热与计量、主集与补充集。不要将带采样开销的时长当作无采样基准。原始时钟、标签与激活绑定由外层保留，汇总函数只处理同口径的内存结果，无法独立复核源文件、去除重复回执或判断批次是否重叠。

~~~python
from switch_rewrite_exposure import analyze, aggregate

report = aggregate(analyze(group, aligned) for group, aligned in checked_groups)
assert sum(report["buckets"].values()) == report["wall_ns"]
~~~

## 时间分桶

以批次开始到最后一个请求完成为 `wall_ns`。统一切分调度步和设备任务的真实端点，每段整批时间只进入 `buckets` 的一项。各 Rank 的 `buckets` 仅覆盖本 Rank 的调度步。

| 字段 | 该时间片上的观测 |
| --- | --- |
| `compute_ns`、`comm_ns`、`dma_ns` | 只看到相应一类任务，可有多个同类任务 |
| `unknown_ns` | 只看到未能分拆的任务。分类器的 `mixed` 融合任务和 `other` 都归在此类 |
| `overlap_ns` | 至少两类同时出现，三类以上也只计一次，含未知与已知的重叠 |
| `unobserved_ns` | 有调度步却没有观测到对应设备任务 |
| `gap_ns` | 没有活跃调度步，包括前后空档和内部空档 |

`active_union_ns` 加 `gap_ns` 等于 `wall_ns`。`task_union_ns` 加 `unobserved_ns` 等于 `active_union_ns`。有些 Rank 在执行步中看不到任务，另一些 Rank 仍有观测时，另标 `partially_observed_ns`。这个标记已经包含在任务并集中。检查 `rank_steps`、`taskless_steps` 与 `has_unknown`，即使未知任务完全被覆盖，标记也会保留。任务观测缺失时不能断言对应时间空闲。

## 阶段、拖尾与热点

`phases` 按[已核验调度步的阶段](SWITCH_REWRITE_TIMING.md)切分。只有一个阶段活跃时分别记入 `prefill`、`decode` 或 `mixed`。同一步中部分请求仍有输入、其他请求正在解码才算 `mixed`。不同步的多种阶段同时活跃时整段只记到 `overlap`。四行各自的 `buckets` 相加只覆盖活跃步，不包含步外空档。阶段是否混合与分类器能否拆分单个任务是两个维度。

顶层和各阶段另列两个交叉统计，字段与 `buckets` 一致。无 TP 对照时取 `null`。同一副本、流水级与步内，唯一最晚完成的通道在倒数第二个通道结束后仍处于该步的部分属于 `tp_tail`。多个尾部同时出现只占一段时间。只看尾部通道自身的任务，即使另一副本正在计算，尾部通道无任务时仍记作未观测。全组只剩这一条活跃步时再计入 `tp_solo_tail`。两者分别与原时序分析的尾部窗口并集和独占窗口核对。不要把它们加到批次时长。

`ranks` 逐物理 Rank 展示本地任务和热点。每个 `hotspots` 行使用归一后的 `family` 与脱敏 `name`。按任务条数和原始时长之和记录 `calls` 与 `task_sum_ns`，允许并发和重复记录，后者可能超过窗口。另用三项递进限制衡量暴露。

- `label_only_ns` 表示当时唯一观测到的标签是该标签，可以有多条同标签任务。
- `exclusive_ns` 还要求只有一条任务且仅一条调度步活跃。重复或其他未观测到任务的活跃步都不能增加独占时间。
- `tp_solo_tail_ns` 只保留上述独占时间与 TP 尾部重合的部分。

Rank 内的三项限制只在该 Rank 之内计算。顶层热点按整批独占时间排序，单 Rank 热点按本 Rank 任务时长总和排序。先合并全部标签，再排序。禁止把各 Rank 的独占时间相加当作整批暴露，也不能从名称推断算子形状、实例或代码归属。

[专项反例](../tests/switch_extras/switch_rewrite_exposure_cases.py)中，90 纳秒合成批次有 50 纳秒任务并集、10 纳秒执行步内无任务覆盖和 30 纳秒步外空档。另用独立逐纳秒枚举交叉检查重叠、尾部和端点。它们只检验算法，没有使用真实加速器数据。

~~~sh
python -B -X utf8 tests/switch_extras/switch_rewrite_exposure_cases.py -v
~~~

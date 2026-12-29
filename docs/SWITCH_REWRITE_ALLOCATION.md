# 固定批内的显存分配等待

一张 64 GiB 卡在整个激活期间的峰值为 43 GiB，某次申请 30 GiB。若当时只占用 34 GiB，请求恰好能放下。旧峰值判据会在这个合成例子里把 200 000 ns 中的 189 000 ns 都归给容量不足。实际判定需要申请时的占用、明确的释放和重试记录，以及消费这次分配的设备任务。

[`switch_rewrite_allocation.py`](../scripts/switch_rewrite_allocation.py) 仅核对外部采集的证据，不查询设备。它检查账本、时间和依赖是否相容。采集方仍需保存原始分配器日志、关联 ID、激活身份和时钟来源。结构自洽的记录不能独立证明采集来源真实。合成和 CPU 测试均不得作为硬件收益。

## 按组核验

~~~python
summaries = allocation.verify(
    group, devices, record, waits,
    peak_bytes=arm["peak_bytes"],
    capacity_bytes=capacity_bytes,
)
~~~

`group`、`devices` 和原始四字段 `record` 遵循[主机依赖协议](SWITCH_REWRITE_HOST.md)。启用分配采集时，[回放入口](../scripts/switch_rewrite_msprof.py) 从组记录中单独取出 `allocation_waits` 作为 `waits`。没有已证实的分配等待时传空列表，同步事件保留 `sync`。非空列表任意一条不合格就拒绝该组，不静默丢弃失败项。

`peak_bytes` 按物理 Rank 排列，每项对应同一次激活。`capacity_bytes` 是每卡容量上界，以整数字节表示。申请、释放、当时占用和峰值须来自同一统计口径。按分配器实际扣账的大小计数，包括对齐开销。空闲缓存、碎片、分配池配额、其他进程干扰和设备总容量不足不能混为一类。若无法核对全卡占用或严格大于容量的缺口，保留原始同步记录。

下面是一个**合成**条目。对应的主机 `h1` 从 95 持续至 110，容量 100 字节，Rank 0 峰值 90 字节。实际短缺 20 字节，计入 15 ns 等待。

~~~python
wait = dict(
    host_id="h1", consumer_id="d0_9", rank=0, reason="capacity",
    blocked_ns=95, sequence=0, live_bytes=90, requested_bytes=30,
    released_ns=110, release_sequence=1, released_bytes=30,
    retry_ns=110, retry_sequence=2, retry_live_bytes=60,
    success=True, after_bytes=90,
)
~~~

字段固定。时间戳使用同一主机单调时钟的绝对整数纳秒，时间、序号、Rank 和字节数均为非负整数且小于 `2**63`。布尔值只用于成功标志。

| 核验项 | 要求 |
|---|---|
| 单笔账本 | `reason="capacity"`，申请量大于零且不超过容量。`live_bytes + requested_bytes - capacity_bytes` 必须严格为正。 |
| 释放和重试 | `released_bytes > 0`，`retry_live_bytes = live_bytes - released_bytes`，`success=True`，`after_bytes = retry_live_bytes + requested_bytes`。占用均不超过该卡峰值，峰值不超过总容量。 |
| 等待窗 | `group.start_ns ≤ blocked_ns ≤ host.start_ns < host.end_ns ≤ released_ns ≤ retry_ns`。只归因同步窗内的时间。若同步结束晚于释放，整段归因会多算，当前协议拒绝这条等待。 |
| 顺序 | 同一物理 Rank 的分配器原始日志序号连续为 `n, n+1, n+2`。立即重试指释放后没有其他分配器操作插入。不得从筛选后的等待列表重新编号。 |
| 设备消费 | `consumer_id` 必须由实际分配到使用方的关联记录给出，沿显式依赖能从该同步事件到达，物理 Rank 一致。`retry_ns ≤ consumer.start_ns - consumer.error_ns`。 |
| 多笔交易 | 组内一个同步事件最多归因一次。同 Rank 序号和区间不能重用，连续两笔的末尾与下一笔起始占用相同。日志有间隔时也要保留尚未到达最早消费时刻的申请量下界。不同 Rank 独立检查。 |

例如，两笔各 90 字节的成功分配都要供随后同一个任务使用。峰值只有 90 字节时，第二笔不能把前一笔尚未消费的 90 字节声称为已释放。算法在最早可能的消费起点停止跟踪这笔下界，实际释放时刻仍然未知。

输出按输入顺序，每项只含 `host_id, rank, requested_bytes, shortfall_bytes, wait_ns, sequence, retry_sequence, consumer_id`。调用方仅在完整校验通过后将对应 `sync` 的分析副本重分类为 `capacity`，保留源图。跨组核对需按激活与物理 Rank 继承日志序号，组内主机 ID 不能用作跨组交易身份。

## 回调接入

[`Recorder`](../scripts/switch_rewrite_host_capture.py) 由外层创建。适配器面向支持释放前通知的分配器。以下片段中的回调、关联 ID、完成槽和设备映射须由真实运行时提供。

~~~python
sync, bind = allocation.capture(
    recorder, blocked, wait_for_release, release_and_retry, deps=predecessors,
)
with recorder.span("launch", deps=[sync]) as launch:
    correlation = dispatch_consumer()
consumer = recorder.device(correlation, deps=[launch])
# 外层在请求真正完成时记录 recorder.finish(...)，再封存整个组。
record = recorder.export(mapping)
wait = bind(consumer)
~~~

- `blocked` 是申请遭遇容量阻塞的快照，只含 `rank, requested_bytes, blocked_ns, live_bytes, reason, sequence`。
- 无参 `wait_for_release()` 只等待释放条件就绪。适配器用 `Recorder.span("sync")` 包裹本次阻塞。只有释放后才能收到通知的路径应使用普通 `sync`，不得回填释放时间。
- 无参 `release_and_retry()` 在同步窗外由调用方执行实际释放并立即重试原申请，返回 `rank, requested_bytes, released_ns, released_bytes, release_sequence, retry_ns, retry_live_bytes, retry_sequence, success, after_bytes`。两次回调之间须由运行时保证同一事务。采集失败或重试失败应保留原始失败记录并停止当次归因。
- 先封存关联映射，再通过 `bind(consumer)` 读取本组两个实际句柄对应的 ID。不得用最近任务或手填序号代替消费关联。

其他事件图可复用 `verify_wait(wait, host, peak_bytes, capacity_bytes)` 检查单条，允许主机行附加字段及显式 `capacity` 类型。若主机行含 `rank` 或 `requested_bytes`，须与账本一致。还要校验实际设备、Rank 和因果路径，再调用 `verify_transactions(waits, consumers)` 核对多笔交易。`consumers` 将设备事件 ID 映射到同域内扣除误差后的最早开始时刻。单条验证只覆盖局部时间和字节守恒。

本地复核可运行 `python -B -X utf8 tests/switch_extras/switch_rewrite_allocation_cases.py`。

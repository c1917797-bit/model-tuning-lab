# 固定批内的主机与设备依赖

[`switch_rewrite_host.build(group, devices, record)`](../scripts/switch_rewrite_host.py)
在单个固定批内核对显式依赖，供关键路径分析使用。它只检查记录之间的一致性，无法独立证明采集来源、模型精度或上线收益。合成测试始终保留诊断属性。

## 上游输入

1. 用 [执行轨迹校验](../scripts/switch_rewrite_execution.py) 核对 `group` 中各物理 Rank 的步骤、请求槽和输出。每个请求须提供逐 token 的 `visible_ns` 以及 `end_ns`。
2. 用 [导出解析器](../scripts/switch_rewrite_export.py) 和 [时钟映射](../scripts/switch_rewrite_clock.py) 读取完整激活的事件，再由外层按组传入 `devices`。设备 ID 写作 `d{rank}_{csv_index}`。**`csv_index` 是 `exporter.load(root, files)["timelines"][rank]` 中从零开始的索引**。该序列覆盖整次激活，按原始事件元组 `(start_ns, end_ns, family, name)` 排序。它与物理 CSV 行号不同，切分组或步骤时不能重新编号。组内允许任意输入顺序，同一 Rank 按索引排列的主机起始时刻须单调不减。
3. 由外层把 `record` 绑定到这次激活的采样、文件、时钟及组号。主机与设备关联必须来自实际下发、关联 ID、流依赖或同步记录。仅从时间相邻、同一线程或同一执行步骤无法推出依赖。

所有时间戳使用同一主机单调时钟的绝对整数纳秒，非负且小于 `2**63`。主机及设备事件均须有正时长。设备行字段为 `id, rank, step, kind, label, start_ns, end_ns, error_ns`，其中 `step` 是该 Rank 从零开始的步骤索引，`label` 为非空名称。`kind` 取 `compute, communication, memory, unknown`。每个活动步骤至少有一个归属明确的设备事件，空闲 Rank 不得出现设备事件。

## 逐组记录

| 字段 | 约束 |
|---|---|
| `group_index` | 与 `group.execution.group_index` 相同的非负整数 |
| `host` | 主机事件列表，每项只含 `id, kind, thread, start_ns, end_ns, deps` |
| `device_deps` | 精确覆盖本组全部设备 ID，值为各自的直接前驱 ID 列表 |
| `finishes` | 按请求槽排列，每个槽列出请求完成时实际等待的一个或多个直接前驱 ID |

主机 ID 匹配 `h[A-Za-z0-9_.-]{1,63}`，`thread` 为非负整数，同线程事件不得重叠。`kind` 取 `queue, launch, compile, sync, schedule`。所有前驱列表均不得有重复 ID 或未知引用。

每个设备事件的起点和终点各有 `error_ns` 误差上限。扩展后的完整区间须落在所属 Rank 的步骤内。主机事件使用同一时钟，误差记零。每条边都须满足
`前驱.end_ns + 前驱.error_ns <= 后继.start_ns - 后继.error_ns`。
这条不等式和正时长共同排除反向边及环。允许并行分支共享一次图下发，每个设备事件必须能追到某次 `launch`，每次 `launch` 也必须能到达设备事件。

每步提交的 token 均须在该步结束后或同时可见。每个请求的完成依赖须在其 `end_ns` 前或同时完成，且覆盖该请求在**每个参与 Rank 的末步**至少一个设备事件。直接写在完成列表里的设备必须在该步处理过该槽，主机前驱必须能追溯到处理过该槽的设备。每个事件都须能到达实际完成点，每个设备事件须能到达本步某个参与槽的完成点。同一步中的并行任务可以服务不同槽。缺少显式关联时校验失败。

## 合成示例

以下片段对应 [测试用例](../tests/switch_extras/switch_rewrite_host_cases.py) 的 `single()`。批起点为 90，Rank 0 的执行窗为 100 至 130，Rank 1 空闲。唯一 token 在 132 可见，请求在 145 完成。

~~~python
devices = [
    dict(id="d0_7", rank=0, step=0, kind="compute", label="matmul",
         start_ns=101, end_ns=107, error_ns=1),
    dict(id="d0_8", rank=0, step=0, kind="compute", label="matmul",
         start_ns=109, end_ns=120, error_ns=1),
]
record = dict(
    group_index=0,
    host=[
        dict(id="h1", kind="launch", thread=0, start_ns=90, end_ns=100, deps=[]),
        dict(id="h2", kind="sync", thread=0, start_ns=121, end_ns=135, deps=["d0_8"]),
    ],
    device_deps={"d0_7": ["h1"], "d0_8": ["d0_7"]},
    finishes=[["h2"]],
)
~~~

第一项设备任务最晚在 108 结束，第二项最早在 108 开始，边成立。若第二项起点改成 108，最早就会在 107 开始，方向无法核实，校验拒绝。

返回值只含正时长事件，按 `(start_ns, end_ns, id)` 排序，每行含 `id, deps, kind, start_ns, end_ns`，设备行另含 `label`。起止时间均减去 `group.start_ns`。完成点只在内部校验。示例返回四个事件，末个在相对时刻 45 结束，完整观察窗为 `max(request.end_ns) - group.start_ns = 55`。尾部 10 纳秒及其余无记录区间保留为未解释时间，不能直接计入 CPU。分析器另需从上游取得路径累计误差上限。

本地复核可运行 `python -B -X utf8 tests/switch_extras/switch_rewrite_host_cases.py`。

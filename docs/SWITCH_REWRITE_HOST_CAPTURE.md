# 在固定批回调中记录主机依赖

[Recorder](../scripts/switch_rewrite_host_capture.py) 供[独立采样](SWITCH_REWRITE_MSPROF.md)使用。它在当前进程计量实际执行的 Python 区间，保存调用方能证明的依赖。它不加载模型、不访问设备、不安装探针，也不提供生产接入许可。正式性能回执仍需单独采集。

## 先在本地检查线程与时钟

这段代码只执行 Python 计算。将 `scripts` 放入导入路径后运行。两个任务共享同一组的记录器，实际使用几个线程由线程池决定。

~~~python
from concurrent.futures import ThreadPoolExecutor
from switch_rewrite_host_capture import Recorder

rec = Recorder(group_index=0, slots=2)
with rec.span("schedule") as scheduled:
    partitions = (range(100), range(100, 200))

def calculate(slot):
    with rec.span("compile", deps=[scheduled]) as work:
        result = sum(i * i for i in partitions[slot])
    rec.finish(slot, deps=[work])
    return result

with ThreadPoolExecutor(max_workers=2) as workers:
    results = list(workers.map(calculate, range(2)))
record = rec.export({})
~~~

这里的类别仅演示接口。纯 CPU 记录只能自查线程、计时和字段，缺少设备祖先，无法通过[主机与设备图校验](../scripts/switch_rewrite_host.py)。不要拿这段计算当作编译开销或 NPU 性能。

## 在采样回调中放置观察点

每次激活按批次新建记录器。`group_index` 从 0 开始，与该激活的逐 Rank 回执一致。`slots` 是本次的实际请求位置数，包含补位。保留记录器直到本次激活完成导出。不要跨激活、批次或进程共享。

- 在实际工作线程内使用 `with rec.span(kind, deps=[...]) as handle`。类别限于 `queue`、`launch`、`compile`、`sync`、`schedule`。计时来自 `time.perf_counter_ns()`，为与[流式采集器](../scripts/switch_rewrite_capture.py)同域的绝对单调纳秒。它包含被抢占或阻塞的时间，不能用来计算线程 CPU 利用率。
- 同一线程使用组内稳定的非负编号，不导出线程名称和系统线程号。同线程区间不能嵌套，实际工作期间不持有记录锁。跨线程回调各自打点。不要让一个区间横跨线程切换或同一线程上多个协程的交错执行。
- 只把已经结束的主机句柄或已登记的设备句柄作为依赖。传入列表或元组，根节点用空列表。相邻时间、同一线程和相同算子名都不会自动生成依赖。区间抛出异常后，即使上层捕获异常，记录器也会拒绝导出。零时长或时钟回退都不能通过补时间掩盖。
- 在原有下发路径记录真实运行时关联标识，使用 `d = rec.device(correlation_id, deps=[launch])` 登记设备节点。这里的 `launch` 必须确实先完成。若设备开始时下发调用尚未返回，只能在已有的、更细的可核实提交边界打点。若现有证据不能给出明确先后关系，保留缺口。不得添加等待、屏障或改变原调度来构造因果边。
- 等待期间与设备任务重叠的 `sync` 不能把这项尚未完成的任务当作开始前的依赖。可以分别记录真实等待区间和完成后已有的处理区间。若二者均为请求完成的直接前驱，应在相应完成点保留全部真实前驱，并交由图校验器核对它们是否都能追溯到该槽位的设备工作。
- 每个请求的实际完成分支调用一次 `rec.finish(slot, deps=[...])`。槽位从 0 开始，允许提前结束和乱序完成。必须在对应流式结束事件之前完成记录。输出 `finishes` 按槽位排列，结束时间以原采集器的 `end_ns` 为准。所有槽位完成、观察点关闭后才能导出。

## 独立核对设备映射

关联键可用非负整数、运行时短标识符或非负整数元组。若单一关联号在不同 Rank 或流上有重用，须用可核实的运行时字段组成唯一键。不要传入提示词、输出、路径或其他业务正文。原始关联键只用于内存连接，导出结果不含该键。

调用方须独立保存能将实际运行时任务与导出事件一一对应的关联证据，并在提交给记录器前核对。格式如下。

~~~python
mapping = {correlation_id: (physical_rank, csv_index)}
record = rec.export(mapping)
nodes = switch_rewrite_host.build(group, devices, record)
~~~

`csv_index` 从 0 开始，指向 [`exporter.load(...)`](../scripts/switch_rewrite_export.py) 返回的 `["timelines"][physical_rank]`。这个时间线覆盖**整次激活**，经过过滤后按设备域事件元组排序。物理 CSV 行号、组内序号、步内序号均不可替代它。先用真实关联证据找到对应条目，再保留它在整条时间线中的位置。若条目重复且无法区分，或一个关联号无法唯一定位实际任务，应停止本组的设备归因。禁止按最近时间或名称配对。

每组只传这一组的全部映射。缺项、多项、重复目标和无效索引都会被拒绝。成功导出一次后记录器封存。结果仅有 `group_index`、`host`、`device_deps` 和 `finishes`。设备编号为 `d{rank}_{csv_index}`。映射的唯一性检查不能证明调用方提供的映射真实。跨组去重、激活身份、时钟误差、设备步归属和槽位可达性由外层独立回放校验。

## 本地验证

在仓库根目录将 `scripts` 加入 Python 导入路径。以下实测仅覆盖指定原文的组批和字节校验。每组两个真实 CPU 区间显式相连。两次调用之间的空档留给未解释时间。没有加载模型或模拟设备，也没有写出逐请求明细。

~~~python
from time import perf_counter_ns
from switch_query_rewrite import corpus, _workload
from switch_rewrite_capture import _inputs
from switch_rewrite_host_capture import Recorder
from switch_chain_bounds import analyze

prompts = corpus()
plan = _workload(prompts)
for main, tail in zip(plan['batches'], plan['coverage']):
    width = main['batch']
    groups = main['groups'] + tail['groups']
    seen, counts = set(), 0
    for j, keys in enumerate(groups):
        rec = Recorder(j, width)
        begin = perf_counter_ns()
        with rec.span('schedule') as staged:
            group = {k: prompts[k] for k in keys}
            pins = {k: plan['prompts'][k] for k in keys}
        with rec.span('schedule', deps=[staged]) as checked:
            raw = _inputs(dict(prompts=pins), group)
        for i in range(width):
            rec.finish(i, deps=[checked])
        span = perf_counter_ns() - begin
        events = rec.export({})['host']
        for event in events:
            event['start_ns'] -= begin
            event['end_ns'] -= begin
        result = analyze(events, span)
        assert result['critical_ns'] == sum(e['end_ns'] - e['start_ns'] for e in events)
        assert result['critical_ns'] + result['unattributed_ns'] == span
        assert list(raw) == keys
        seen.update(keys)
        counts += len(keys)
    assert seen == prompts.keys() and len(seen) == 357
    print(width, len(groups), len(seen), counts - len(seen))
~~~

四列依次为批宽、批次数、原始行数、补位数。四档实测依次输出 `1 357 357 0`、`5 72 357 3`、`8 45 357 3`、`16 23 357 11`。共 497 组，所有整组窗口都等于已知链时长与剩余时间之和。这里无法判断任何模型的推理性能。

~~~sh
python -B -X utf8 tests/switch_extras/switch_rewrite_host_capture_cases.py -v
~~~

[测试](../tests/switch_extras/switch_rewrite_host_capture_cases.py)使用真实 Python 线程、单调时钟及内存流式回调检查并发与隐私。另用隔离的整数样例检查图接口和错误映射的拒绝行为。两者都不创建生产采样或性能回执。

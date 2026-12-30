# vLLM Ascend 工作进程探针

[前端桥接](../scripts/switch_ascend_probe.py)将 [Rank 运行器](SWITCH_RANK_RUNTIME.md) 接到同步 V1 引擎的 `collective_rpc`。[工作进程插件](../scripts/switch_ascend_probe_worker.py)可独立分发。两个模块导入时均不加载框架或查询设备。只在已授权、独占且已完成预检的引擎会话中显式调用 `attach`，不得把此操作用于无授权的软件环境检查。

## 接入位置

核对现场两套解包镜像中的 V1 接口后，使用 `NPUWorker.execute_model` 和独立的 `sample_tokens`。通过 `WorkerWrapperBase` 进入时，只在它持有的实际工作进程对象上安装探针，保留外层缓存处理。对照角色不加载优化补丁，三臂都使用相同观测点。给每个进程提供同一份经审核的插件，保持官方镜像和框架文件不变。

~~~python
from switch_ascend_probe import attach

# 仅供获准的运行器在已加载的同步引擎中调用
owner = attach(
    engine, sample_sha256=sample, arm=observed_arm, config=observed_config,
    chunked_prefill=actual_chunking, worker_pins=reviewed_sources,
    timeout_s=30, patch=None,
)
~~~

`reviewed_sources` 有 `worker` 和 `runner` 两个字段，分别是预检留存的实际工作进程类和模型运行器类所在文件的 SHA-256。必须由前端独立核实模型、框架、镜像和业务设置。插件在进程中重新读取实际源码，核对清单和入口函数。运行器绑定 `owner.engine`，提供 `owner.workers()`，并将 `owner.metadata` 私有留档。释放时先由 Rank 运行器撤销处理并检查恢复，再在宿主的清理路径调用 `owner.close()`，最终停止引擎并确认进程资源已释放。

## 证据来源

| 检查 | 实际读取位置 |
|---|---|
| 拓扑与版本 | 工作进程 PID、设备索引、world、DP、PP、TP 通信组坐标、Worker 与 ModelRunner 源码、当前插件代码 |
| 运行参数 | 工作进程的并行和调度配置、上下文上限、前缀缓存、推测宽度、分块预填充。要求关闭异步调度与前缀缓存 |
| 输入身份 | 前端 `add_request` 的内部返回 ID、调度器 `scheduled_new_reqs` 中的实际请求和完整输入 ID 摘要。内部随机后缀按实际返回值一一核对 |
| 执行步 | 在实际调用前冻结 `num_scheduled_tokens`、草稿数量和新请求。记录完整的 `execute_model` 到 `sample_tokens` 进程时间窗。校验同一 Linux 启动实例和单调时钟域 |
| 提交数量 | 从前端本步累计结果计算每个请求的增量，只关联包含这次工作进程执行的同步调用。若该 Rank 也持有采样结果，则额外核对两端提交数。拒绝隐藏多步、未知延迟返回、输入变更和未关联提交 |
| 内存 | 卸载时读取该进程对应设备的 PyTorch NPU 分配器 `max_memory_reserved`。包含自进程启动以来的峰值，不涵盖分配器外部的所有设备内存 |

逐组再交[执行协议](SWITCH_REWRITE_EXECUTION.md)重查槽位、首批并行性、TP 同步、PP 因果、可见 token 时序、草稿上限与调度预算。没有原始工作进程步时不能从 TTFT 或计划配置推算。当前只接受同步、同主机、可取得完整参与进程集合的执行模式。异步引擎核心、未对齐的 PP 微批或缺少部分 DP 副本时保留缺件状态。

## 回退与失败

观察包 1.5.0 在 0.30.0 的同步子进程中，于首个请求前检查实际生效的调度方法和延迟 Prefill 的方法来源。外置 DP 各前端必须独立以 DP1 运行，调度器不得推迟 Prefill。核对最大并行请求数、上下文、分块阈值及调度预算。调度上限未设置时，按该版本实现使用 `max_num_batched_tokens`。显式上限和生效值都须与本次批准的预算相符。冷缓存路径拒绝启用 Mamba 缓存对齐，避免在观测前就改变分块边界。

首次请求前经 RPC 对照每个工作进程和前端的实际图模式、KV 字节、Mamba 缓存模式与调度配置，核对 Rank、设备、TP 和 PP 坐标、探针来源及工作进程源码。关闭引擎前再次读取并比较含进程身份的摘要。额外检查放在计时区间外。因配置漂移、任一 Rank 缺失、重复或来源不符而终止时，保留失败记录并复核资源释放。无法通过上述核验的框架扩展调度器需单独审查。

本地可用 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_policy_cases.py'` 复查手工改动单个 Rank 的图子模式、KV 容量、Mamba 模式、调度器限额，以及首尾快照和撤销行为。另用 `switch_ascend_inventory_cases.py` 复查新增文件的逐项变更。解包镜像的源码核对和 CPU 进程回归不提供实际 NPU、吞吐或精度证据。

观察包从 1.3.0 起在挂载、快照和独立检查时读取每个 Rank 的 `long_prefill_token_threshold`。启用分块时必须是与审核值 `prefill_chunk` 相等的正整数，且不超过上下文上限。禁用时要求严格的整数零，搜索空间中未生效的候选值不参加比较。固定批、筛选、质量、独立 Profiling、上游状态检查和外置 DP 复核使用同一个参数投影。

反例中前端声明 64，单个 Rank 实际变成 32。短输入的出词数与顺序仍可完全相同，旧版只比对开关会漏检。现在即使短输入没有碰到阈值也拒收，撤销已挂载的观察器并确认引擎关闭。保留无效证据，核实版本和释放后再安排下一轮。更新[观察包](SWITCH_ASCEND_DELIVERY.md)后重新审核摘要、激活身份及受影响的计划。回退应将控制器和观察包同时退回此前的配套提交。

`patch` 默认关闭。显式传入的独立受审工厂只能在工作进程返回具有 `enable(pin)`、`active_sha256()`、`disable()` 的补丁对象。新优化臂必须回读激活摘要，卸载后恢复空值。探针退出时只移除自己安装的实例方法，复核原方法。检测到第三方替换时停止验收，保留第三方修改。探针卸载、优化补丁回退和引擎资源释放分别检查。

## 整批回执的一致性

使用[外置 DP](SWITCH_ASCEND_REPLICAS.md)时保留副本内原始记录。按有序授权映射到全局 Rank，并交叉核对实际请求路由。PP 批队列可能在后续前端调用中交付先前提交的工作。此时以明确匹配的队列提交和完成时间为界，每个工作进程仍使用自己的原始起止时间。

每步的正采样数都要能回查到本 Rank 同一步的调度请求。允许未参与采样的 PP 阶段返回 `None`，允许空闲槽返回整数零。拒绝额外的非零采样、负数、浮点数以及会与 0 或 1 相等的布尔值。

工作进程读取后即清空本组记录。宿主先核对全组的批次序号、激活摘要、Rank、DP 副本、PP 阶段和 TP 通道，再交付任一结果。已复现末个 Rank 回执失败后重读得到前一个 Rank 记录的情况。现在任一进程读取或关联失败，整组作废，禁止重读已清空的记录。仍可撤销本会话的探针并清理资源。保留失败证据，重新采集须另行核对窗口和预算。

## 本地验证

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p switch_ascend_probe_cases.py -v
~~~

[测试](../tests/switch_extras/switch_ascend_probe_cases.py)启动两个独立的 CPU 子进程，实际传递 RPC、同步、安装和恢复实例方法，执行两组调度、复核结果、关闭进程，并检查来源和时钟错误、输入变更、越界时间、提交不符及撤销失败。调度载荷、模型输出、设备身份和分配器读数使用夹具。未运行设备推理，不能作为实际 Rank、显存或吞吐证明。

# vLLM-Ascend 独立分 Rank 采集

启用目标端多副本时，参照[同步步复采与反馈](SWITCH_PROFILE_SYNC.md)核实调度顺序、时钟、导出列和下一次候选。更新工作进程后重新构建并审核观察包。

[采集会话](../scripts/switch_ascend_profile.py)接入[统一换模入口](SWITCH_CYCLE.md)的 `runtime.open_profile`。引擎由已获授权的本地运行器持有。本模块导入和构造不加载 vLLM、torch_npu 或模型，不申请设备或签发授权。只有专属空闲引擎可以交给会话。采集与固定批计时分开进行。

```python
from switch_ascend_profile import Session

def open_profile(run_id, settings):
    return Session(
        run_id, settings, launch=launch_private_engine,
        inspect=read_engine_settings, close=close_private_engine,
        prompts=tokenized_profile_batch, worker_pins=reviewed_sources,
        timeout_s=120,
    )
```

- `launch()` 在宿主已核实授权、费用和独占权之后返回同步 V1 引擎或有强制截止机制的专属进程代理。宿主负责确保阻塞的引擎、RPC 和原生采集器能被终止。启动函数在返回句柄前抛错时由它清理已创建的部分。
- `inspect(engine)` 返回实读的 `settings` 与 `identity_sha256`。源码摘要 `worker_pins` 含 `worker` 和 `runner`。实际实例类型定位的文件、探针源码、实际调度设置或拓扑不符时拒绝采集。
- `prompts` 是固定的输入 token ID 批。每行至少两个 token。每次对照使用完全相同的预分词结果。独立诊断使用贪心采样，实采请求最多 129 个输出 token。单步入口默认两步预热、一步 Prefill 和四步稳态 Decode，开启前缀缓存时实采前清空该专属引擎的缓存。采用目标端同步布局时，[分块计划](SWITCH_PROFILE_SYNC.md)根据输入长度和配置调整预热、纯 Prefill 与混合步数。要求每步所有请求都参与，暂不支持排队、抢占恢复或复用前缀。
- `close(engine)` 必须在确认资源已经释放后返回 `True`。运行器独立结算。采集器回执不能充当托管资源释放凭据。

## 激活和回退

1. 前端使用同步 `collective_rpc` 给每个进程安装[工作进程插件](../scripts/switch_ascend_profile_worker.py)。该模块和 [Rank 探针](../scripts/switch_ascend_probe_worker.py)一起加入已审核的临时导入路径。未收到安装调用时不修改框架。仅在该独占实例的 `model_runner` 上覆盖 `execute_model` 和可用的 `sample_tokens`。单个引擎不得叠加固定批探针或其他运行时改写。
2. 插件读取 `scheduler_output`，核对输入摘要、内部 ID、实际 token 数与新请求集合。允许 V1 追加的请求 ID 后缀。各副本内的 TP 和 PP 进程必须看到相同请求，所有副本合并必须完整且无重复。多步时核对缓存请求的计算位置、每步实际输入和累计输出。异步调度、缓存复用、缺席 Rank、未在计划中的混合阶段或任务数漂移都会中止本次分析。
3. 同一 Linux 启动实例下，执行前后在工作进程内同步并采集实时时钟窗口。若采样另由 `sample_tokens` 完成，窗口延伸到该调用完成。每个窗口使用独立高分辨率单调时钟复核经过时间。预热不采样。实采开启 `torch_npu.profiler` 的 CPU/NPU 活动和输入形状，支持时使用 Level1 和 PipeUtilization。每步提交 `step()`，关闭时同步执行导出分析。
4. 将原始任务表保留在仓外空目录的 `raw/rank-N/`。前端与进程独立核对同一份 CSV 和窗口摘要，复用[原始采集与配对分析](SWITCH_REPROFILE.md)。要求该 Rank 设备编号一致，每个实采窗口至少有一条完整定时任务。导出使用不同时间域或逻辑设备编号映射不一致时中止。不得猜测偏移、拼接不同时钟或修正实测值。
5. 退出时尝试关闭每个已开的采集器，撤销实例覆盖，核对方法恢复，使用外部请求 ID 列表撤销尚未完成的本批请求，再由宿主关闭引擎。关闭失败不可放行。提前终止后保留失败原件，先核对宿主账本。

## 核验范围

对照现场两个 V1 源码版本的调用形式，包括 `collective_rpc(method, timeout, args)`、分离的 `execute_model` 与 `sample_tokens`、列表式 `abort_request` 及同步 `tensorboard_trace_handler`。对 0.30.0 的 V1 源码另行只读核对过 `v1/core/sched/output.py` 中缓存请求的 `req_ids`、`resumed_req_ids`、`num_computed_tokens`，以及 `v1/core/sched/scheduler.py` 写入的阈值与逐请求位置。现场返回顺序和设备行为仍须获准后实测。

本地执行 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_profile_cases.py' -v`。用双线程、显式合成标识的任务表检查预热、采样、原始解析、分 Rank 清理、源码漂移、混合调度、时钟、导出和回退。测试不启用 NPU。同步会改变执行时序，窗口只用于诊断，不作吞吐、精度或发布证据。

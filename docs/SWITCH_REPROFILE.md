# 从首次采集到优化后复测

`scripts/switch_reprofile.py` 由已授权的执行器显式调用。它安排预热、Prefill 和连续稳态 Decode，核对每个秩的实际执行窗口，自动把设备任务交给 [switch_profile](SWITCH_PROFILE.md) 分析。优化后重新执行同一组步骤，比较瓶颈类别与份额。模块本身不连接环境，不启动模型，不授权设备。

## 两次调用

下面是执行器内部的 Python 接线示例。`step`、`capture` 是运行方提供的可信回调，`control` 与 `candidate` 是经过核对的处理方案 SHA256。用新目录保存每次运行。`identity` 是剔除单项处理差异后，模型与权重、框架、硬件拓扑、精度、输入、Batch、时钟域及采集配置的联合 SHA256。执行器要单独验证激活证据和这些事实。

```python
from switch_reprofile import collect, reprofile

baseline = collect(
    before_path, run_id=before_id, identity_sha256=identity,
    treatment_sha256=control, expected_ranks=ranks,
    step=step, capture=capture, warmup=2, prefill=1, decode=4,
)
if baseline["status"] != "collected":
    raise RuntimeError("baseline capture failed")
# 由外层切换方案、核对每个工作进程、独立测量目标，并重新确认授权。
comparison = reprofile(
    before_path, after_path, run_id=after_id, identity_sha256=identity,
    treatment_sha256=candidate, step=step, capture=capture,
    target="decode", goal_met=independent_goal_met,
)
```

`reprofile` 在调用任何新工作前重新分析基线并核对身份，强制沿用秩数和各阶段步数。它只重新采集一次，写出 `receipt.json`、`pair.json` 与受限的 `raw/` 目录。运行标识只能包含英文、数字、横线和下划线，最长 80 字符。SHA256 使用非零的 64 位小写十六进制。不要将原始任务、设备映射、时间戳或原始回执提交到代码仓。

## 回调约定

- `step(run_id, phase, index)` 实际执行一个模型步并返回所有秩的字典列表。每行恰好含 `run_id、phase、step、rank、device、tokens、start_ns、end_ns`。`step` 从 0 开始全程递增，秩是从 0 开始的连续整数。`device` 使用本秩 CSV 中导出的编号，允许多个秩各自看到设备 0。
- 普通入口阶段顺序固定为 `warmup`、`prefill`、`decode`。预热在 profiler 上下文外。每个计入分析的阶段要求实际 token 数稳定且各秩一致。运行方应依据实际调度元数据判断阶段，剔除混合批、边界批与未满批，不得把预期计划直接当作采样结果。
- 回调在设备工作边界同步，并返回与本秩设备任务时间线同源的整数纳秒。不要将单调计时器与绝对时间戳混用。各秩分别裁剪窗口，不跨卡相加。窗口重叠、缺秩、空窗、无计时任务或设备编号漂移都会失败。
- `capture(raw, run_id, expected_ranks)` 返回上下文管理器。进入时开始采样，退出前完成导出。返回的会话若非 `None`，每个测量步后会调用一次 `session.step()`。每秩写入 `raw/rank-0/`、`raw/rank-1/` 等独立目录，可包含嵌套导出。各秩按 `task_time`、`kernel_details`、`op_summary` 顺序取首个存在的 CSV 文件族，该族每秩限一份。选中字段的格式见 [时间线输入说明](SWITCH_PROFILE.md)。分析仅在临时副本中把各秩设备编号换成秩编号，保留原始数据。
- 单工作进程可以在授权后传入 `capture=torch_npu_capture`。它仅在进入上下文时加载 `torch_npu.profiler`，请求 CPU 和 NPU 活动及形状输出，关闭调用栈和内存采集。要求现场导出器能在退出时提供支持的任务 CSV。多秩由已授权驱动逐个工作进程创建、同步和关闭采集器。单个协调进程的 profiler 无法覆盖其他进程。
- 秩数 1–64，普通入口预热与 Prefill 各 1–16 步，Decode 2–128 步。单次默认预算 120 秒，上限 600 秒，读取的任务表合计不超过 512 MiB。时间预算在回调边界和分析结束检查，阻塞回调和原生调用的强制超时由外层执行器负责。

## 判定与下一轮

已有两份采集时可离线复核。以下命令在仓库根执行，第二条为纯本地合成回归。

```sh
python -B scripts/switch_reprofile.py pair BEFORE AFTER --target decode
python -B tests/switch_extras/switch_reprofile_cases.py -v
```

`pair` 重新分析两次原始导出，核对原始文件、窗口、脚本和分析报告摘要。普通入口要求协议、负载、秩、各步设备及 token 数一致。运行标识、处理方案和分析证据须不同。任何秩复用旧任务表都拒绝。摘要可以发现数据漂移，不能替代外部来源审计和受信回执保存。

[目标端同步布局](SWITCH_PROFILE_SYNC.md)允许将同一批有序输入按不同阈值分块。预热与正式采集各遍历一次输入，允许 `prefill` 和 `decode` 之间出现已验证的 `mixed` 步。计划由输入和配置推导，工单不得手填扩展步数。要求逻辑负载、资源和稳态解码步数保持一致，逐步重建各自的调度。

| 结果 | 后续动作 |
| --- | --- |
| `compared` 且独立目标未达标 | `next_round=true`、`next_action=replan`，结合新热点重新选择候选 |
| 两次调度的物理步骤不对齐 | `inconclusive` 和 `review_schedule`，保留原件和各自的诊断，不推断瓶颈转移 |
| 主导类别不明确 | `inconclusive` 和 `recapture`，先复核测量窗口与秩间分歧 |
| 独立目标达标且归因明确 | `stop`，继续独立质量和治理验收 |
| 导出失败、证据复用或身份漂移 | `failed` 和 `inspect_failure`，阻断候选更新。运行失败回执保留阶段和异常类型 |

`phases` 分别给出各阶段的前后主导类别、`shifted` 和份额差值。份额变化无法直接推出推理加速比。`goal_met` 默认关闭，仅由独立性能和质量判据提供。`next_round` 是外层决策输入，不会自动占用设备。合成回归只覆盖协议和判定，未做真实设备导出验证。`deployment_permitted` 始终为 `false`。

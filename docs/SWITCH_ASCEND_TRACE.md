# 逐层服务状态采集

[采集控制器](../scripts/switch_ascend_trace.py)消费[两阶段状态工单](SWITCH_ASCEND_STATE.md)。[Worker 组件](../scripts/switch_ascend_trace_worker.py)导入时不加载 Torch，也不挂钩。所有改动限于当前模型实例。逐层复制和指纹计算会同步设备，不能和正式性能计时或 Profiling 混跑。

**运行范围**为独占、同步、Eager 的单条文本请求。必须关闭前缀缓存、图执行和 MTP，并保证一次完成短 Prefill。先核对原生臂和已审核的上游适配臂。禁止用单 Rank 或 CPU 结果代替 TP4。

## 多 Rank 采集

目标 27B 的 TP4 工单使用[多 Rank 宿主](SWITCH_ASCEND_TRACE_HOST.md)。先用[接口准备工具](SWITCH_ASCEND_TRACE_INTERFACES.md)冻结真实上游调用和精确的源码身份。只对核对过的 V1 0.30.0、BF16、单机单 TP 组执行。每次重复由宿主单独授权、启动、结算和回退。版本、布局、进程或预算不符时保留待验。

1. [驱动](../scripts/switch_ascend_trace_driver.py)将外部请求和 V1 分配的内部请求 ID 配对，使用独立的固定步数贪心探针。每步核对完整前缀、实际输入 ID、缓存命中数、停止条件、采样 token 和末位 logits。诊断用固定步数不改变正式测试的停止协议。
2. 每个进程复核观察包、实际模型所在设备和八个相关框架文件摘要。[读取器](SWITCH_ASCEND_TRACE_READER.md)按原生页表和当前请求选中有效槽，核对 GDN 状态索引与卷积读写索引。用转置视图读取 V1 的递归状态和实际卷积历史。禁止同步整池数据或收集其他请求的状态。
3. [工作进程入口](../scripts/switch_ascend_trace_rpc.py)使用 TP 组已有的 Gloo CPU 通道。先核对有序成员、请求摘要、层号、时间步、形状和类型，再交换有效分片。[合并规则](SWITCH_ASCEND_TRACE_MERGE.md)先按角色重排卷积通道，核对复制头，按逻辑头顺序拼接。每个 Rank 独立计算完整摘要，任何分歧都拒绝。单个 Rank 失联时需要外层硬截止和本次进程组清理。
4. 新协议 `switch-ascend-paged-trace/v1` 仅接受无推测解码的卷积历史宽度 `kernel_size - 1`。原有完整核宽协议独立保留，两臂禁止混用。每份摘要绑定逐 Rank 记录和工单。重放时核对各进程的层数、完整步数、设备、运行 ID、状态和释放证明。缺进程、换序、复用记录或擅改摘要均不能通过。

## 单 Rank 服务端调用约定

受信主机持有经独立审核的工单摘要和运行时摘要。每次采集都使用私有新目录，预置 `bindings.json` 和待核验接口源码。报价和筛选需要不同目录。独立授权并具备服务端适配器后，才可调用下式。

```python
from switch_ascend_trace import collect

report = collect(
    folder, ticket, ticket_sha256=pinned_ticket,
    runtime_sha256=native_runtime, author=author,
    authorize=authorize, activate=activate,
)
```

- 每臂每次重复由调度器独立审批。只有对具体请求完成权限、时限、预算及空闲资源核验，`authorize(permit)` 才能返回该请求摘要。直接返回摘要不构成授权。
- `activate(arm, permit)` 是受信服务宿主提供的上下文管理器，负责独占租约、真实加载路径核验、应用指定接口或配置、回退和结算。它交出可修改的会话字典。进入时需提供 `arm`、独立的 `request_id`、`activation_sha256`、`weights_sha256`、`runtime_sha256`、`binding_sha256`、`fresh=True`、`released=False`、真实 `torch.device`、`model`、按顺序的解码层 `modules`、`reader` 和 `drive`。原生臂的绑定值为 `None`。适配臂的值对应已核对的激活清单与检查记录。退出时写入 `released=True` 及独立 `release_sha256`。失败时宿主仍必须回退并核实资源释放。
- `drive(prompt_ids, decode_steps)` 是同进程、逐步推进的迭代器。在真实引擎完成一次前向、末 token 投影和采样后立即产出 `{"request_id": rid, "token_id": sampled_int}`。控制器检查前一个样本后才允许下一次前向。采样必须使用确定性贪心路径，不能传入预计算的输出或一次性生成全部步骤。
- Worker 使用模型前置钩子检查输入 ID 和连续位置。纯文本三轴位置须逐轴相同。每层只允许实际顺序调用一次。接受完整隐藏态，或输出为双元组时按 `hidden + residual` 复原。只临时包装该实例的 `compute_logits`，核对投影输入与刚完成的末 token 隐藏态、完整词表 logits 及实际采样。控制器在 `finally` 里调用 `release()` 检查方法和钩子是否恢复。

## 缓存读出契约

`reader(request_id, layer, kind, length)` 必须从当前运行器实际分配信息取回指定请求、指定层的视图，返回字典中的 `request_id`、`layer`、`length` 必须与查询一致。它在每步结束及下一步开始前被调用。块表、槽位及请求归属均应由框架独立获取。不能从预期长度伪造一致的映射。

| 层类型 | 必须返回的额外字段 | 计算指纹的逻辑范围 |
|---|---|---|
| `full_attention` | `key` 和 `value` 按 [块数, 块长, KV 头数, 头维] 排列，`block_ids` 为按逻辑次序排列的有效块，`slot_mapping` 为有效前缀逐 token 物理槽位 | 逐块截取，最后一块只取有效位置，按 [1, KV 头数, 有效长度, 头维] 重组 |
| `linear_attention` | `conv` 按 [槽数, 通道数, 卷积核长度] 排列，`recurrent` 按 [槽数, 头数, K 维, V 维] 排列，`slot` 与 `state_index` 分别来自当前请求分配与实际状态索引 | 两份状态各只取同一有效槽，保留前导维 1 |

拒绝重复块、额外填充槽、越界、重叠存储、前缀块迁移、非有限值和步间状态变化。允许槽间保留未使用的空间，单槽内部只允许稠密轴置换。对选中的 FP16、BF16 或 FP32 张量用连续原始字节计算 SHA-256。指纹保留形状与类型。输出不保存张量或生成内容。

共享或量化 KV、动态换页、序列并行、图捕获和多模态请求仍待适配。禁止用物理存储摘要替代逻辑状态。尚无真机采集通过结论。

## 复核与失败处理

`switch_state_trace` 逐步核对前一 token、缓存交接、层数、形状、重复一致性和两臂差异。`service-observation.json` 保留每次激活、运行及释放摘要。调用方独立保存报告中的 `observation_sha256`。首次不一致写入 `first-difference.json`，不得将中断或回退失败作为验收结果。成功后仍需独立审核 `result.json` 并按 [状态工单](SWITCH_ASCEND_STATE.md) 执行 `verify`。此处不生成审核同意、业务精度或性能结论。

[专项测试](../tests/switch_extras/switch_ascend_trace_cases.py) 在小型 CPU 解码器上实际执行 Prefill 和连续 Decode，验证分页顺序、状态交接、隐藏态与投影对齐、异常回退及 ZIP 导入。CPU 输出限于 `offline`。服务入口在安装前会拒绝 CPU 会话。

四进程复现使用 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_trace_group_cases.py' -v`。分别测试进程间 FileStore 数据交换与实际 Gloo 通信。本地四个 CPU 进程执行小型前向、两步 Decode 和错层拒绝。若 PyTorch 无可用的 Gloo 设备，对应测试显式跳过，FileStore 只用于测试。生产采集没有 FileStore 回退。

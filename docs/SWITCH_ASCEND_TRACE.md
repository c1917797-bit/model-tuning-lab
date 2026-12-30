# 逐层服务状态采集

[采集控制器](../scripts/switch_ascend_trace.py)消费[两阶段状态工单](SWITCH_ASCEND_STATE.md)。[Worker 组件](../scripts/switch_ascend_trace_worker.py)导入时不加载 Torch，也不挂钩。所有改动限于当前模型实例。逐层复制和指纹计算会同步设备，不能和正式性能计时或 Profiling 混跑。

**适用范围**为独占、单 Rank、同步、Eager 的单条文本请求。必须关闭前缀缓存、图执行和 MTP，并保证一次完成短 Prefill。仅支持完整的非分片状态与词表。当前控制器明确拒绝 TP、PP 或 DP 大于 1 的工单。Qwen3.6/3.8 27B 的 TP4 基线不能直接用此入口采集。切换成 TP1 会改变工单、显存需求与实测身份，不得用其代替 TP4。

## 服务端调用约定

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

拒绝重复块、额外填充槽、越界、重叠存储、前缀块迁移、非连续物理缓存、非有限值和步间状态变化。对选中的 FP16、BF16 或 FP32 张量用连续原始字节计算 SHA-256。指纹保留形状与类型。输出不保存张量或生成内容。

本轮没有对接具体 vLLM Ascend 版本的块表读取与租约驱动，也没有验证 NPU 上的张量格式。多 Rank 分片的跨进程拼接、共享或压缩 KV、重排后的分页、量化缓存、卷积核缺一列的布局、序列并行、图捕获和多模态位置映射均不在此契约内。上述情况须先审定实际逻辑映射，不能用物理存储摘要替代。服务宿主还须证明权重与激活来源，采集器只对照已绑定的摘要和当前设备上的参数。

## 复核与失败处理

`switch_state_trace` 逐步核对前一 token、缓存交接、层数、形状、重复一致性和两臂差异。`service-observation.json` 保留每次激活、运行及释放摘要。调用方独立保存报告中的 `observation_sha256`。首次不一致写入 `first-difference.json`，不得将中断或回退失败作为验收结果。成功后仍需独立审核 `result.json` 并按 [状态工单](SWITCH_ASCEND_STATE.md) 执行 `verify`。此处不生成审核同意、业务精度或性能结论。

[专项测试](../tests/switch_extras/switch_ascend_trace_cases.py) 在小型 CPU 解码器上实际执行 Prefill 和连续 Decode，验证分页顺序、状态交接、隐藏态与投影对齐、异常回退及 ZIP 导入。CPU 输出限于 `offline`。服务入口在安装前会拒绝 CPU 会话。

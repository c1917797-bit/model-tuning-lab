# Ascend V1 逐层状态读取器

[读取器](../scripts/switch_ascend_trace_reader.py)给[逐层观察器](SWITCH_ASCEND_TRACE.md)提供当前 Rank 的原设备视图。仅适用于已审核的 vLLM 0.30.0+empty 与 vLLM Ascend 0.30.0，单条文本、同步 Eager、BF16、无 MTP、无前缀复用、无上下文或流水线或数据并行。Mamba 只接受无缓存复用模式。软件版本检查不能替代[镜像和调度授权核验](SWITCH_ASCEND_HOST.md)。导入不初始化 Torch 或框架，不加载模型，不改动缓存。

## 调用顺序

每个受信工作进程用实际内部请求 ID 创建一次 `Reader(worker, spec=spec, request_id=rid, layout=layout)`。从冻结工单的 `integration_request.state_probe` 取 `spec`。用[按头合并模块](../scripts/switch_ascend_trace_merge.py)的 `make_layout(case)` 获取维度和 TP 并行度。观察器绑定 `reader.model` 和 `reader.layers`，仅在模型真实前向的上下文中按层序调用 `reader(rid, i, kind, length)`。

1. 先完成整个 Prefill，再读取一次全部层。
2. 每次 Decode 前读取上一步的有效长度。此时调度器已分配本步新位置，校验该分配，但不把新位置纳入旧缓存。
3. 同一 Decode 结束后复查分配，增加一个有效 token。任何层序、输入、分配、绑定或底层存储变化都令该次采集失败。失败后不得继续复用读取器。

## 两类状态

- 先将 `input_batch.req_ids`、`req_id_to_index`、请求记录、原始输入 ID 摘要、已计算长度和 `query_start_loc` 对齐，再由每层实际名称查找唯一调度组与前向元数据。
- 全注意力使用实际调度块、内核块长和块表检查物理页。将当前输入的 `slot_mapping` 与运行器的实际写槽对照，只保留已观测的有效写入。若有填充，额外槽必须全为 −1。核对页长度、局部头数和头维后，将头在前的 HND 张量按视图转回位置在前。两个轴长度相同且无法区分时拒绝读取。
- 线性注意力要求请求分配、GDN 非推测索引、卷积索引与查询边界一致。Prefill 同时核对无历史状态。物理卷积尾部仅保留卷积核长度减一行，将其转为通道在前的视图。递归状态从 V、K 顺序转为 K、V，方阵也要转置。只允许槽之间有间隔，拒绝行内压缩、重叠行及错位的后端布局。

读出的视图保留实际页号和槽号。由观察器只取活动行，再在正确 TP 顺序下合并。读槽会同步设备，不能与性能计时或 Profiling 混跑。出现不支持的变体时保留待验，禁止伪造写槽或用补零补足卷积历史。

## 离线复核

在仓库根执行 `python -B -X utf8 tests/switch_extras/switch_ascend_trace_reader_cases.py -v`。[专项测试](../tests/switch_extras/switch_ascend_trace_reader_cases.py)使用真实 CPU 张量和构造的运行器元数据，覆盖非单调页号、一个调度块拆分多个内核页、跨页前后、混合状态内存间隔、两种物理头布局、错请求、槽位漂移和额外写入。其结果不能证明实际服务的块表、设备格式、首处分歧或精度。真机仍须逐 Rank 验证读取、合并、禁用和释放。

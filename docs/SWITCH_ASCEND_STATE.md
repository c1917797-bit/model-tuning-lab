# Ascend 两阶段逐层状态审核

[离线入口](../scripts/switch_ascend_state.py)把两个本地检查点、目标分词器、基线配置及已审适配目录绑定到逐层探针。它读取本地权重文件并计算摘要，不加载模型、不分配设备、不生成实测结果。输出应保存在私有审核目录，显式传入的 token ID 可能含业务内容。

## 先冻结报价阶段

先用 [双模型接入](../scripts/switch_pair_intake.py) 的 `intake(source, target, source_id=(name, revision), target_id=(name, revision))` 核对两个完整目录。将其 `draft.case` 和 `draft.catalog` 中的真实模型元数据及固定摘要合入目标配置和审核目录。补齐实际框架、硬件、基线、搜索空间、负载、适配选项与独立布局审核。分词器变化时需要新的目标参考答案。仅有历史配置或索引文件不能通过。

以下 Python 示例从仓库的 `scripts` 目录导入模块。输入对象来自受信调用方。

```python
import switch_ascend_state as state
from switch_trial import digest

quote = state.prepare(source, target, case, catalog)
quote_pin = digest(quote)
frozen_case = quote["case"]
```

默认使用已固定的 `query_rewrite.jsonl` 第一条原文，关闭额外特殊 token，复核整条编码摘要，再取前 32 个目标 token。此短前缀只用于检查状态交接。也可以传入 `prompt_ids`，一旦冻结，两个阶段须传同一组 ID。默认每臂重复 3 次，每次一次 Prefill 和 3 步 Decode。允许 1 至 512 个输入 token、1 至 16 步 Decode、2 至 5 次重复，还需符合模型上下文和逐层记录上限。

| 工单 action | 下一步 |
|---|---|
| `review_checkpoint` 或 `review_tokenizer` | 先处理布局审核或目标参考答案，再重建工单 |
| `review_implementation` | 新增组件或删除接口需单独审核，不能走此配置或接口适配路径 |
| `profile_and_tune` | 最小代价覆盖仅选择复用，无须创建适配证据 |
| `review_integration` | 冻结工单摘要和 `integration_request`，等待独立服务环境证据 |

只有 `review_integration` 进入下列流程。服务采集仍需单独授权。按 [既有适配协议](SWITCH_ADAPTATION.md) 保留 `bindings.json`、被核验的接口源码、`native.trace.json`、`adapted.trace.json`、两臂摘要、`result.json` 与有效的独立 `review.json`。两臂均运行目标权重。每步核对隐藏状态、逻辑 K/V 或卷积与递归状态、末位 logits、生成 token 及缓存交接。物理分页、分片和跨 Rank 合并需要服务侧可信采集器提供正确的逻辑形状。仓内 CPU 采集器的离线输出不能充当此证据。

服务侧可复用[逐层观察器](SWITCH_ASCEND_TRACE.md)的实例挂钩及撤销验证。单 Rank 和多 Rank 分开核对。在已审的 0.30.0 镜像中，TP4 使用[专用宿主](SWITCH_ASCEND_TRACE_HOST.md)冻结每个进程和物理映射。服务证据保留逐 Rank 释放记录，禁止用单 Rank 或 CPU 结果代替。

## 用第一份审核重建筛选工单

调用方应从独立留存的审核记录取回工单摘要与 `runtime_sha256`。新原生运行时摘要由 [Ascend host](../scripts/switch_ascend_host.py) 的 `identity` 计算。

```python
verified = state.verify(
    source, target, quote, ticket_sha256=quote_pin,
    integration=quote_folder, runtime_sha256=native_pin,
)
```

用 `frozen_case` 计算 `review["case_sha256"]` 并完成独立报价审核。审核还需旧模型最优配置及证据、硬件身份、候选和四档成本。第二阶段接收调度方固定的空初始分配及摘要，或接收已有 `Settlement.allocation_for` 回调。没有该分配时停在报价阶段。

```python
second = state.screen(
    source, target, frozen_case, catalog,
    review=review, review_sha256=review_pin,
    integration=quote_folder, allocation=allocation,
)
second_pin = digest(second)
```

`screen` 调用 [dispatch.prepare](../scripts/switch_large_dispatch.py) 重建候选报价，核对硬件、时钟、分配及空账本，再按 [周期引擎](../scripts/switch_cycle_engine.py) 加入 `rewrite_reserves_sha256` 和 `screen_allocation_sha256`。探针保持一致，但 case 和工单摘要改变。不得把第一份审核目录当作第二份。独立采集并审核第二份证据后调用下式。

```python
state.verify(
    source, target, second, ticket_sha256=second_pin,
    integration=screen_folder, runtime_sha256=native_pin,
)
inputs = dict(
    case=frozen_case, catalog=catalog, review=review, review_sha256=review_pin,
    integration=quote_folder, screen_integration=screen_folder,
)
```

传给 [运行器](SWITCH_ASCEND_HOST.md) 的仍是报价前冻结的 `frozen_case`。运行器独立重建筛选配置和预算，且需独立授权。此入口只支持空初始分配的 Ascend 流程，不恢复历史租约，不核发服务授权。验证通过仅表示本地证据与所固定的协议一致。业务精度与 [完整四档性能验收](../benchmarks/query_rewrite/README.md) 仍须分别完成。

[回归测试](../tests/switch_extras/switch_ascend_state_cases.py) 覆盖微型双检查点和两阶段工单、错误作用域与跨阶段复用，以及无权重的 27B 结构与共享 BOS/EOS 分词元数据。测试不代表服务采集或 27B 性能结果。

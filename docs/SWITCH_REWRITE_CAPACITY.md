# Query Rewrite 固定批容量预检

[单臂检查](../scripts/switch_rewrite_capacity.py)在执行前审查 [固定批计划](../benchmarks/query_rewrite/README.md) 能否容纳 357 条原始请求。每个批宽都检查前 320 行和补测 37 行。补位沿用开头 0、3、3、11 行，会实际占用对应档的批内位置、预填充和缓存预算。补位不增加独立请求数。

```python
from switch_rewrite_capacity import inspect

result = inspect(plan, tokens, case, cfg)
for row in result["batches"]:
    print(row["batch"], row["feasible"], row["reasons"])
    print(row["worst_request"], row["worst_batch"])
```

使用 [计划入口](../scripts/switch_query_rewrite.py) 的 `plan` 和本臂 [分词报告](../scripts/switch_rewrite_tokenizer.py) 的 `tokens`。准备标准 [switch-space/v1](SWITCH_SPACE.md) 案例 `case` 和同一臂实际配置 `cfg`。更新模型配置、架构、精度、硬件容量、基线与开关限制。各臂分别检查，尤其要对新旧分词器独立计算完整输入长度。

调用方核对语料、权重、分词器包、运行时、硬件与实际执行臂的绑定。这个函数不读文件，仅处理内存对象。正式分词报告须提供请求顺序、模型配置和分词器包摘要，以及各行的提示摘要、token ID 列表摘要和正整数输入长度。逐行核对提示，同一提示须产生同样的长度和 ID 列表摘要。只有 `max_position_embeddings` 和 `requests[key].input_tokens` 的简化字典可用于算术单测，无法建立分词器身份。

## 容量模型

1. 每条序列按未截断的输入长度加 `plan.max_tokens` 和 `cfg.mtp` 预留上下文。不得按预期提前停止减少输出上限。模型与分词报告位置上限不一致时拒绝，用较小值和 `max_model_len` 计算剩余位置。
2. 固定 Batch 为 B 时，全局并发必须至少为 B。依照现有规划器，`cfg.batch` 是每个 DP 副本的派发上限。假设按请求数均衡分流，每副本至多容纳 K = ⌈B / DP⌉ 条。每步取负载最大的 K 条之和，覆盖任意满足该均衡条件的分配。TP 和 PP 不提供额外的批位置。TP × DP × PP 必须与计划中的卡数相等。
3. 默认启用分块预填充，单条首块取输入长度与 `cfg.prefill_chunk` 的较小值。明确关闭时设 `case.chunked_prefill=false`，一次按整条输入计费。首步须能同时处理所有槽位，不允许排队、擅自切小已声明的块、减小固定批宽或重复套用前缀缓存。
4. 短请求预填充完毕后，首个输出已经产生。其余至多 `max_tokens − 1` 步，每步按 `1 + mtp` 个位置为该请求保守留量。长请求仍按剩余输入和分块上限推进。若全部请求只需一个输出，则不产生额外解码。只有进入解码时单槽需求可能回升，因此检查首步和各预填充完成点即可，无须逐 token 遍历很长的输入。纯解码上限仍按全部活跃序列核算。
5. 每档调用一次 `switch_space.estimate`。传入该档宽度、真实最长输入和输出上限，保留原配置的 `max_num_seqs`、`max_model_len` 及全部预算。单卡缓存按配置占满时估算，包含 16-token 对齐、KV、递归状态和 MTP 驻留开销。DP 副本之间不摊薄单卡内存。实际批组的对齐 token 数仅帮助定位高占用批次，不能缩减配置声明的保留量。

例如示例配置每步预算 8064 个 token，单条输入和预填充分块都是 1024。通用调度器的单块检查能满足，而 Batch 8 同时推进第一块需要 8192 个 token，超出 128。Batch 16 需要 16384，超出 8320。如果明确改变预填充分块上限，应重新冻结配置和运行身份，再独立检查四档。

## 如何读报告

`feasible` 汇总全部宽度。`batches` 固定为 1、5、8、16，每档单列 `reasons`、`estimate` 和 `sections.batches`、`sections.coverage`。行号、批号和步号从 1 开始。分区内 `demand_reasons` 只描述输入负载，自身为空不能证明该档通过。

| 字段或原因 | 含义 |
|---|---|
| `worst_request` | 最长输入的原始行号、所属批、所需位置和上下文余量 |
| `worst_batch`、`worst_prefill` | 峰值调度步和首块需求最大的批次，均按单副本预算比较 |
| `worst_context_batch` | 按单序列向上对齐到 16 token 后，最重副本的上下文位置上界 |
| `prefill_step_headroom` | 每步预算扣除预填充及混合步最大需求后的余量 |
| `context`、`position_limit_mismatch` | 位置不足或模型与分词报告位置上限不一致 |
| `arm_devices`、`workload_batch`、`concurrency`、`scheduler_capacity` | 计划卡数不符、副本派发或全局并发不足、序列槽配置冲突 |
| `first_prefill_budget`、`mixed_token_budget`、`token_budget` | 首步分块、混合调度或通用调度下限超出每步预算 |
| `prefix_cache`、`kv_capacity`、`hbm` | 前缀缓存未禁用、配置缓存不足、预留后显存不足 |

拓扑、架构和功能开关沿用通用规划器的拒绝原因。上游在检查显存之前拒绝时，`memory_estimated=false`，须先排除该错误再重算。格式错误、缺行、版本或摘要不匹配会抛出 `ValueError`。不沿用到达流、附带视觉输入或绑定其他负载的显式推测历史。常规 `cfg.mtp` 按原规划器限制检查。

这是带假设的离线容量估算。运行时若不能保证按请求数均衡分流、整批同步推进、禁缓存或分块上限生效，须重新审查。实际峰值、调度、运行速度和模型质量仍需独立证据。所有输出都保留 `device_requested=false`、`service_evidence=false`、`deployment_permitted=false`。

本地算术回归使用合成长度，不读取用户语料。

```sh
python -B -X utf8 tests/switch_extras/switch_rewrite_capacity_cases.py
```

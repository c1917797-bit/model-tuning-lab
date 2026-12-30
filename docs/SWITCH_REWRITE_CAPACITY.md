# Query Rewrite 固定批容量预检

带[异步筛选](SWITCH_ASCEND_ONBOARD.md)的 27B 工单须先核验目标清单与四组冷请求。单臂 `inspect` 仍拒绝直接传入时序。预检阶段为新模型的固定批单独计算容量，记录固定输入的 `case_sha256`、完整筛选工单的 `screen_case_sha256` 和时序的 `screen_traffic_sha256`。计价时三者都要核对。固定批可以在有路由证明时逐副本核算，异步筛选不能沿用固定槽位分配。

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
2. 固定 Batch 为 B 时，全局并发必须至少为 B。依照现有规划器，`cfg.batch` 是每个 DP 副本的派发上限。假设按请求数均衡分流，每副本至多容纳 K = ⌈B / DP⌉ 条。默认每步取负载最大的 K 条之和，覆盖任意满足该均衡条件的分配。已经绑定外置 DP 路由的受审固定批可按下述规则逐副本计算。TP 和 PP 不提供额外的批位置。TP × DP × PP 必须与计划中的卡数相等。
3. 默认启用分块预填充，单条首块取输入长度与 `cfg.prefill_chunk` 的较小值。明确关闭时设 `case.chunked_prefill=false`，一次按整条输入计费。首步须能同时处理所有槽位，不允许排队、擅自切小已声明的块、减小固定批宽或重复套用前缀缓存。
4. 短请求预填充完毕后，首个输出已经产生。其余至多 `max_tokens − 1` 步，每步按 `1 + mtp` 个位置为该请求保守留量。长请求仍按剩余输入和分块上限推进。若全部请求只需一个输出，则不产生额外解码。只有进入解码时单槽需求可能回升，因此检查首步和各预填充完成点即可，无须逐 token 遍历很长的输入。纯解码上限仍按全部活跃序列核算。
5. 每档调用一次 `switch_space.estimate`。传入该档宽度、真实最长输入和输出上限，保留原配置的 `max_num_seqs`、`max_model_len` 及全部预算。单卡缓存按配置占满时估算，包含 16-token 对齐、KV、递归状态和 MTP 驻留开销。DP 副本之间不摊薄单卡内存。实际批组的对齐 token 数仅帮助定位高占用批次，不能缩减配置声明的保留量。

例如示例配置每步预算 8064 个 token，单条输入和预填充分块都是 1024。通用调度器的单块检查能满足，而 Batch 8 同时推进第一块需要 8192 个 token，超出 128。Batch 16 需要 16384，超出 8320。如果明确改变预填充分块上限，应重新冻结配置和运行身份，再独立检查四档。

## 已绑定的固定批路由

在 0.30.0 的 Qwen3.5 架构受审工单中，[对照筛选](SWITCH_ASCEND_CONTROL_BUNDLE.md)先重建原始容量草案。明确选择外置 DP 后，再按实际派发顺序检查旧端处理臂及目标优化臂。对每个主测组、补测组和已绑定的校准组，按槽号对 DP 取余，分别累加首步和混合步需求并取最大值。保持原始输入顺序和补位。显存及 KV 容量保留保守上界。正式回放通过[逐组路由校验](../scripts/switch_rewrite_execution.py)核实真实槽位。撤销绑定、更换配置或路由证明不符时不能复用先前的放行结论。

合成反例为 Batch 16、DP2、单请求分块 1,024、每副本预算 2,048。输入 900、900 后接十四个 100，两个副本各需 1,600，旧上界误报 2,400。把两条长输入放在第 1 和第 3 槽，同一副本仍需 2,400，必须拒绝。可执行 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_capacity_cases.py'` 复查。通用入口、未绑定的草案、原生 DP1 和带到达时序的流量不套用此优化。

## 双端真实分词长度回放

使用 Qwen3.6 27B 和 Qwen3.8 27B 的两套分词文件，核对配置、357 行文件摘要与原文回解，`tokenizers` 版本为 0.22.2。关闭填充、截断和额外特殊 token。两端每行编码序列一致，输入长度为 1,806 至 3,986。对 DP2、DP4 和 4 档分块，逐步独立累加每个槽的分配，核对每端 3,976 组峰值。下表按每个副本的单步 token 数取最大值，包含主测组和补位组。

| 固定批宽 | 组数 | DP2 分块 1,024 保守与轮转 | DP2 分块 4,096 保守 | DP2 分块 4,096 轮转 |
| --- | --- | --- | --- | --- |
| 1 | 357 | 1,024 | 3,986 | 3,986 |
| 5 | 72 | 3,072 | 11,291 | 10,092 |
| 8 | 45 | 4,096 | 14,548 | 12,074 |
| 16 | 23 | 8,192 | 24,762 | 20,775 |

分块 1,024 时首块全部满载，路由收紧没有降低峰值。分块 4,096 时 Batch 16 的估计上界相差 3,987 个 token。这个差值只说明旧筛选可能过严。未测实际吞吐、显存或服务并发，未据此修改硬件预算。以下命令在仓库根执行，传入两个已核对的模型目录，仅在 CPU 分词。输出各列依次为 DP、分块、批宽、组数、保守峰值和轮转峰值。

~~~sh
python -B -X utf8 - "$OLD" "$NEW" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from tokenizers import Tokenizer
from switch_rewrite_dataset import corpus, schedule
from switch_rewrite_capacity import _group

texts = list(corpus().values())
primary, tail = schedule(range(len(texts)))
for path in sys.argv[1:]:
    enc = Tokenizer.from_file(str(Path(path) / "tokenizer.json"))
    assert enc.truncation is None and enc.padding is None
    ids = [enc.encode(q, add_special_tokens=False).ids for q in texts]
    assert all(enc.decode(a, skip_special_tokens=False) == b for a, b in zip(ids, texts))
    for dp in (2, 4):
        for chunk in (1024, 2048, 3072, 4096):
            for main, extra in zip(primary, tail):
                width = main["batch"]
                slots = (width + dp - 1) // dp
                pairs = []
                for group in main["groups"] + extra["groups"]:
                    x = [len(ids[i]) for i in group]
                    pairs.append([_group(x, slots, chunk, 0, 512, routed_dp=d)["step_tokens"]
                                  for d in (None, dp)])
                print(dp, chunk, width, len(pairs), *map(max, zip(*pairs)))
PY
~~~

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

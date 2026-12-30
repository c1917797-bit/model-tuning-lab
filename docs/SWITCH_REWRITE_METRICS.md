# Query Rewrite 固定批回放与筛选

正式引擎回放还要核对[调度轨迹](SWITCH_REWRITE_EXECUTION.md)。查看 `rank_steps_checked`、逐轮 `execution_timing` 与逐档 `phase_comparison`。输入、输出与计时三者缺一，均无法确认固定批实际执行。旧版本的预检和无轨迹回执不能用于这版引擎验收。

[计划入口](../scripts/switch_query_rewrite.py)固定原始语料和 ChatML 输入，[采集器](SWITCH_REWRITE_CAPTURE.md)记录各臂逐请求事件。[回放器](../scripts/switch_rewrite_metrics.py)只处理内存里的计划和回执，不加载模型、不分配设备、不读取原文。实际使用时由计划入口重新核对仓内语料，使用 `report` 复核主测和补测。

| 阶段 | 对照 | 候选 | 用途 |
|---|---|---|---|
| `batches` 首轮 | `new_native` | `new_optimized` | 比较相同新模型的原生和优化执行，检查输出一致性及每档性能 |
| `coverage` 补测 | `new_native` | `new_optimized` | 检查尾部请求与补位的输出，保留计时诊断，关闭比值及前门 |
| `batches` 换代对照 | `old_best` | `new_optimized` | 传完整首轮回执作为 `prior`，先重算首轮，再用新的成对测量比较 |
| `coverage` 换代补测 | `old_best` | `new_optimized` | 同样绑定首轮主回执，单独诊断旧模型和新优化的尾部请求 |

主测使用所有批宽都能整除的相同有序请求，数量为 80 的正整数倍。357 行协议取前 320 行，余下 37 行在每个阶段的主测后单独补测。Batch 1、5、8、16 分别从主测开头补 0、3、3、11 行。补位沿用原请求编号，不能计为新增样本。补测各档为 37、8、5、3 个批次，禁止并入主表。

按表中顺序保留四份私有回执。单独调用 `verify(..., section="coverage")` 只能诊断当前补测。把主测和补测配对后，可验证共同时间顺序、激活身份和补位输出。完整回放还会验证第 321 到 357 条的新优化输出在换代阶段保持一致。

```python
from switch_rewrite_metrics import verify, verify_coverage

front = verify(plan, first)
front_all = verify_coverage(plan, first, first_tail)
if (
    plan["scope"] == "offline_engine"
    and front["front_gate"]
    and front_all["combined_output_consistent"]
    and front_all["combined_all_nonempty_stops"]
):
    comparison = verify(plan, second, prior=first)
    all_rows = verify_coverage(
        plan, second, second_tail, prior=first, prior_coverage=first_tail
    )
```

`paired_coverage` 表明覆盖已和该阶段主测核对。`full_chain` 仅在四份回执都通过结构及绑定校验时为真。`covered_requests` 统计尝试过的独立请求，结果还需检查 `combined_output_consistent`、`combined_all_nonempty_stops` 和每档失败记录。只测 320 条不得报告覆盖 357 条。

通过 `switch_query_rewrite.collect` 进行实际采集时，进入换代阶段必须提交首轮的 `prior` 和 `prior_coverage`。统一 `report` 综合首轮主测性能、全部输出和来源，只有 `ready_for_old_best` 为真才具备继续比较的条件。下层回放器的 `front_gate` 只涵盖主测筛选。

## 复核输入

单独给出主测、补测回执时只复算指标。[总账及独立清单](SWITCH_REWRITE_TASK.md)通过后，`ready_for_old_best` 才可能为真。检查 `separation.task` 和 `separation.budget_reasons`，主测数据有效并不保证剩余额度能覆盖换代验收。

引擎回放必须携带[完整预检](SWITCH_REWRITE_PREFLIGHT.md)。计划中的模型权重、分词器、配置、上下文与显存约束须能复核。预检过的每臂回执还需 `settings_sha256`，每条请求还需 `input_ids_sha256`。只报相同的长度无法证明分词一致。按提示文本摘要与模型族核对相同输入的输出，保留物理行号作为独立计费和覆盖单位。输出长度正好达到上限时累计到 `at_limit`，保留原始结束原因，但不通过自然结束筛选。

- `check_plan(plan, section="batches")` 核对四档宽度、完整分组、展开顺序及无重复的请求编号。主测、去掉补位的尾部请求彼此不重叠，两者的并集必须与 `plan.prompts` 一致。相同文本可以来自不同物理行。每条请求的提示摘要取原始 question 的 UTF-8 字节。同一提示和分词器的实际输入 token 数不能漂移。
- 三臂记录模型、分词器、运行时、硬件的独立非零 SHA-256 和正整数卡数。各臂使用相同硬件和卡数，新模型两臂使用同一模型和分词器。`model_sha256` 必须能区分新旧模型，`runtime_sha256` 应覆盖实际生效参数和算子版本，必须能区分新原生和新优化。
- `check_stage(plan, control, *, section="batches", prior=None)` 和 `verify(plan, receipt, *, section="batches", prior=None)` 分别用于采集前与回放时。第二阶段要求首轮通过筛选，核对首轮回执摘要，禁止复用激活或样本编号，并要求相同单调时钟、连续顺序及新优化输出不变。
- `switch-rewrite-receipt/v1` 包含 `schema, scope, section, plan_sha256, control, candidate, prior_sha256, batches`。即使补测也用 `batches` 存放四档记录。每档 `batch, rounds` 按计划先预热 1 至 10 轮，再测 3 至 10 轮。首轮先对照后候选，随后每轮反转，不跳过预热轮。
- 每臂提供 `name, arm_sha256, sample_sha256, activation_sha256, quiescent, released, peak_bytes, groups`。独立激活、清空在途请求和释放是必需条件。每批仅有 `start_ns, requests`，不接受逐请求启动时间、到达流、排队或缓存字段。请求记录包括 `request_sha256, prompt_sha256, input_tokens, answer_sha256, tokens, first_ns, last_ns, end_ns, finish, empty`。输出摘要按 `switch_trial.digest` 计算完整生成 token ID 列表，回执中不保存该列表。

## 计算口径

令同批起点为 S，首末 token 时间为 F、L，完成时间为 E，输出 token 数为 N。输入时间为同一单调时钟上的整数纳秒，满足 S < F ≤ L ≤ E。批间不得重叠。每批占用时间 D 取所有请求的 E 最大值减 S。

| 指标 | 单轮重算方法 |
|---|---|
| TTFT | 每条有生成的请求取 (F − S) / 10⁶ 毫秒 |
| TPOT | 仅当 N ≥ 2，取 (L − F) / (N − 1) / 10⁶ 毫秒 |
| E2E | 每条请求取 (E − S) / 10⁶ 毫秒，包含末 token 至完成的时间 |
| 输出吞吐 | 本轮所有请求输出 token 总和 × 10⁹ / ∑D，单位 token/s |
| 请求吞吐 | 本轮请求数 × 10⁹ / ∑D，单位请求/s |
| 显存 | 每轮记录各卡峰值字节数，再按卡取实测各轮最大值。CPU 诊断填空 |

这两项吞吐使用批内实测区间，包含引擎分词和回调开销，排除批间间隔、加载、释放和摘要计算。存在失败时保留尝试量和失败计数，不能按成功吞吐解读。`finish_counts` 分列自然结束 `stop`、截断 `length`、仅预填充 `prefill`、错误 `error`。`empty` 单列可见回答为空的次数。零 token 的首末时间必须为空，只能标注预填充或错误。单 token 必须 F=L。两者都不进入 TPOT 样本，若无可计样本则 TPOT 为空。每轮输出有效样本数 n、按升序第 ⌈p × n⌉ 个值计算的 p50、p95、p99 和最大值。

## 离线建议门槛

各档独立计算，预热和补测分开保留。主测的每臂取实测各轮吞吐的中位数，以及各轮 TTFT、TPOT、E2E 的 p95 的中位数。同时保留全部正式轮合并后的速率和请求分位数。各档都满足以下条件时，首轮才允许 `front_gate=true`。

1. 含预热在内，逐请求的新优化与新原生输出摘要、长度、结束原因和空回答标志完全一致，所有请求都自然停止并且回答非空。
2. 五项指标都可计算，每臂各指标实测重复中的最大值与最小值之比不高于 1.10。
3. 新优化的输出吞吐、请求吞吐均未下降，三项延迟均未升高。
4. [合并吞吐](SWITCH_PAIRED_THROUGHPUT.md)也满足不退化要求。分别累加全部正式轮的工作量与计时，再除得两臂速率。查看主测的 `pooled.requests_per_s` 和可比的 `pooled.tokens_per_s`。中位数已退化的指标只报一次，尾部补测的 `pooled` 为 null。
5. [合并延迟 P95](SWITCH_ARRIVAL_TAIL.md)也满足不退化要求。`pooled_latency` 给出各项可比延迟的两臂样本数、毫秒值、候选相对对照比值和带符号余量。跨分词器时 TPOT 为空，补测整项为空。两组对照分别应用，合并延迟退化会记录 `pooled_regression.<指标>`，中位数已退化的同一指标只记一次。

在 `batches[i].arms[name]` 中查看 `runs`、`warmups`、`median`、`max_over_min` 和 `peak_bytes`。各档 `reasons` 列出无法判定、漂移、退化或不稳定的原因。`candidate_over_control` 表示两臂中位数之比。跨模型时保留各臂实际输入和输出长度，分词器不同就不计算 token 吞吐和 TPOT 比值，优先看请求吞吐与 E2E。同一旧模型只检查自身输出重复性，无需复制新模型的回答。

这些阈值仅供离线筛选。空参考答案不能验证业务质量，性能诊断不能代替有标签的下游评测。换代对照不自动选定版本。`fixture` 可在合成数据中测试两阶段跳转，`cpu_diagnostic` 永远关闭前门，二者均标记为诊断。`offline_engine` 的回放只能验证材料内部一致性，摘要无法单独证明引擎诚实上报、实际同步或真实硬件来源，须另行审查执行和激活证据。所有结果都保持 `service_evidence=false`、`quality_evidence=false`、`deployment_permitted=false`。

## 第二组换代对照也要逐档标记退化

在 [两组对照的交付表](../benchmarks/query_rewrite/README.md)中，按固定 Batch 查看 `new_native.main_reasons` 和 `old_best.main_reasons`。候选为这次配对独立计时的 `new_optimized`。可比吞吐比值小于 1，或可比时延比值大于 1，分别记录 `regression.<指标>`。相等不算退化，也不能写成提速。比值为 `null` 时不得推断优劣。所有比值均按前 320 条主测计算，保留其余 37 条的独立核查。

[四份回执反例](../tests/switch_extras/switch_query_rewrite_cases.py)使用仓内原件的行序与排批、合成输出和时钟。前一组全部通过，后一组只有 Batch 16 的旧版更快。请求吞吐比为 0.5，首字与端到端时延比均为 2。分词器不同时报告这三项退化，相同时还报告输出吞吐、TPOT 两项退化。其余三档及补测均无退化标记。即使四份回执齐全、逐行输出一致，仍须报告这一档的回退。

第二组不会重新打开第一组的 `front_gate`。原始回执关联、性能对照、服务验收与有标签的质量验收各自核实。回放夹具不能写入交付表或作为服务收益的迁移训练样本。

## 本地测试

```sh
python -B -X utf8 tests/switch_extras/switch_rewrite_metrics_cases.py
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_query_rewrite_cases.py' -k second_pair -v
```

第一条只用内存中的合成时间和编号。第二条核对指定原件并使用合成时钟，不加载模型。

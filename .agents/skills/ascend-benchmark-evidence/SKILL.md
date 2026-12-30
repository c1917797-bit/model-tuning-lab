---
name: ascend-benchmark-evidence
description: Use to design, run, compare, or review Ascend NPU model-inference benchmarks; require correctness-first, apples-to-apples evidence and separate cold, steady, boundary, lifecycle, and resource measurements.
---

# Ascend Benchmark Evidence

## Purpose

Produce evidence strong enough to accept or reject an inference optimization
without confusing environment drift, warmup, caching, or workload changes with
real improvement.

## Protocol

Load [the dated inference goals](../../INFERENCE_GOAL.md) for paper optimization.
Assess each active workload separately against its own native baseline and quality
gate. Historical results retain their original contract.

1. Freeze model and tokenizer revisions, dtype or quantization, batch and
   sequence distributions, request concurrency, parallelism, seeds, dataset
   slice, framework settings, compilation or graph mode, and device binding.
2. Declare the primary metric, aggregation, thresholds and gate order before
   running the candidate. For lossless claims apply [无损与性能分开判定](#无损与性能分开判定).
3. For recurrent-state/cache changes, use [stateful plugin code validation](references/stateful-plugin-code-validation.md)
   to cover implementation invariants and real lifecycle bridges.
   Before timing, verify load success, output validity, required numerical and
   state gates, applicable deterministic checks and expected NPU execution.
   Run task evaluation at its declared stage. When native and higher-precision
   oracle results disagree,
   apply [independent numerical truth and native baselines](references/numerical-oracle-and-native-baseline.md)
   before assigning the failure or revising the numerical contract.
4. Measure baseline and candidate with the same commands and controlled order.
   Use explicit warmups, multiple measured repetitions, and report dispersion.
5. Separate these evidence classes:
   - cold/startup: import, model load, compile, first token, first request;
   - steady: throughput, request latency, TTFT, TPOT, and token latency;
   - boundary: batch, sequence length, concurrency, memory pressure, and OOM;
   - lifecycle: repeated start/stop, long soak, cache reuse, and recovery;
   - resources: NPU memory/utilization, CPU, RAM, I/O, power, and process count.
6. Report units, sample count, p50/p95/p99 where meaningful, errors, timeouts,
   and excluded runs with reasons.
7. Store concise summaries in Git and store raw logs/traces externally with
   checksums and retention information.
8. Classify the result using `ascend-inference-tuning-loop` and commit/push the
   measurement stage even when it fails or shows no benefit.

## Comparability Gate

Outside the declared treatment, material changes to source, model, hardware,
driver, firmware, CANN, framework, container, power mode, topology, workload
or cache state require a new baseline.

For resumable task-accuracy evaluations, bind every persisted response row to
the full protocol identity: model/tokenizer and runtime revision, dataset and
prompt/scorer hashes, sampling and thinking settings, EOS/stop behavior,
`max_tokens`, and candidate/baseline arm. On resume, reject rows whose identity
differs; use a fresh non-overwriting output root when any field changes. A
command-line change alone is insufficient if the evaluator silently skips
previously completed request IDs. Before applying a user-allowed accuracy loss,
state whether the limit means percentage points or relative percent, compute
both per final task, and do not reuse that task-level limit as an intermediate
NPU tensor/state numerical tolerance.

## 无损与性能分开判定

按同一候选版本分别记录以下结论。未运行的阶段标为未测，不能继承其他版本的通过结果。

1. **确定性与数值。** 在目标 NPU 上按冻结输入复核原生重复性，再对照候选。
   可复用同配置的完整记录。逐请求核对输入哈希、全部 token ID、长度和结束原因。
   固定长度计时不能证明正常 EOS 行为。声明确定性时，两臂都要有重复观测。
   原生自身不稳定时，无法判定严格一致性，先查调度与采样。原生稳定而候选
   波动或出现差异时，严格一致性失败，保留首差并暂停正式配对。独立参考、状态跨步传递、
   回退及槽位复用仍按原判据单独验收，输出相同不能抵消数值失败。
   原生重复也有分歧时，保留原始 A/A、A/B 结果，按请求内容核对实际入队、
   预填充分块、行位置、采样草稿与接受决定的第一次变化。客户端同时放行
   不能保证不同运行中的调度相同。补充[共同入队对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/WAVE.md)
   可隔离部分调度影响。两臂同时改变入队策略的结论只对该策略成立。
   不从 A/B 差异中扣除 A/A 差异，单独记录同调度原生逐项重算和自由调度结果。
2. **性能。** 绑定长程验证与计时的实现、库、配置和输入清单，记录真实接管范围、
   各 rank 命中与回退。正式计时关闭额外观测，保留生产必需的检查。接管缺证、
   未满足预定覆盖要求或异常退出未解释的轮次不得计入正式配对。逐对报告吞吐、
   TTFT、TPOT、E2E 及变化率 `(候选 / 原生 − 1) × 100%`。吞吐升高、时延降低为优。
   吞吐按同一计时窗内成功输出的 token 总数除以整批墙钟，单列失败与排除项。
   按约定报告离散度和尾延迟。增幅与原生波动无法区分时，标明收益尚未证实。
3. **任务质量。** 对齐样本，分列原对变错、原错变对、超时、截断和得分波动。
   缺样或评分口径不一致时不作通过判定。按预先约定的单位逐任务判定容差，
   原生分数为零时相对损失无定义。单位未冻结时并列绝对百分点与相对百分比，
   两者结论冲突时不可择优宣布通过。即使平均分持平或满足损失限额，
   有原对变错仍不能声称逐样本无损。仅在已验证的模型、输入、运行栈与覆盖范围内描述一致性。

以 [Qwen3.8 实验](../../workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md)
为例，先过原数值门槛和 34 路长程，再做三轮交错配对。逐轮计算吞吐变化率，取中位数
达到 +15% 后才启动任务 smoke 和 full。≤1% 是任务损失约束，不代表逐样本无损。
该顺序和阈值只用于此历史实验。

按[现行协议](../../INFERENCE_GOAL.md#共同协议)执行。两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥10%、64K ≥15%。每档 LongBench v2 全量 503 题与达长子集分别比较答对数。A 为原生答对数，B 为插件答对数。两组均要求 A > 0，精度相对损失 (A−B)/A < 1%，按整数 100*(A−B) < A 判定。同时报告 B ≥ A 是否成立，争取逐题零回退。两档共用一个独立 monkeypatch wheel，全部通过后交付一份含两组完整命令的 HTML 报告。同一 wheel、同题同输入、同一评分口径。短题不填充，以实际送入模型的 token 数分组。缺样或达长子集为空不能判通过。分列逐题回退和未判、可判率、实际缓存及各秩算法命中。保留原数值、状态、同调度长程比对和自由调度逐 token 差异。总分达标不能推导出逐条无损，MMLU 不能替代长序列验收。

LongBench v2 正式验收锁定公开原始 0shot.txt、逐题输入 token、原提取器、正常 EOS 和 128 个 token 上限。禁止追加答题格式、改题、强制首词、改选项、补猜答案和按答对数挑选重跑。任何改写提示词的结果只作诊断。全量和达长子集各自核对两臂完整可判率（正常结束且可解析）。本轮内部检查要求 ≥99%，不足只作诊断。保留未解析题作为分母，单列截断、准确率百分点变化和相对损失。相对损失恰好 1% 不通过。对回退题复核原生 A/A 与 A/B 的首差、缓存、排批及插件命中。归因未明须如实说明，通过任务精度门槛不能证明插件没有引入数值误差。

### 插件精度回退排查

1. **先锁定问题。** 保留失败的 A/B 原始记录和对应构建。固定模型、分词器、聊天模板、原题、选项、系统消息、输入 token、生成上限、EOS、采样、缓存、放行方式和计分器。记录两端实际收到的请求摘要。即使两边同时加一句提示，也产生了新的输入，只能作为诊断。禁止删题、改答案、强制首词、改用约束解码、只统计能解析的回答或事后更换指标。
2. **回到第一个差异。** 分开统计错选、未提取、截断和两者交集。逐题找到首个不同的输出 token，核对 HTTP 与采样结果。首词分歧先查预填充最后一行，再查首步解码。对齐前缀缓存、实际请求顺序、分块边界、槽位、草稿宽度和接受长度。缓存命中数相同并不能证明执行顺序相同。
3. **做可证伪的对照。** 用原失败整批和原有前置状态，记录同条件原生 A/A 与 A/B。对照末行隐藏态、分数最高的两个候选及其差距、首个偏离层的输入输出和状态。用同一真实输入、同一执行依赖独立重算原生路径。仅在独立诊断进程加观测。原生也有波动时仍保留全部 A/B 损失，不能直接免除插件责任。证据不足写“归因未定”。
4. **修复插件并复验。** 确认插件引入差异后，只改 B 的相应计算、布局还原、跨流依赖、状态更新或调度。逐次隔离一个改动，核实修复前可复现、修复后差异消失且优化仍实际执行。禁止按题号、答案或评测集关闭优化。先复验原批次，再使用同一份候选检查全部原题、达长子集与整模性能。同条件且可核对的 A 可复用。仅通过改提示词的对照不得转入交付。
5. **复核案例。** Weave 的原始 32K 对照为 67→66，少答对一题的相对损失为 1/67，超过 1%。第 266、302 题从首词分叉，第 319 题从第二个词分叉，随后插件组被输出上限截断。加一行格式提示后两边均为 233/503，只能说明输出对提示敏感。正式复核用[原始请求与评分检查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/longbench_answer_check.py)核对，诊断结果不得覆盖[原始记录](../../HANDOFF.md#3-recent-progress)。
6. **检查分歧能否重现。** 将历史 A、历史 B、诊断 A、诊断 B 的选项、首差位置和前缀一起比较。检查第一块起点等于实际缓存量，逐块连续覆盖至提示末尾，再按草稿宽度核对采样行和 HTTP。首差位置相同但选择方向颠倒时应单列。分数并列时保留两个候选及模型实际选择，不能根据另一次排序推定采样错误。分块、行位置或同批请求不同的样本，不能作为同调度数值证明。只比较总分会漏掉退步与增益相互抵消的情况。

## Reuse and plugin coverage

交付插件时，按[版本与质量复核](../paper-to-ascend/references/plugin-release-and-quality.md)
逐档绑定交付件与实际加载代码。单列各分支命中和数值检查数。若冻结评分缺少可判正例，
即使两组同为零分也不能证明无损。保留原始分母和解析失败，诊断解析器另列。
服务上限、真实提示长度、生成规则分别登记。按提交批次关联首差与实际分支命中，
区分加载时的常驻变换与按步触发的优化。缺少逐批回执时将覆盖标为未知。

Before tuning a cache, measure reusable spans after native prefix reuse on
the frozen inputs. Separate within-request repetition from cross-request
reuse. A diagnostic input with additional reuse gets its own protocol.
Report the cold build, eligible requests, actual hits per worker, tokens
skipped and fallback causes. Test the lengths used for timing in the quality
arm, or state the coverage gap. Keep registration, execution, long-run
equivalence, throughput and task scores as separate decisions.

Archive the actual loaded entry point, runtime modules and upstream pins,
including local fixes. Rebuild a clean install and verify its source digest.
Keep benchmark drivers and evidence out of the runtime package.

## Review Traps

- Throughput alone can hide latency or correctness regressions.
- Averages can hide tails and instability.
- A single warm run cannot establish steady-state performance.
- Host telemetry cannot prove physical NPU execution.
- A faster compile cache hit is not a cold-start improvement.

## Verification

- Baseline and candidate environment fingerprints match.
- Correctness gates pass before a performance win is accepted.
- Commands, thresholds, repetitions, and exclusions are recorded.
- A resumed run proves that every reused row has the current protocol identity;
  changed output caps cannot inherit older responses.
- Cold, steady, boundary, lifecycle, and resources are reported separately or
  explicitly marked out of scope.
- Raw artifact hashes resolve and no protected data is committed.

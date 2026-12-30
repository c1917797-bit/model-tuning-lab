---
name: paper-to-ascend
description: Use when selecting, reproducing, adapting or evaluating a paper for Ascend NPU inference. Assess paper reproduction and production speedup against their respective controls.
---

# Paper-to-Ascend

## Choose the objective before selecting a paper

For this project, read the [active inference goals](../../INFERENCE_GOAL.md)
and [task ledger](../../TASKS.md) first. Carry every active workload into paper
selection and evaluation. Separate paper-specific controls from the two
deployment baselines. Preserve unresolved goals across new requests.

在 [Weave 主线](../../../projects/qwen36-paper-portfolio/README.md)只保留一个当前候选、两档验收状态与冻结版本入口。改变候选时，同时更新代码路径、wheel 摘要及证据适用范围。将复测按实际安装的版本和协议归类。成功或失败的分步证据只在对应实验中完整记录，交接写最近断点和恢复条件，任务表更新对应行，协议页只写现行要求。

按[现行协议](../../INFERENCE_GOAL.md#共同协议)执行。两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥10%、64K ≥15%。每档 LongBench v2 全量 503 题与达长子集分别比较答对数。A 为原生答对数，B 为插件答对数。两组均要求 A > 0，精度相对损失 (A−B)/A < 1%，按整数 100*(A−B) < A 判定。同时报告 B ≥ A 是否成立，争取逐题零回退。两档共用一个独立 monkeypatch wheel，全部通过后交付一份含两组完整命令的 HTML 报告。保留原数值、状态与同调度长程独立重算门槛，另报自由调度逐 token 差异、逐题回退、实际缓存和各秩算法命中。MTP1 旧成绩单列，不用 MMLU 代替长序列验证。用户改目标时同步会话目标、定时任务、验收表和台账。将回读的目标及定时任务正文各自通过标准输入交给 `python3 -B scripts/check-task-ledger.py --objective-stdin`，发现旧门槛先纠正，再做计划。历史记录保留原判。

精度出现回退，先按[插件精度回退排查](../ascend-benchmark-evidence/SKILL.md#插件精度回退排查)冻结原生 A 和原题，核对首个分歧。确认插件引入误差后，只修复插件 B 的计算或调度，回到原协议复验。改题、额外提示、约束答案格式和放宽评分均不能证明算法无损。

- **Lossless inference speedup.** Rank the paper alongside native runtime,
  scheduling, communication and data movement changes using the
  [measured bottleneck and opportunity](../ascend-inference-tuning-loop/references/architecture-and-bottleneck-selection.md).
  Prefer the largest credible net whole-model gain that preserves the user's
  output and state contract. A paper named as a suggestion has no priority.
- **Explicit reproduction.** Freeze the paper's claim, control, workload,
  quality conditions and metric. Trace every stage needed for that result,
  including any calibration or quality recovery. Record substitutions and
  omissions and report the scope of any Ascend adaptation. A small production
  opportunity can still justify a requested reproduction. If both goals apply,
  keep separate verdicts against the paper control and the production baseline.

## Applicability gate

Before opening or resuming a paper implementation workstream, answer these in
Git, usually in the experiment record or branch-local handoff:

1. **Architecture fit:** does the installed checkpoint contain the mechanism the
   paper needs, such as an MTP head, MoE experts, quantization metadata, sparse
   structure, or a compatible attention form?
2. **Inference-time fit:** can the method be tested without retraining under the
   user's current scope? If retraining is required, stop unless the user
   explicitly authorizes that expansion.
3. **Bottleneck fit:** for tuning, bound the removable critical-path time at
   the actual coverage, allowing for new work. If even perfect removal misses
   the milestone, redirect or name a measurable contribution to a combination.
   For reproduction, identify the mechanism and conditions behind the original
   claim and specify which observations would confirm or refute it.
4. **Production path:** does the installed vLLM, vLLM-Ascend, CANN, or
   operator stack already expose a usable seam? Prefer built-in exact paths
   before authoring new kernels or replacing low-level code.
5. **Decision scope:** predeclare whether the first result can support only an
   operator/router, block, service, or full-model claim. Do not promote a narrow
   result into a broader conclusion.
6. **Resource isolation:** reserve concrete NPU IDs, port, CPU/NUMA scope, and
   artifact locations, then prove the live ownership before baseline and
   candidate runs.

If any gate is unproven, the next action is orientation, profiling, source
inspection, or a smaller canary, not implementation.

## Required companion skills

For machine-bound work on `chicaihong01`, use
`chicaihong01-host-maintenance` before touching the target host.

For performance work, also use:

- `ascend-npu-environment-orientation`
- `ascend-inference-tuning-loop`
- `ascend-benchmark-evidence`

When the paper or benchmark touches CANN/operator/kernel/profiler behavior,
HCCL communication, memory movement, or unexplained low-level regressions, also
use `ascend-cannbot-profiler` before changing low-level code.

This skill chooses whether the paper deserves an experiment; the Ascend skills
make the experiment reproducible and evidence-bound.

## Workflow

1. Read `AGENTS.md`, `.agents/HANDOFF.md`, and any active branch-local
   workstream handoff before using host resources.
2. Summarize the paper mechanism in terms of the current runtime: required model
   feature, changed inference stage, expected reduced work, and possible new
   overhead.
3. Prove the applicability gate with live or repository evidence. Record
   unknowns explicitly.
4. Choose one primary variable for the first experiment. Keep unrelated paper
   ideas for later loops.
5. Create or resume one `work/*` branch and one experiment record using
   `.agents/experiments/TEMPLATE.yaml`.
6. Freeze baseline conditions before implementation: model/tokenizer identity,
   dtype or quantization, workload, parallelism, container/runtime versions,
   CANN/driver/firmware, physical NPU IDs, port, and launch command.
7. Measure baseline first. Only then enable the paper-derived candidate.
8. Run correctness and target-device checks before accepting any performance
   result.
9. Decide as `accepted`, `rejected`, `inconclusive`, or `failed`, and record the
   exact scope of the decision plus the next loop.
10. Preserve negative results as pushed history. Recover failed active code
    before integration, but do not erase the evidence.

## Mandatory probe validity before advancement

When merging builds, replacing a wheel or resuming quality runs, follow
[插件交付与精度复核](references/plugin-release-and-quality.md). Bind the
delivered build to its loaded worker code, deployment profile, exercised
branches and scores before carrying any result across a release.
For a divergence confined to one profile, group first differences by the
original submission batch. Check branch activity in those batches and keep
the native reference specific to that profile.
For equal aggregate scores with changed answers, report per-item losses and
unparsed answers. Before attributing drift to a kernel, follow the
[排批与原生重算对照](references/plugin-release-and-quality.md#当排批改变时怎样区分调度影响与计算误差).
Keep controlled replays separate from free scheduling and performance runs.

交付时按[同一制品的数值证据与交付边界](references/plugin-release-and-quality.md#同一制品的数值证据与交付边界)核对源码、wheel、实际加载与运行记录。分别回答同序时有无新增数值偏差、自由调度时输出是否改变、任务分数与整模收益是否达标。各项结论按本次用户协议判定。

Before implementation, device admission, result promotion or handoff, read
[the validity/non-drift contract and matched-control DAG](../ascend-inference-tuning-loop/references/paper-validation-dag-and-matched-controls.md).
Freeze immutable experiment identities and prove formula-to-worker-to-NPU
mechanism activation and independent mathematical correctness. Evaluate a
reproduction against all the conditions of its declared claim. Production
acceptance also requires matched whole-model performance and final task
accuracy. Keep failed, inconclusive, rejected and accepted scopes distinct
and preserve an auditable handoff.
At each stage, align the next short-term action with the fixed medium/long-term
goal. This is mandatory for paper probes, not a substitute for actual tests.
After a failed gate, also apply
[root-cause classification and evidence-selected repair](../ascend-inference-tuning-loop/references/failure-root-cause-and-next-action.md).
Repair proved adaptation/test defects before judging the paper. Record unknown
causes explicitly; a timebox closes only the unverified implementation scope.

## Check the active baseline and prior failures

Use the latest user objective and matching experiment record. Verify the
installed checkpoint and worker execution before assuming dense or MoE layers,
attention or recurrent paths, graph mode, fusion or speculative decoding.
Preserve incumbent optimizations such as native PC and MTP in both tuning arms when
enabled in the agreed baseline. Keep a paper-specific control separate.

Look up earlier results by mechanism, runtime path and workload across names
and branches. Stop expanding an implementation after a valid numerical failure
or net regression, even if its kernel is faster. Record the cause or competing
explanations and the smallest test that separates them. Resume only with a
specific change or new evidence relevant to that failure, and link the old
verdict. A rename or a new window alone changes no evidence. For open-ended
tuning, advance an independent route while the failed path remains unresolved.

## Lessons already learned

For the current BOLE/DeltaLog Qwen3.8 workstream, read [the real-device
lessons and stop-loss rules](references/real-world-lessons-20261209.md) before
resuming implementation or interpreting a new result. It records the
successful evidence boundaries, failed integration causes, and the minimum
proof required before spending another TP4 run.

For BOLE, DeltaLog or other recurrent replacements, check
[actual takeover, state handoff and matched timing](../ascend-inference-tuning-loop/references/recurrent-takeover-and-replay.md)
before expanding a hook or commissioning a new kernel. A passing output
stream can include native fallbacks. Count the steps actually replaced.

- Dynamic MoE showed that theoretically reduced compute can still regress
  end-to-end latency when routing or packing overhead dominates.
- Keep paper, implementation, operator/block, and full-model decision scopes
  separate.
- A service, container, or old benchmark is not a valid baseline after workload
  or resource ownership drifts; re-isolate and re-baseline.
- Saved FLOPs, faster local GMM, or a single warm run is not enough. Accept only
  correctness-first, apples-to-apples repeated evidence.
- For page-sparse attention, distinguish the paper's per-query-head support
  from a backend-driven per-request shared block table. Before commissioning
  a custom per-head kernel, compare both selectors on the same live Q/K/V:
  exact attention mass, selected-output error, and a full-support mathematical
  oracle checked against native attention. A shared-page failure alone does
  not reject the paper, while a per-head selector can still lose too much
  mass at useful budgets. A few layers or one prompt are investment gates,
  never final task-accuracy evidence.
- For a new token-sparse attention paper without verified author code, label
  the implementation equation-derived rather than an official port. On the
  same live Q/K, compare the proposed GQA-pooled selector, a per-head
  diagnostic, and exact-logit Top-K at equal budgets with the same forced
  windows. The exact Top-K bounds the attainable attention mass at that
  budget and separates selector failure from intrinsic budget pressure.
  Validate the transform's dot-product identity and a full-support math
  oracle against native attention before interpreting sparse errors. This is
  only a kernel-investment gate, not end-to-end throughput or task accuracy.
  On Qwen3.6-27B TP4 at one 20K repetitive prompt, the Self-Indexing 5%
  pooled selector retained 55.1% mean mass while exact Top-K retained 73.0%;
  no custom token-sparse operator was commissioned for that scoped route.
- Plugin discovery, plan loading, and patch installation are not mechanism
  evidence. Require an event from the exact live hook carrying request identity,
  runtime geometry, and the selected action.
- A MAIN run can execute a short worker/shadow probe beside a full HTTP capacity
  run while the HTTP server remains on native MTP1. Those are two separate
  successful paths, not a candidate serving result. Before attributing any
  full-model metric to a paper candidate, require the serving process itself to
  prove candidate activation and bind the active source hash, request IDs and
  decode positions, selected action, and every TP rank. Label a native-only C32
  arm as control/capacity evidence (candidate_activated=false); never combine
  it with sidecar frame receipts to claim candidate correctness or speed. The
  next gate is a real served request through the candidate with the existing
  numerical contract, then long-range correctness, then a matched whole-model
  arm against fresh native MTP1.
- Derive cache/page/block alignment from the live runtime after all hybrid-cache
  rewrites. A plan aligned to a static config can be invalid after Mamba and
  attention page sizes are reconciled.
- Read the predicate behind a fail-closed runtime error before launching a
  proposed variant. Error prose can be narrower than the actual condition; do
  not rerun a deterministic failure just because the message names one mode.
- Hybrid-cache papers may require separate lifecycles for attention KV and
  recurrent state. Before reusing another plugin's material cache, prove whether
  it stores both together. If the paper requires dense attention KV but sparse
  recurrent checkpoints, require an atomic publish/commit seam or reject the
  thin-adapter path.
- Do not infer checkpoint count or mechanism activation from an ambiguously
  named counter such as placements. Trace the producer and record the semantic
  unit (requests, rows, blocks, or checkpoints).
- For stateful cache/replay methods, a three-run canary is only a smoke test.
  Separate cold/materialization warmups from at least eight measured identical
  replays before declaring deterministic correctness; one divergent token is a
  failed numerical gate. Report warmup divergences separately as well: excluding
  warmups from the predeclared measured pass fraction must not hide an observed
  initialization or state-lifecycle failure.
- A transaction, cache-hit, or restore-plan event proves that control flow ran.
  It does not prove restored tensors are correct. Require exact output/state
  evidence before performance, and never relax that gate to preserve a paper.
- For distributed model papers, separate mechanisms already provided by the
  runtime (parameter/state/cache sharding, packed loaders, collective fusion)
  from the paper's genuinely incremental mechanism before writing code. Existing
  upstream features are applicability evidence, not candidate gains.
- Do not infer a collective implementation or payload dtype from source
  capability, configuration names, or model dtype alone. Instrument every rank
  and record the selected class plus actual input, weight and output
  dtype/geometry on both prefill and decode.
- Treat an FP32-to-FP16 communication proposal as inapplicable when the live
  production collective already consumes and emits BF16. It is then a no-op;
  lowering below BF16 is a new quantization method with a different accuracy
  burden, not a faithful lossless port of the paper.
- When a predeclared applicability abort condition proves that no distinct
  candidate remains, stop before profiling or E2E A/B. Benchmarking identical
  paths under different labels creates noise, not evidence.
- A checkpoint's multimodal configuration proves capability, not workload
  activation. For Encode/Prefill/Decode papers, inspect the frozen requests and
  require actual media payloads plus live Encode events before attributing any
  benefit to encoder separation or feature prefetch.
- When Encode is inactive, do not relabel ordinary P/D disaggregation as EPD.
  Record the mechanism boundary and reject the paper-specific claim even if the
  runtime already has generic P/D connectors and proxy examples.
- For accelerator-architecture papers, map every claimed gain to a software
  choice, operator choice, memory placement, or physical package property.
  Custom compute arrays and on/off-package memory systems are not reproducible
  through a CANN operator or vLLM monkeypatch on fixed silicon.
- Architecture-simulator tics, estimated clocks and FLOP/s are design-study
  evidence only. They never substitute for physical NPU execution, and a
  PyTorch numerical comparator does not make the simulated accelerator a
  deployable kernel.
- Continue only when a distinct software-only mechanism remains after removing
  custom-hardware contributions. Otherwise close a scoped plugin-delivery
  no-go before consuming NPU time.
- For BF16 fused candidates, algebraic equivalence is not numerical
  equivalence. Reproduce the first failing random input, isolate stages with
  identity/zero-state constructions, and preserve a deployed native semantic
  boundary when the custom path cannot reproduce it exactly; never relax the
  gate to keep a wider fusion.
- A queue-safe custom operator can pass output/state/graph checks exactly and
  still lose end to end. Measure the smallest exact plugin boundary once under
  the frozen service protocol; if throughput is negative and the removed
  boundary has already consumed the credible Amdahl opportunity, record an
  implementation-scoped no-go and move to the next paper instead of polishing
  operator microbenchmarks.
- When independent AIV cores update per-head scalar metadata, determine the
  effective GM write granule on the deployed stack instead of assuming scalar
  isolation or that 32-byte alignment is sufficient. Give each core one whole
  empirically safe row or use a single owner. Output agreement plus correct
  payloads and pairwise-corrupted neighboring counters is the diagnostic
  signature of an undersized metadata stride.
- For deferred recurrent-state methods, count every forced materialization by
  runtime reason, layer/rank, and active-slot count before interpreting the
  end-to-end result. A pure-decode custom operator can be numerically valid
  while mixed prefill/decode scheduling repeatedly falls back through a Python
  full-state reconstruction; that integration path can erase the intended HBM
  write savings. Require a device-side mixed-batch materialization seam or
  declare the supported scheduling regime explicitly.
- When changing static NPUGraph inputs immediately before replay, establish a
  device-visible synchronization boundary before diagnosing a late state
  mismatch as an operator failure. Preserve the original failure, rerun the
  unchanged binary once with the corrected harness, and never relax the frozen
  numerical tolerance to make replay pass.
- Before generating a paper-specific Ascend operator, inventory the deployed
  `vllm-ascend` call path and the pinned `CANN/ops-transformer` implementation
  for the same mechanism. Record exact source revisions, callable ABI, supported
  shapes/dtypes, graph behavior, and what the existing code cannot express.
  Reuse an existing native primitive when it covers the paper's semantics;
  add an independently named, opt-in plugin operator only for a measured
  algorithm-specific gap. A faster standalone kernel is not a paper gain.
- A selected-slot recurrent-state bridge can pass native-state, next-output,
  untouched-slot, and NPUGraph checks yet fail serving performance. After a
  direct bridge pass, prove every TP worker uses the intended mixed-batch path,
  count materializations in the exact benchmark window, then run the frozen
  fixed-output service screen before any final accuracy spend. In the Qwen3.6
  DeltaLog follow-on, the v0.2.2 bridge passed all four batch-1/16 NPU modes
  but delivered 113.650 tok/s against 125.819 tok/s dense; the adapter was
  rejected rather than treating direct numerical success as deployment success.
- For page-selective attention adaptations, separate the attention mask mode
  from block-table selection. On the tested CANN 9.1 native FIA, a mask-free
  single-token decode call with `sparseMode=3` fails tiling; use `sparseMode=0`
  when the selected table already contains only past KV entries. Preserve the
  failed call and test changed tables under eager and NPUGraph against exact
  attention on the selected support. This proves only the storage/ABI seam;
  paper selector fidelity, service dispatch and end-to-end benefit are separate
  gates, and other CANN versions must revalidate the ABI.
- During NPUGraph capture, constructing a device tensor from a Python constant
  can issue a synchronous host-to-device copy and fail even after eager NPU
  numerical checks pass. Derive replay-varying indices from pre-existing
  device tensors or graph-safe device operations, then rerun in a fresh result
  directory without erasing the original failure. A synthetic selector/ABI
  pass remains narrower than a real-model serving or quality result.
- In v0.23 general-plugin discovery, a direct early attention import can hit a
  `device_op`/`fused_moe` cycle; initialize the required Ascend ops package
  before importing the attention implementation. Append plugin paths to the
  image's original CANN `PYTHONPATH`, never replace it or hide `acl`. Validate
  default-OFF discovery without devices; if enabled native imports query HAL,
  validate the fresh actual service parser on admitted devices before weights,
  within its original phase budget. A warmed canary parser is not that check.
- A runtime field named `layerIndex` may be populated only by an optional
  feature, not the normal attention path. Identify the live model layer from
  the layer object and record its name in a one-shot worker event. Distinguish
  hybrid scheduler block-size logs from the actual native cache tensor page
  dimension before constructing a selected page table.
- A page adapter can retain all token-level top-K selections and still diverge
  from dense attention because unselected softmax mass contributes. Record
  selected-support recall, output error, selector cost and native sparse-call
  cost separately on real Q/K/V. Do not convert an intermediate tensor error
  into the user's end-to-end task-accuracy bound, or promote a non-mutating
  diagnostic into a throughput/accuracy result. The SparQ v5 evidence and
  exact scope are in `projects/qwen36-paper-portfolio/SPARQ_ADAPTATION_GATE.md`.
- If the paper includes omitted-probability-mass correction, test it against
  the *same* real-model Q/K/V and selected support before concluding that
  page selection itself is the sole quality problem. An exact historical mean
  computed from the full cache is valid for a one-shot diagnosis, but is not
  a deployable running-mean lifecycle or a performance result. SparQ's v6
  correction was modest and sometimes slightly worse by TP rank; its direct
  Python page variant was rejected, while paper-level token sparsity remains
  unjudged. Prefer a page-native paper with low-cost page summaries over
  relabeling a costly full-K scan as an optimized selector.
- For GQA page-selection papers, do not assume a high per-head page score can
  be collapsed to one native block table without loss. Measure per-head exact
  attention mass and output error on the actual shared page set before building
  incremental metadata. In Qwen3.6 TP4 (six local Q heads to one KV head), a
  Quest max-across-heads shared table kept only 62.52% mass for the worst head
  even at a 50% page budget. Separate first-call Python dispatch/compilation
  timing from steady-state selector cost. This rejects that adapter, not the
  paper or the user's final 1% E2E accuracy threshold.
- For cross-layer sparse-attention papers, preserve the distinction between
  an anchor's post-softmax pooled Top-K indices, the target layer's actual
  per-query-head attention mass, and final task accuracy. Before writing an
  Ascend selected-token kernel, measure both adjacent-layer transfer and an
  optimistic best-earlier-anchor upper bound on live Q/K/V at useful budgets.
  In TP-sharded GQA, prove whether a paper's KV-head remap is local or needs
  cross-rank communication; a same-rank probe cannot reject the global
  mechanism. Gate every sparse interpretation on full-support math/native
  agreement without relaxing a failed sample. Qwen3.6 Kascade's one-prompt
  same-rank 20% hindsight bound still had a 20.93% worst-head mass and large
  intermediate output error, so its *local operator investment* was declined;
  neither paper-wide performance nor task accuracy was measured. See
  `projects/qwen36-paper-portfolio/KASCADE_ADAPTATION_GATE.md`.
- For a matmul paper, do not infer applicability from the aggregate MatMul
  percentage. Parse the real prefill/decode kernel rows by M, K, N, dtype,
  format, count, and rank; match the paper's required shape and concurrency
  before authoring an operator. On Qwen3.6 TP4's 16-way decode trace, all
  observed MatMuls had M=16, so a single-token `min(M,N)=1` vectorization
  result does not transfer. Check the pinned vLLM-Ascend quantization methods
  and CANN/ops-transformer Split-K sources before generating a W4A16 kernel;
  source presence is not proof that the deployed binary selects that path.
  Keep a paper's local kernel speedup separate from the matched E2E target.
  See `projects/qwen36-paper-portfolio/MATMUL_PAPER_SHAPE_GATE.md`.
- For low-bit attention papers on Ascend, distinguish paper tile equations,
  packed-cache ABI, fused decode, and serving cache lifecycle as four separate
  gates. On CANN 9.1/Triton 3.2, a mixed uint8 payload/FP16 metadata record
  can fail pointer casts or compiler lowering before numerical execution;
  separating typed scale arrays from packed bytes is a valid paper-specific
  storage adaptation only after NPU parity proves its equations. A one-tile
  fused K4/V2 attention pass does not establish sink/tail paging or service
  benefit. If dynamic source branches inside a multi-block fused kernel hit
  BiShengHIR cbuf-copy/alignment failures, preserve each failure and test
  separate compressed/pool block partials with log-sum-exp combination instead
  of repeatedly relaxing numerical gates or claiming the paper is invalid.
  See `projects/qwen36-paper-portfolio/KVARN_ASCEND_GATE.md`.
- For KVarN-style rotated KV caches, an attention kernel compared only in the
  rotated frame is an intermediate check. Rotate Q with the same matrix used
  on K/V writes, combine compressed and FP16 pool contributions by
  log-sum-exp, and inverse-rotate the output before comparing with the
  unrotated full-support reference. Separately verify
  `slot_mapping -> physical block -> pool slot` writes, including a real
  two-block boundary and changed block lookup under the same captured graph.
  Passing either seam does not prove tile sealing, prefix identity, cache
  allocation, service speed or task accuracy; do not preserve a full dense
  cache in a sidecar and call it a compressed-cache memory win.
- A numerically correct compiler workaround may be far too expensive to
  justify service integration. After the real-NPU mixed-cache numerical and
  graph gate, measure the *entire* candidate decode path at representative
  batch and context lengths as an investment diagnostic, including rotation,
  sink/tail, block partials and reduction. A failing diagnostic can reject
  that implementation architecture without becoming a matched dense E2E
  result or paper-wide no-go. KVarN's per-block split path reached 204.207 ms
  at batch 16 and ~16.5K tokens on one 910B4; do not polish or integrate that
  path without a distinct fused/native kernel mechanism.
- For adaptive KV budgets under TP-sharded GQA, inspect the *local* KV-head
  count before porting the author's per-head Top-K. If TP leaves one KV head
  per worker, rank-local allocation is necessarily uniform; scores or
  sufficient statistics must cross ranks at the allocation boundary. A
  four-rank synthetic all-gather/Top-K pass proves only distributed ABI, not
  live-model score fidelity, physical eviction, graph safety or end-to-end
  benefit. Explicitly audit tied-score ordering and safeguard rounding:
  independent per-head rounding can make the allocated total differ from the
  raw global Top-K target by a few tokens. See
  `projects/qwen36-paper-portfolio/ADAKV_ASCEND_GATE.md`.
- For official observation-window selectors, preserve operation order and
  intermediate dtype, not just the algebraic formula. Ada-KV's pinned GQA
  path computes BF16 QK, FP32 softmax, casts probabilities back to BF16,
  then averages over observation positions and grouped query heads before
  pooling. A FP32-only score diagnostic is a derivative, even if its resulting
  cache budgets look close. Check the selected-support math against native
  attention and the full-support math against native dense separately; a
  single-layer error is not the final task-accuracy allowance.
- When an adaptive-cache hook replaces only the native attention read, verify
  whether the framework wrote dense K/V earlier in the same forward call.
  A genuine compact read/write seam must intercept both sides and prove
  selected-support NPU numerics over multiple decode steps. Even then, an
  allocated-but-unwritten dense cache buffer is **not** a physical memory
  saving: request identity, slot recycling, allocation, mixed batch and graph
  replay remain distinct service gates. Ada-KV's first one-layer/one-request
  eager seam and exact scope are in
  `projects/qwen36-paper-portfolio/ADAKV_ASCEND_GATE.md`.
- Before setting a cross-layer numerical tolerance for a BF16 native
  attention candidate, measure the unmodified native path on the same real
  Q/K/V: paged FIA versus contiguous full-support FIA, and both versus an
  independent math oracle at FP32 and native output dtype. Oracle rounding
  error can exceed a fixed absolute RMS bound as layer output scale changes.
  Preserve every failed candidate run, but do not repeatedly tune absolute
  or relative thresholds until it passes; establish the native backend's
  error envelope first, then attribute only incremental candidate error.
  A local selected-support check is separate from selected-versus-dense model
  accuracy and matched service throughput. See
  `projects/qwen36-paper-portfolio/ADAKV_ASCEND_GATE.md`.
  On the pinned Qwen3.6/CANN 9.1 stack, 192 uncompressed native comparisons
  showed up to 0.002819 relative RMS between contiguous BF16 FIA and a
  BF16-rounded independent oracle. A 0.003 envelope frozen from that dense
  baseline let the all-16-layer, four-rank, three-decode-step Ada-KV
  selected-support seam pass (worst 0.002572) without rewriting past failed
  attempts. This is a valid *local numerical* stage, not a pass for request
  isolation, physical cache reduction, E2E throughput, or task accuracy.
- For a compact-cache serving port, concurrent HTTP requests can become a
  *mixed* Ascend attention turn even if sent together: an existing decode may
  overlap a newly admitted full prefill, yielding `ChunkedPrefill` metadata.
  Do not infer support from two independent batch-1 passes. Carry the
  runner's ordered request IDs into the attention hook, key arenas by identity,
  verify cumulative query boundaries and sequence lengths, and fail before
  skipping dense writes on unsupported continuation prefill, dummy padding
  or graph states. Validate the actually observed mixed turn on all TP ranks.
  For a split native prefill call, crosscheck its whole output against the
  deployed full-batch native prefill on the same Q/K/V before claiming the
  operator seam. Ada-KV's two-request eager check passed this crosscheck
  bitwise on 16 layers/four ranks, but still did not reduce vLLM's dense
  allocation or establish 1024-output throughput/task accuracy. Preserve
  launch errors and mixed-state fail-closed runs separately; see
  `projects/qwen36-paper-portfolio/ADAKV_ASCEND_GATE.md`.
- A grouped native FIA path can pass two concurrent 1024-token requests and
  sampled selected-support numerics on all TP ranks while its serving value
  remains unknown. Count real per-rank grouped decode events and preserve
  audit hashes, but do not infer a throughput gain from batching the operator:
  host-side concatenation and an unchanged dense cache allocation can erase
  the intended saving. At the predeclared one-day gate, close the current
  implementation as no-go/inconclusive if matched E2E, allocator, graph, and
  final quality evidence are missing; distinguish this from rejecting the
  paper. Stop and retain completed NPU services instead of leaving HBM leased.
- Before porting a CUDA attention engine's GQA or split-KV decode kernel to
  Ascend, inspect the pinned native FIA tiling and kernel source for the same
  mechanisms. The Qwen3.6 v0.23 call path passes local Q/KV head counts into
  native FIA; the inspected ops-transformer source already has BF16 GQA,
  group-size-aware head tiling, KV-length-weighted core assignment, and
  split-KV partial-output handling. This is a source-level overlap gate, not
  proof that the deployed CANN binary selected those paths or that its
  scheduling is optimal. Require the actual kernel/tiling identity and a
  shape-matched, profiler-off E2E opportunity before commissioning a custom
  FlashInfer-style operator. Do not call a direct port a new paper gain merely
  because a CUDA implementation is faster on different hardware.
- For a low-bit KV or linear paper, inventory the exact native quantization
  methods and previous host artifacts before generating a kernel or converting
  a checkpoint. v0.23 C8 uses checkpoint-provided static per-channel INT8 K/V;
  it is not KIVI's asymmetric 2-bit K/V rule or SKVQ's clipped dynamic groups
  and full-precision recent window. Likewise, saved client throughput JSON
  without a bound service/model/image fingerprint and correctness evidence is
  only a screening clue, not a transferable baseline. When quantization is a
  common stack improvement, give it to the dense control too; attribute only
  the paper-specific increment. See
  `projects/qwen36-paper-portfolio/KV_QUANT_REUSE_GATE.md`.
- For grouped low-bit KV-cache papers, do not relabel a native static-scale
  INT4 attention mode as the paper's dynamic groupwise algorithm. KIVI's
  32-token Key groups, 32-channel Value groups and full-precision residual
  tail are not expressed by the deployed FIA mode-0/mode-1 scales. Compare an
  unpacked equation probe and the native-mode derivative on identical live
  Q/K/V, with an uncompressed native oracle, but keep their single-layer
  errors separate from task accuracy or service throughput. At the declared
  one-day deadline, an output-preserving probe without packed-cache lifecycle
  and matched E2E evidence closes only the current implementation as
  inconclusive; preserve its artifacts and move on instead of declaring the
  paper disproved. See `projects/qwen36-paper-portfolio/KIVI_ASCEND_GATE.md`.
- For a low-bit native matmul graph mismatch, first measure identical-input
  eager repeats, graph repeats, and graph-versus-eager against an unmodified
  dense control at the same shape. A failed bitwise graph/eager assertion alone
  does not identify a graph bug when the quantized native eager call itself is
  non-bitwise-repeatable. Preserve the original failure and report differing
  element counts, maximum absolute and relative RMS errors without retroactively
  relaxing its threshold. A small two-run native envelope is diagnostic, not a
  model accuracy or service acceptance gate. QQQ's physical-NPU4 M16 native
  observation and separate v1/v2 artifacts are in
  `projects/qwen36-paper-portfolio/QQQ_APPLICABILITY_GATE.md`.
- Do not identify quantization arithmetic by scheme name. On pinned v0.23,
  `W4A8_DYNAMIC` passes an unquantized BF16 activation to weight-only
  `npu_weight_quant_batchmatmul`; it is not QQQ's A8W4 GEMM. The deployed
  CANN 9.1 `aclnnQuantMatmulV5` can take INT8 activation and packed INT4
  weight, but its live call mutated nearly every element of the activation
  input on physical NPU4. Preserve the failing repeat, compare *all* inputs
  before/after, and test a disposable activation copy or fresh quantized
  output under eager and NPUGraph before integrating it into a model. A
  passing synthetic copy guard is only an operator ABI/numerical gate. Include
  dynamic activation quantization and any protective copy in the local
  investment timing; compare the same graph/eager regime and exact shape to
  BF16. In QQQ's M16 and M256 graph screens, the complete native A8W4 sequence
  was slower than BF16, so that implementation was declined before costly
  checkpoint conversion. This is not a paper-wide no-go or final accuracy
  result; see `projects/qwen36-paper-portfolio/QQQ_APPLICABILITY_GATE.md`.
- For a GQA fused-selector paper, trace the decision through its kernel
  branch, data loads, output update, public wrapper, and default arguments.
  A per-head score threshold does not imply a per-head sparse output when
  the actual branch is an OR across all query heads sharing one KV head.
  Likewise an inner subblock loop does not prove a smaller active granularity
  when the wrapper defaults its subblock size to the full block. Freeze tensor
  axes and group-mask expansion with a small test before paying for model load.
  On live Q/K/V, report private-head and source-faithful group-union masks
  separately, with exact probability mass and selected-output error; keep
  their one-prompt results below the E2E/task-accuracy claim boundary.
  The FFD v2/v3 correction and scope are in
  `projects/qwen36-paper-portfolio/FFD_APPLICABILITY_GATE.md`.
- For a selector/compression threshold sweep, plot the *source-faithful*
  group-union memory fraction against exact dense probability mass and
  intermediate output drift on the same live Q/K/V. An aggressive setting
  that clears an optimistic byte-only traffic requirement but drops large
  attention mass is not a numerical pass; a safer setting that misses that
  bound does not justify a new kernel on one prompt. Neither observation is
  the user's permitted 1% E2E GSM8K loss. Before rejecting the paper itself,
  inspect author-supported granularity knobs such as subblock size and bound
  their added loop/launch cost. Retain unique NPU artifacts and stop the owned
  service after each one-shot diagnostic. In FFD v5, SBS=16/delta=5 reached
  the optimistic byte-only union-read bound but retained only 66.98% mass
  in the worst observed head and added eight subblock iterations per
  quantized block. This rejects commissioning that current selector route,
  not all workloads or the paper. See the FFD v4/v5 results in
  `projects/qwen36-paper-portfolio/FFD_APPLICABILITY_GATE.md`.
- For lossless weight-compression papers, distinguish checkpoint/startup I/O,
  CPU-offloaded weights copied on each token, and already-resident on-device
  GEMM. A paper's large TTFT/TPOT gain against a single-device CPU-offload
  baseline does not transfer to a TP-sharded model that fits in HBM. Prove a
  live offload/transfer seam before porting its decompressor; never create an
  artificially weaker control to make a paper fit. See
  `projects/qwen36-paper-portfolio/ENEC_APPLICABILITY_GATE.md`.

## Qwen3.8 BOLE + DeltaLog handoff

- Distinguish a real worker-hook correctness probe from a candidate-enabled
  serving path. A monkeypatch observed inside all four live NPU workers proves
  the hook ran; it does not prove the vLLM scheduler continuously selected it
  for live decode cohorts. The two-scope result
  `PASS_ACTUAL_TWO_SCOPE_STRICT_DISJOINT_PAIRS_SAME_ENGINE_RAW34` passed two
  separated A/B windows and the original 34 response streams, but explicitly
  did not claim continuity across the native gap or attribute device traffic
  or end-to-end latency. Do not promote that result to long correctness or
  performance.
- The 2026-12-08 MAIN follow-up at
  `execution-20261202T131927Z/yyp-dynamic-48h-20261204T132413Z.qOJ3MWZz/renewal-48h-20261206T132903Z.6dlzkvbe/queue-BOLE-DeltaLog-Q2-two-disjoint-held-pairs-per-role-FIFO.tpg1O5lh/INDEPENDENT.json`
  again passed the two-disjoint-pair live worker-hook gate with all 34 original
  routes. Its report explicitly says `candidate_activated=false`,
  `formal_performance=false`, and `continuous_dirt_through_gap_claimed=false`;
  treat it as a correctness checkpoint only. The associated native-only HTTP
  run is one reference sample and cannot be compared as a candidate gain.
- Rank-0 through rank-3 receipts from the same probe show roughly 4.45-4.61 ms
  for the pre-forward owner census, 5.09-5.18 ms for the current-draft census,
  11.87-11.94 ms for released draft metadata, and 9.59-9.69 ms for current
  role tables per observed candidate frame. These measurements are diagnostic
  wall times, not an end-to-end attribution or proof of the primary bottleneck;
  they do make repeated CPU-side census/synchronization the next discriminating
  cost to isolate. Any cached authorization must be invalidated on request,
  scheduler, KV-page, preemption, or state-epoch changes and retain fail-closed
  behavior; do not remove the frozen numerical gate to reduce this cost.
- A possible optimization is row-level caching of worker page projections keyed
  by request-generation and per-group block-table mutation epochs, with a
  top-level transaction epoch so a reader cannot observe a partial MultiGroup
  update. Epochs only invalidate cached ownership; they are not proof of owner
  truth. Reconcile against current scheduler/block-pool ownership on a bounded
  cadence and fail closed on mismatch. Audit direct writes through exposed
  NumPy/CPU buffers, request-row reuse, allocator reuse, and state-slot moves.
  In v0.30.0, `BlockTable.clear()` zeroes CPU/GPU tables but does not reset
  `num_blocks_per_row`; a cache invalidation alone is therefore insufficient.
  Keep this as an unverified optimization hypothesis until cache-hit and
  profile-off whole-model measurements show a gain under the same numeric gates.
- Earlier four-active-step plus two-native-step and dual-pair long reports
  remained formally unqualified. A 715-step comparison that matches eager but
  diverges from the frozen native MTP1 wire is a failure; eager is not a
  substitute oracle for the production comparator.
- On the pinned Qwen3.8-27B BF16 TP4, vLLM/vLLM-Ascend 0.30.0 stack with
  fixed KV capacity 938, one native-only 32K/512/BS32 measurement reported
  126.169 output tokens/s, TTFT 52.584 s, TPOT 136.890 ms, and E2E 122.535 s.
  Its candidate was inactive and formal comparison was false, so it is only a
  single-run reference, never an incremental BOLE + DeltaLog gain.
- Before claiming continuous BOLE + DeltaLog correctness, run one unreset
  service/cohort for at least 160 consecutive decode ticks. Keep mixed prefill
  on native MTP1; enable the candidate only for eligible pure-decode cohorts.
  Check every tick's rank-local recurrent state, original BF16/FP32/FP64
  thresholds, and all 34 original response routes. A runner hard-coded for one
  or three candidate frames is not a long-run implementation; changing the
  frame cap alone is insufficient when its lifecycle only authorizes the first
  A/B pair. Build and independently seal the continuous state/route ledger
  first, then execute it through MAIN on the reserved TP4 devices. Only after
  this gate passes should the same fixed-capacity, profile-off workload enter
  paired whole-model performance rounds.

## Do not do

- Do not select papers by novelty alone.
- Do not apply architecture-specific methods to an incompatible installed
  checkpoint.
- Do not claim an improvement without repeated baseline/candidate evidence under
  matching environment fingerprints.
- Do not mutate vLLM, vLLM-Ascend, CANN, drivers, or system services before the
  applicability gate and workstream checkpoint are in Git.
- Do not commit papers, model weights, datasets, checkpoints, raw profiler
  traces, credentials, or AWMCP verification values.

## Bound source versus guest-entry readiness

A bound source or pure-control PASS does not advance the actual guest software-entry gate. When source/preflight reconstruction, typed evidence views, or dynamic imports disagree with real guest execution, use [Guest-entry evidence closure](references/guest-entry-evidence-closure.md) to classify the first missing contract and choose the next action. Keep the existing attribution, matched-control, and authorization rules; this reference records execution gaps rather than a new universal gate set.

When an Ascend paper port stalls at a numerical gate, a guest file open, or device admission, use [Numerical and entry triage](references/numerical-and-entry-triage.md). It shows how to select the next discriminating check and what each outcome establishes.

For an opt-in monkeypatch layered on an existing service, follow
[Independent plugin and reuse checks](references/independent-plugin-and-reuse.md).
Verify clean removal, real worker calls, exact outputs and net speed separately.
Subtract native prefix-cache hits before attributing any saved work.

### C32 serving hook: plugin activation contract

- The pinned vLLM 0.30.0 tree loads `vllm.general_plugins` entry points through `load_general_plugins()` in V1 worker initialization. `VLLM_PLUGINS` allowlists the entry-point name. A candidate package containing `bole030_layer0_b32-0.1.dist-info/entry_points.txt` and `bole030_layer0_b32:register` can therefore install the hook inside the serving workers; launching a separate frame-limited shadow actor cannot activate the HTTP service.
- The yyp candidate package is under `qwen36-bole-migration.WWGkYAlr/v030-layer0-b32-continuous-active.Fhbvj5Mu`. Its `register()` requires the entry point allowlist, `BOLE030_LAYER0_B32_MODE=shadow`, frozen input packet, unique output root, and the admitted four-device container visibility. After the real NPUWorker loads the model, it checks Qwen3.8/TP4/native-MTP1/eager-sync contracts and patches the actual layer-0 GDN instance. Keep the candidate's exact source-hash pins and original numerical gates.
- Prove activation from the same HTTP-serving worker: plugin discovery/load, post-load installation, per-rank layer-0 `_forward_core` invocations, request IDs and token offsets, eligible pure-decode geometry, candidate/native row routing, rank agreement, actual state writes, and complete raw34 streams. A plugin import log or sidecar trace alone is insufficient. Mixed prefill stays on native MTP1.
- Before device scheduling, check the exact image's Python entry-point visibility and worker import timing on CPU. Inside the authorized MAIN window, run native control and candidate service through the same invocation shape, then require frozen short/long correctness before paired whole-model timing. When the current lease is expired, stop before NPU work and obtain a fresh window.

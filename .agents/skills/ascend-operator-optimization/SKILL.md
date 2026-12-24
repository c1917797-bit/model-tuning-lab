---
name: ascend-operator-optimization
description: Use for a new ACLNN operator, host dispatch or stream synchronization bottleneck, when reproducing a paper requires an Ascend operator, fusion or kernel change, when optimizing a measured Ascend C hot path, or when running and checking a CannBot kernel-target-driven-rsi campaign. Use ascend-cannbot-profiler for attribution alone.
---

# Ascend operator optimization

Produce a reproducible operator comparison and a decision about testing the
exact binary in the model. A standalone task may stop at the operator decision.
Keep the mechanism, measured outcome and permitted claim separate.

## Start with a new operator

Open the [first paired experiment](../../../examples/aclnn-quickstart/README.md)
before replaying any historical case. Use the actual runner and a common plus
a boundary input. Check the oracle with a deliberate error. Pick the caller's
metric and measure baseline noise before spending a candidate. Match the
installed implementation, process, case, completion point and data movement.

1. Profile separately. Associate the real API, stream and task group. Separate
   host preparation, exposed device work, post-submit wait and transfers.
   Count polling inside the wait. Keep the primary measurement unprofiled.
2. Choose one change. For serial waiting try a supported stream policy first.
   For setup cost test workspace reuse and only then a repeatable executor.
   For copies test residency. For exposed kernel cost proceed below.
3. Alternate A/B and B/A, change inputs and verify every result. Recheck
   mean, P95, CPU cost and memory in fresh processes. Stop on mismatch or a
   missed guardrail. Keep a working fallback and record the next hypothesis.
   An asynchronous service needs its own workload measurement.

## 1. Find the work worth changing

- For a paper, take the method ledger from [paper-to-ascend](../paper-to-ascend/SKILL.md).
  Name the stage and whether the port is exact, adapted or a substitution.
  Find the real dispatch site via [ascend-source-map](../ascend-source-map/SKILL.md).
  Check for a matching supported implementation first.
- For a missing primitive, build a small correct unfused reference for parity.
  A functional port can proceed without a speed claim. For a speed claim,
  get a matched baseline and [profiler](../ascend-cannbot-profiler/SKILL.md)
  trace. Capture prefill and decode separately. Count calls and exposed time,
  excluding overlap. For fusion include eliminated launches and copies once.
- For exposed fraction `f` of baseline latency and local speedup `s`, estimate
  end-to-end speedup as `1 / (1 - f + f/s)` assuming unchanged other work.
  At 10% exposed time a 2x kernel yields about 1.053x. Check the bound with
  [ascend-performance-optimization](../ascend-performance-optimization/SKILL.md)
  before spending device time. For a standalone request use its supplied
  operator contract and leave model impact unknown.

## 2. Freeze the executable contract

Use the [experiment template](../../experiments/TEMPLATE.yaml). Pin the device
lease, SoC, toolchain, driver, runtime, exact sources, build command, reference,
adapter and case hashes. Separate offline model inputs from device runtime.
For a resume, match the original inputs and reuse its baseline as instructed.
If identity differs, preserve the old root and resolve the mismatch first.

1. Extract observed shapes, distribution, strides, layout, dtype, padding,
   optional tensors, aliasing, masks, reduction axes, epsilon and rounding.
   Give each case a unique ID. Include common, tail, boundary and fallback
   cases. Fix workload weights, warmups, repeats, timing boundary, targets,
   score rule, regression limits and stop budget before generating candidates.
   For standalone CannBot, [check the scoring domain](references/cannbot-workflow.md)
   before releasing a retry budget. Report the first failing case even when
   the operator passed its oracle. Confirm the actual coding provider and
   separate new implementations from evaluations and confirmation runs.
2. Run an independent CPU or trusted device oracle on deterministic inputs.
   Specify each output's comparison domain, tolerance and strictness, exact
   passthrough bits, NaN/Inf policy and mutable state. Test an intentional
   mismatch. Check whether the nearest output value can meet the tolerance
   on real inputs. An impossible bound blocks acceptance. Preserve it and
   report a witness, even if an existing campaign continues for diagnostics.
3. Trace case attributes through the adapter to the **executed** call. Flip
   one flag and verify the relevant argument and branch change. A hard-coded
   flag leaves a coverage gap even when every report says passed.

## 3. Implement and measure one mechanism

Choose a single hypothesis from the trace. Save the predicted effect and
what measurement would disprove it.

| Observation | Candidate | Check before timing |
| --- | --- | --- |
| Intermediate GM round trips | Fuse a producer and consumer or reuse a dead buffer | Prove last use, alias safety, output precision and actual bytes moved |
| Copy and vector work serialized | Pipeline independent tiles with two slots | Budget aligned live storage per slot plus scratch, prove event ordering, drain and tail |
| Idle cores or uneven tails | Change partition or tile size | Enumerate ranges per core and tile, check each required output is written exactly once |
| Reduction dominates | Change reduction order or vectorization | Check accumulation precision, cancellation, masks and extreme inputs |

For CannBot use the [workflow runbook](references/cannbot-workflow.md).
For 310P/310P3 standalone runs, missing counters or contradictory task and
event timings, consult the [310P3 decisions and counterexamples](references/standalone-310p3.md)
before choosing a kernel change. Score
without profiling, then measure the same installed binary separately.
Check that both the proposed change and its implementation cite measured
values from the right parent and latest trial. Keep failed builds out of
the measured history even when they consume a budget slot.

For a manual experiment, change only the authorized operator seam in a workstream. Build for
the actual SoC into an isolated install prefix, save the binary hash, prove
the loaded package and dispatch with a tiny device case, then run all oracle
and boundary checks. Reject compile, dispatch, correctness and coverage errors
with their own reasons. Keep failed attempts out of performance aggregates.

On the same isolated device use the frozen protocol. Synchronize before and
after the timed region, keep setup outside it, and record transfer costs at
the declared boundary. Interleave repeated parent and candidate runs where
the runner permits. Preserve every sample, direction changes and dispersion.
Report frozen targets separately from measured parent times. Apply the
predeclared confirmation rule before selecting any candidate. A prediction,
one high score or a successful verifier alone cannot establish adoption.

## 4. Return to the paper

For TP4 fusion, graph replay, communication overlap or a fluctuating model
gain, read the [window attribution guide](references/tp4-window-attribution.md).
Compare absolute times in both arms. Check the actual per-step widths, each
rank's state updates and every matched repetition before reporting a gain.
A shorter collective or more overlap can coexist with a slower model.


Return the case table, source and binary hashes, command, actual executor,
oracle and coverage results, repeated measurements, decision, evidence paths
and rollback. Preserve rejected attempts with the first failed gate and a
testable next action. See the [double-buffer comparison](../../experiments/exp-20261217-mrope-double-buffer.yaml).

For a qualified candidate, use [runtime-monkeypatch-delivery](../runtime-monkeypatch-delivery/SKILL.md)
for a removable default-off integration. Prove activation on every worker,
record actual dispatch and fallback counts, and verify disable and restart.
Use [paper-to-ascend-reproduction](../paper-to-ascend-reproduction/SKILL.md)
to compare the same algorithm with only the backend switch changed.
Recheck block outputs, cache and multi-step state, then run
[service benchmarks](../ascend-benchmark-evidence/SKILL.md) and
[paired quality](../ascend-model-quality-evaluation/SKILL.md). Record the
operator, model performance and quality decisions separately. If a gate
fails, restore the original path and check recovery before closing.

## Reviewed practice

- 310P3 五个 FP32 案例只支持局部选择。八块均分且每块不超过 8192 元素并按 16 对齐时试 tileNum 1，保留双缓冲和大输入回退。整体目标未达成。 (`exp-20261217-add-example-310p3`)

See [review ledger](../../lesson-review.json) for source fingerprints and scope. Check current status before reuse.

## Historical decisions

- 复现 Add 时在干净副本构建真实调用器，使用相同移植基线与固定输入。逐调用校验，每次仅改变同步、复用或分块中的一项。 (`add-example-host-sync-20261218`)
- 先确认判据能覆盖实际执行用例，再绑定输入、执行器和完整重复报告。失败尝试与不同候选分别计数，按最保守配对收益判断，模型收益另验。 (`cannbot-operator-evidence-20261217`)

See [review history](../../lesson-review.json) for linked evidence and limits.

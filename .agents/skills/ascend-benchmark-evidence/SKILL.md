---
name: ascend-benchmark-evidence
description: Use to design, run, compare, or review Ascend NPU model-inference benchmarks; require correctness-first, apples-to-apples evidence and separate cold, steady, boundary, lifecycle, and resource measurements.
---

# Ascend Benchmark Evidence

## Purpose

Produce evidence strong enough to accept or reject an inference optimization
without confusing environment drift, warmup, caching, or workload changes with
real improvement.

For a kernel candidate, first request the exact build, case coverage,
numerical results and repeated device measurements from
[ascend-operator-optimization](../ascend-operator-optimization/SKILL.md).
Use the actual model workload here to establish service impact.

## Baseline reuse

Before scheduling a benchmark or quality run, check for existing accepted
baseline evidence. Compare the frozen baseline source, model and tokenizer,
runtime image, drivers, topology, binding, isolation, service settings, inputs
and order, generation options, concurrency, warmups, repetitions, scoring and
measurement method. Verify raw hashes, coverage and release evidence.
Record the source run IDs and the comparison in the current handoff.

Reuse a complete match unless the protocol requires a new interleaved or
contemporaneous control. On drift or missing proof, record the mismatch and
measure the required control under the new contract. Keep old evidence intact.
A matching host name alone cannot establish compatibility.

## Protocol

1. Freeze model and tokenizer revisions, dtype or quantization, batch and
   sequence distributions, request concurrency, parallelism, seeds, dataset
   slice, framework settings, compilation or graph mode, and device binding.
2. Declare the primary metric and thresholds before running the candidate.
3. Run correctness gates first: load success, output validity, numerical or
   task-quality tolerance, deterministic checks where applicable, and expected
   NPU execution.
4. Compare baseline and candidate under matching commands and controlled order.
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

## Translation and progression gates

Operator or microbenchmark speedup is mechanism evidence, not a service result.
Before predicting E2E impact, record the real service shapes, affected calls,
covered fraction, baseline and candidate per-call delta, overlap or critical
path, and an optimistic maximum service-level benefit. Then measure the same
candidate bytes in the service.

Separate diagnostic instrumentation from the candidate treatment. Profiled or
instrumented timing may select a hypothesis, but must not be reported as the
candidate's performance result unless the instrumentation overhead is isolated.

Use a predeclared fail-fast progression: first run correctness and representative
low/high boundary concurrency. Expand to the full repetition matrix only when
every primary metric passes its progression threshold and no safety, quality,
or tail-risk gate fails. Preserve the stopped result; do not consume a full
matrix to reconfirm a clearly missed gate.

## Comparability Gate

Do not compare results when material source, model, hardware, driver, firmware,
CANN, framework, container, power mode, topology, workload, or cache state
differs. Re-baseline instead.

## Baseline identity in progress reports

Read the owning workstream's latest decision and referenced raw summaries
before answering what the current baseline or gain is. Name separately:
the historical frozen denominator, the fresh control for this iteration, and
any retained optimized component used as the next development reference.
Newer files do not automatically supersede the contractual baseline.

Report model/dtype, TP/DP and physical devices, MTP/speculation, workload slice,
cache/compilation regime, date/run ID, units, samples, repetitions, and the
aggregation actually used. Do not label a P50 summary as P95. For median of
per-run P95, calculate per-run P95 first; do not pool requests or average P95
values under a median label. Link the original paired artifacts and hashes.

A compile-specialization treatment may improve first-unseen-shape TTFT without
improving warmed arithmetic. Separate first-shape, warmed, startup/warmup and
mixed-arrival evidence; establish compiler attribution from traces/cache-key
evidence rather than latency gaps alone. Do not multiply its gain by historical
fusion gains from another denominator.

A 32-request single-repeat low/high-concurrency screen is screening evidence,
not a completed repetition matrix. Natural EOS preserves stopping semantics but
may change output lengths and batch occupancy; report those differences and
avoid attributing the entire TPOT/throughput delta to kernel speed. An accepted
quality canary is not the full-dataset quality gate. Recheck artifact hashes
before calling a stored decision independently verified.

See [case evidence](../paper-ingestion/references/selection-baseline-lessons.md)
when separating historical and fresh Qwen performance claims.

## Model switches and interrupted evaluations

- For every model switch, use the [pinned query_rewrite.jsonl protocol](../../../benchmarks/query_rewrite/README.md).
  Run `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect` before planning.
  Require all 357 original rows at **fixed batch 1, 5, 8, 16** in both paired stages.
  Keep the common 320-row measurements and the 37-row coverage checks separate.
  Require `joint rewrite report` with both receipts per stage. Do not substitute
  concurrency sweeps, a normalized copy, synthetic inputs or historical summaries.
  Report missing cells as unmeasured. Empty answer labels cannot establish quality.
  Only use an engine after separate authorization. A plan grants no device access.
- Link the artifact revision and weight inventory to the actual loaded model,
  then to the served alias. An architecture class or alias alone is ambiguous.
  Finish heavy file hashing outside timed windows. Assign one owner to a
  matrix. Mark overlapping cells, retain their artifacts and replace only
  affected cells when the frozen protocol permits. Recompute from the
  accepted cell hashes.
- If a prompt repair changes even empty turns, retain the original dataset,
  freeze the new bytes and row mapping, and compare both arms on that version.
  Never combine a pre-repair control with a repaired candidate.
- On interruption, distinguish the controller exit, service health, client
  completion and scorer coverage. Verify cache integrity and exact sample IDs
  before resuming. Count unique answers per scoring filter. A healthy server,
  a successful exit or an intact partial cache cannot establish a full score.
- With empty reference answers, report deterministic drift separately from
  semantic correctness. For a requested semantic guarantee, freeze a paired
  review rubric, cover the required population and retain disagreements.
  Keep one-token EOS completions in TTFT counts and report missing TPOT
  intervals instead of inserting zero.

See [Qwen controls, switch evidence and replay](references/qwen-delivery-and-switch.md).

## Additional review traps

- Throughput alone can hide latency or correctness regressions.
- Averages can hide tails and instability.
- A single warm run cannot establish steady-state performance.
- Host telemetry cannot prove physical NPU execution.
- A faster compile cache hit is not a cold-start improvement.
- Matching response bytes are strong deterministic evidence, but they are not
  automatically full semantic accuracy when generation is stochastic, natural
  stopping differs, or the reference dataset lacks ground-truth answers. State
  the exact quality claim the oracle supports.

## Verification

- Baseline and candidate environment fingerprints match.
- Correctness gates pass before a performance win is accepted.
- Commands, thresholds, repetitions, and exclusions are recorded.
- Candidate bytes, activation evidence, and diagnostic overhead treatment are
  recorded.
- Microbenchmark claims include an E2E translation bound and are not relabeled
  as service wins.
- Cold, steady, boundary, lifecycle, and resources are reported separately or
  explicitly marked out of scope.
- Raw artifact hashes resolve and no protected data is committed.

## Reviewed practice

- Qwen3.8 复建逐工况报告 20 对、最低增益 32.70% 和 23488 个一致 token。离线结论不能批准部署。 (`exp-20261221-qwen38-rebuild`)

See [review ledger](../../lesson-review.json) for source fingerprints and scope. Check current status before reuse.

## Historical decisions

- 交叉核对版本合同、阶段顺序、原始数值行、控制器收据及提交。证据矛盾时暂停结论，不能从控制器退出推断完整验收。 (`skill-replay-20261219`)

See [review history](../../lesson-review.json) for linked evidence and limits.

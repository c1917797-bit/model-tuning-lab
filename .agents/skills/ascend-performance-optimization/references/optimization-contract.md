# Ascend Performance Optimization Contract

Use this reference to turn profiling or benchmark evidence into one bounded
optimization candidate. Keep machine-specific paths and measured values in the
owning experiment, not in this reusable reference.

For model switches, [check the effective prefill mode and worker calls](../../../../docs/SWITCH_PREFILL_EVIDENCE.md).
Start with the [local model pair](../../../../docs/SWITCH_CHECKPOINT.md).
For [CPU comparisons](../../../../docs/SWITCH_PAIR_RUN.md), check uncached
answers against timed cached decoding. Compare the target to its own native
path first. Preserve adverse decode results even if first-token latency falls.
Never count the source CPU default as a reviewed old-best service baseline.
If a reviewed native baseline passes the frozen objectives, keep it.
For [one offline follow-up](../../../../docs/SWITCH_ARRIVAL_GUIDANCE.md),
verify the profile against the previous screen before preferring a single
changed setting within the declared search tolerance. Keep the original GP
scores for prediction and calibration. Respect prior exclusions, action stops,
budget and continuation quotes. Measure both business pairs independently.
With chunking off, ignore block length when explaining an optimization.
Keep same-target failures when only that inactive length changed. Check
per-step TP calls before proposing a single-shape operator, and rerun both
paired stages on the original 357 requests at fixed batch 1, 5, 8 and 16.
Before rescreening a failed configuration, [check the reason](../../../../docs/SWITCH_QUALITY_VETO.md).
Changing a speed limit or the diagnosed bottleneck leaves an output failure
in force for the same execution and reference answers. Use old batch summaries
for diagnosis only. Keep them out of the service predictor and the four results.
When both layouts require [HYPIC replay](../../../../docs/SWITCH_HYPIC_REPLAY.md),
prune widths below the largest private suffix plus its seam before spending
the trial allowance. Check per-replica step capacity and hot-path evidence.
An HTTP success alone does not establish that the plugin restored state.
For [mixed batches](../../../../docs/SWITCH_HYPIC_MIX.md), count builds,
reuses, skips and restored tokens separately. Include the longest concurrent
rank tail once. A fallback changes the planned mix. Retain its cost, exclude
the trial from learning and keep the query_rewrite reservations independent.
Inspect [tail latency](../../../../docs/SWITCH_ARRIVAL_TAIL.md) at
each fixed width and in each frozen arrival cohort. For a P95 witness,
split its own first-token time at client dispatch. If synchronized
rank events exist, report the union of same-replica intervals, their
mixed steps and the uncovered time. Seek critical-path evidence before
assigning a cause or generating an operator. Keep step tracing offline.

Use [per-signature gate bounds](../../../../docs/SWITCH_ARRIVAL_SITES.md) before
reviewing a native replacement. A large native share cannot establish a
regression. Compare each paired round against control uncertainty and gaps.
Keep alternative chains when calculating the time exposed by replacement.
Leave shared work intact when bounding exclusive time. A shape-specific
CPU example requires the same lead on every repeat beyond competing
shapes, clock errors and gaps. Verify every remaining observed shape on
the native fallback. Keep shift diagnostics separate from latency gains.
If the measured gate gets shorter and the competing family grows in every
matched profile, inspect the suggested axes before another fusion.

For a traced [arrival tail](../../../../docs/SWITCH_ARRIVAL_PATH.md)
inspect the same offered request in both arms. Distinguish client
dispatch delay from measured server queueing. Require slot-preserving
dependencies, rank clocks and complete first-token paths. Hold any
setting suggestion if a repeat does not reproduce the slowdown or the
uncertainty bounds admit a competing bottleneck.

For [paired screens](../../../../docs/SWITCH_PAIRED_THROUGHPUT.md), compare
the arm medians and total work per unit time against the same targets.
Use the tighter throughput margin for search. Charge a failed performance
screen and keep it distinct from a quality failure. Never add overlapping
arrival windows or let a good workload cancel a failing one.
Before timing a cached multi-token schedule, [compare each prefix](../../../../docs/SWITCH_PREFILL_STATE.md)
against a fresh control. Discard schedules with state or logit drift even
when every top-1 token agrees. A failed baseline is a diagnostic control only.
For the [tiny CPU prefill study](../../../../docs/SWITCH_PREFILL_TIMING.md),
compare against a correct native schedule under the same token cap. Profile
history copies, projections, convolution, recurrence and validation outside
the timed processes. Keep other time explicit. Withhold a patch recommendation
on noisy total latency or consistent last-step regression. Preserve all four
original [query_rewrite receipts](../../../../benchmarks/query_rewrite/README.md)
as separate requirements even when every synthetic comparison passes.
In [multi-step CPU replay](../../../../docs/SWITCH_DECODE_REVIEW.md), use
the end of the actual prompt to separate prefill and decode. A single-token
call can still be part of the prompt. Pair the two stages within each block
before attributing savings. When a flagged slowdown is within native-repeat
noise, repeat the clocks and keep the veto. Compare independent profiles
and uninstrumented stage times before attributing a phase change to a kernel.
For [first-step attribution](../../../../docs/SWITCH_ONSET.md), measure the
last prompt block, greedy selection and subsequent forward separately. Repeat
the same token on private copies of both prefix states with each executor.
Treat inconsistent crossed effects as unresolved. Logical cache size is
different from bytes transferred. A shorter first step can still increase
end-to-end time when a prompt split adds work.
Use [constrained CPU retests](../../../../docs/SWITCH_FEASIBLE.md) to check
whether a choice repeats under the same prefix and decode limits. Never let
a faster option with a decode veto disqualify one that passed. Historical
CPU windows can price diagnostic repeats only. Preserve both full 357-row
comparisons at every fixed batch, including all tail requests.
For [fixed-position CPU feedback](../../../../docs/SWITCH_STEP_FEEDBACK.md),
compare matching decode indices across both panels as well as each trial's
own peak. Check native repeat noise, worker and order effects. Keep forecasts
separate from observed outcomes. With only negative outcomes include the
always-negative baseline and withhold promotion.
Use [matched controls and a frozen reference position](../../../../docs/SWITCH_GUARD_REPLAY.md)
when several decode steps are inspected. Keep each block's positions together
in sensitivity checks. An isolated or control-matched slowdown is insufficient
for an operator request. Keep the original thresholds and workload in force.

## Candidate ledger

Record at least:

| Field | Required evidence |
| --- | --- |
| Candidate ID | Workstream, experiment, branch, and commit |
| Runtime identity | Model/tokenizer, dtype/quantization, image, framework, CANN, driver, firmware |
| Execution path | Dense/MoE/MTP/speculation/cache/graph features actually enabled |
| Baseline | Workload, TP/DP, physical devices, port, warmup, repetitions, metric aggregation |
| Symptom | Measured phase and metric with raw artifact hash |
| Cause | Profiler/source evidence and confidence; label a diagnostic hypothesis explicitly |
| Opportunity bound | Covered calls, non-overlapped cost, optimistic local and E2E benefit |
| Treatment | One primary changed seam and exact candidate bytes/configuration |
| Activation | Per-worker/rank/process markers and disabled-control behavior |
| Guardrails | Correctness oracle, quality gate, memory/tail/stability/resource ceilings |
| Progression | Canary, fail-fast concurrency, full matrix, and stopping thresholds |
| Rollback | Disable/uninstall/restart/cleanup commands and expected proof |
| Decision | Accepted/rejected/inconclusive/failed plus next materially different hypothesis |

## Model switch performance checks

For every switch, including configuration-only changes and a fallback to
existing operators, keep the [original query_rewrite.jsonl](../../../../benchmarks/query_rewrite/README.md)
as the required performance workload. Run `joint rewrite inspect` before
ranking. Use fixed Batch 1, 5, 8, 16 with all 357 physical rows in each
arm. Keep the 320 primary rows and 37 supplemental rows separate. Preserve
duplicates, the final padded batch and the two independent comparisons
against `new_native` and `old_best`. Verify all four receipts with
`joint rewrite report`. Mark missing results unmeasured.

When a [generator excludes a shape](../../../../docs/SWITCH_GRAPH.md),
check its exact tensor, source site and reviewed fallback before planning a
new treatment. Preserve the full workload even if the fallback is slower.
Do not infer model token counts from bytes or substitute a profiling run,
concurrency sweep or operator test for fixed batches. Engine use requires
separate authorization.

## Strategy matrix

### Compute or operator

Check real shapes, dtype, layout, call count, stream overlap, fusion incumbent,
and supported CANN/vLLM-Ascend paths. A microbenchmark must beat the correct
incumbent at service shapes and still pass E2E.

### Memory, KV/cache, or capacity

Separate bandwidth, allocation, fragmentation, copy, eviction, and capacity
effects. Report both latency and usable capacity. Never treat lower allocation
as a win when cache hit rate, output validity, or lifecycle safety regresses.

### Scheduler, batching, or CPU launch

Measure queueing, batch formation, engine steps, Python/CPU gaps, request
distribution, and tail behavior. Preserve request semantics and compare the
same arrival pattern, stopping behavior, and output-length distribution.

### Communication or topology

Prove physical rank/device mapping, collective call shapes, critical-path
overlap, cross-rank skew, and lifecycle correctness. A summed HCCL duration is
not removable wall time. Fresh-process and crash/restart canaries precede E2E.

### Graph, compilation, or specialization

Separate cold compile, first-unseen-shape, warmed shape, cache reuse, and mixed
arrival evidence. A cache hit or narrower shape set is not an arithmetic speedup.

### Lifecycle or resource contention

Attribute processes, containers, ports, device claims, CPU/NUMA placement,
memory, and leaked state before modifying code. Do not terminate or mutate
unowned workloads. Repeated start/stop and cleanup proof are part of acceptance.

## Candidate rejection rules

Reject or redirect before expensive runs when:

- the optimistic opportunity bound cannot reach the milestone;
- the candidate targets a path not enabled by the live workload;
- a supported exact path already provides the treatment;
- correctness or quality recovery depends on a forbidden feature;
- activation cannot be proven in every required process;
- the rollback is not bounded;
- the same candidate bytes already reached a deterministic terminal result.

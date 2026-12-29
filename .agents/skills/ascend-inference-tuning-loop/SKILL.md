---
name: ascend-inference-tuning-loop
description: Use for every Ascend NPU inference optimization from hypothesis through baseline, implementation, measurement, decision, rollback, and learning; preserve successful and failed stages as pushed Git history.
---

# Ascend Inference Tuning Loop

## Purpose

Turn tuning into a cumulative flywheel:

```text
orient -> hypothesize -> baseline -> change -> verify -> measure -> decide
   ^                                                           |
   +---------------- record, learn, and select next loop <------+
```

Success, regression, failure, and inconclusive evidence are all useful when
their conditions and decisions are reproducible.

## Experiment Contract

For experiment evidence, use one ID such as `exp-YYYYMMDD-short-name`,
one `work/*` branch, and one
`.agents/experiments/<id>.yaml` record. Declare before implementation:

- objective and bottleneck hypothesis;
- model, workload, hardware, framework, and source identities;
- one primary variable to change;
- correctness guardrails;
- acceptance, regression, abort, and resource thresholds;
- benchmark commands, repetitions, and artifact destinations;
- rollback and cleanup commands.

## Model switch loop

Start with the [switch decisions and counterexamples](references/switch-lessons.md).
Check both model identities, the exact claim and the applicable lesson before
reusing an implementation. Prefer an unchanged baseline, a configuration change
or an upstream adapter when sufficient. Use the [P0 procedure](references/switch-p0.md)
for the offline workflow. For a closed route, keep its original decision and
identify the changed hypothesis before spending another trial.

Every model switch requires the [original query_rewrite.jsonl benchmark](../../../benchmarks/query_rewrite/README.md).
Before ranking, run `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`.
Reserve all 357 requests at fixed batch **1, 5, 8, 16** for each arm.
Compare the optimized new model first with its native version, then with the
best old model. Keep the 320 common rows and 37 tail rows separate in both
pairs. Only an independently authorized run can supply the four receipts
for `joint rewrite report`. Mark missing results unmeasured. Keep concurrent
load tests, profiling, screening and quality evaluations separate. If the
remaining budget is insufficient, report the gap and preserve all four widths.

Run the controller in the repository root. Keep each round's files in a
private experiment directory outside Git. Substitute their paths below.

```sh
python scripts/switch_loop.py plan CASE.json --out PLAN.json
```

1. Establish [environment identity](../ascend-npu-environment-orientation/SKILL.md)
   and [baseline compatibility](../ascend-benchmark-evidence/SKILL.md#baseline-reuse).
   Verify cch910 through [host maintenance](../chicaihong01-host-maintenance/SKILL.md)
   before remote access. The controller does not grant a device lease.
2. Verify the [minimum-cost cover](../ascend-architecture-fit/SKILL.md#model-switch-cover).
   Apply [performance admission](../ascend-performance-optimization/SKILL.md#entry-gate)
   to candidates. Multi-task Gaussian process predictions and two-step
   lookahead rank the next experiment. Spend only the admitted first step,
   then replan from its measured outcome.
3. Use the approved runner for the selected treatment and matching control.
   Verify activation, correctness, repeated measurements and cleanup. Keep
   [model quality](../ascend-model-quality-evaluation/SKILL.md) separate from
   timing. The loopback client in `scripts/switch_probe.py` screens a fixed
   prompt. Verify the serving worker's physical binding and the actual
   treatment independently. The prompt alone cannot establish general
   quality. With no valid receipt, record the blocker and stop.

```sh
python scripts/switch_loop.py observe CASE.json PLAN.json RECEIPT.json --out NEXT.json
```

Review the [Bayesian update](../mst-experience-ingestion/SKILL.md#model-switch-feedback)
and record the decision in the experiment. Keep the original inputs and
receipt. Use the next case only within its verified scope and remaining
budget. Recheck live resources before a successor. Deployment authorization
is a separate decision.

## Opportunity and mechanism admission

Before implementation, quantify why the proposed seam can close a meaningful
part of the declared target gap:

- use exclusive or non-overlapped wall time when available; summed durations
  from overlapping streams are only hotspot-ranking evidence;
- record the affected call count, shapes, execution phase, and the fraction of
  service work the candidate can actually cover;
- estimate an optimistic E2E bound. If perfect removal of the measured cost
  cannot reach the next milestone, reject or redirect the candidate unless it
  unlocks a named, separately testable downstream benefit;
- state whether the change is a diagnostic or a treatment. A diagnostic may
  accept or reject a hypothesis, but its timing is not an optimization result.

Verify the mechanism against the exact pinned image and live import path before
editing. A historical checkout, similarly named class, test stub, or old source
map is not proof of the runtime object used by the service.

## Stage Checkpoints

Commit and immediately push each coherent stage:

1. `planned`: hypothesis, scope, metrics, thresholds, and rollback.
2. `baselined`: current environment and repeated baseline measurements.
3. `attempted`: one bounded implementation or configuration change.
4. `verified`: correctness and target-device checks.
5. `measured`: raw-artifact hashes plus summarized comparable results.
6. `decided`: accepted, rejected, inconclusive, or failed, with reasons.
7. `recovered`: if needed, revert or disable failed code and prove the final
   branch tree is safe while retaining prior commits.

Do not squash, amend, force-push, or delete negative-result history. A failed
attempt may remain as an intermediate workstream commit; it must not remain
active in the final tree merged to `main`.

## Decision Rules

- `accepted`: correctness passes and predeclared performance/resource
  thresholds are met across comparable repetitions.
- `rejected`: measurement is valid but thresholds are not met.
- `inconclusive`: evidence is insufficient or conditions are not comparable.
- `failed`: implementation, runtime, correctness, or safety gate failed.

Never relabel an inconclusive run as a regression or improvement. Select the
next loop from evidence, not from an unrecorded intuition.

## Closed routes and successor experiments

For every rejected or failed route, record the exact code/configuration hash,
first observed failure phase, logs or markers that localize it, and cleanup
result. Do not rerun unchanged bytes after a deterministic failure.

A successor must change a material hypothesis or implementation and add a
bounded test that targets the recorded failure phase. Fixing a visible defect
does not establish root cause until the failure phase or measured outcome
changes. Keep the old route closed when a fix leaves the original stall,
timeout, correctness failure, or performance result unchanged.

## Partial wins and runtime backports

Keep a useful component separate from the delivery decision. For each
lower-is-better metric, compute the allowed latency from the contract's
control and reduction target. Subtract that limit from the observed latency
before rounding. A successor needs enough additional, non-overlapping
savings after integration costs to close any positive gap. Report incremental
gains against the previous stack separately. Test the combined stack before
expanding a screen to the full matrix.

For workspace or scheduling changes, prove actual work on each rank after
warmup. Separate graph replay from new capture and fallback. Compare a
fixed deterministic request and its completion time with the retained
control. On unexpected output drift or timeout, disable the change and
preserve the first difference, stream ordering and buffer ownership evidence.
After reconnecting, recheck live device owners and runtime identity before
resuming. An old lock or receipt does not establish current availability.

See [Qwen T32–T37 and numerical counterexamples](../ascend-benchmark-evidence/references/qwen-delivery-and-switch.md).

## Git and Artifact Rules

- Commit small configuration, code, summaries, commands, and checksums.
- The only dataset approved in Git is the byte-pinned
  `benchmarks/query_rewrite/query_rewrite.jsonl`. Keep other datasets, weights,
  checkpoints, traces, dumps and large logs in controlled storage.
- Keep all four original timing receipts, model outputs and the full cost
  ledger in a private directory outside Git. Publish only reviewed, redacted
  summaries and checksums for these artifacts.
- Push each stage to the designated branch. For [model switch development](../../../docs/SWITCH_GOAL.md),
  stop publication at the review branch and continue offline work there.
  Keep the separate `work/*` requirement for Monkeypatch experiment evidence.
- Merge into `main` only with separate authorization. Preserve intermediate
  commits with a non-fast-forward merge.

## Verification

- The experiment record advances monotonically through named stages.
- Every result points to the exact code and environment commits.
- Every admitted candidate has a recorded E2E opportunity bound and real
  runtime-path proof.
- All outcomes include a reason and next-loop recommendation.
- Rejected and failed routes identify the exact bytes and evidence required for
  any materially different successor.
- Failed active changes are recovered before integration.
- Local branch equals its upstream after every stage checkpoint.

## Reviewed practice

- Stable30 组合收益与单项贡献分开。只有目标要求归因时才固定构建单独切换 GDN。 (`exp-20261221-qwen38-stable30`)

See [review ledger](../../lesson-review.json) for source fingerprints and scope. Check current status before reuse.

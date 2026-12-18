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

Use one ID such as `exp-YYYYMMDD-short-name`, one `work/*` branch, and one
`.agents/experiments/<id>.yaml` record. Declare before implementation:

- objective and bottleneck hypothesis;
- model, workload, hardware, framework, and source identities;
- one primary variable to change;
- correctness guardrails;
- acceptance, regression, abort, and resource thresholds;
- benchmark commands, repetitions, and artifact destinations;
- rollback and cleanup commands.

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

For budgeted search, freeze a trial cap, device-time allowance, minimum
useful incremental gain and validation reserve. Charge failed attempts.
After each attempt record remaining budget, best eligible revision, next
mechanism and its estimated marginal benefit. Stop if no distinct route
can plausibly clear the incremental threshold or the next test would consume
the reserve. Meeting the target alone does not close a credible opportunity.
Unused slots are allowed. Lock the winner (or baseline) before independent
validation. Do not retry on that holdout.

Report attempts, first qualifying attempt, and measured device cost through
selection. Sum synchronized elapsed seconds times occupied devices across
attempts, including setup and controls. Identify this as a wall-clock proxy,
split cold and warm runs, and report evaluation separately. For speedup S
(baseline latency / candidate latency), report 100*(1-1/S) percentage points
of confirmed latency reduction per total search device-second by dividing
that reduction by search cost. Use zero credited gain for rejected candidates,
unknown for missing evidence or zero cost. Report raw gain and cost alongside
the ratio. A high ratio cannot waive correctness or tail gates.

### Reallocate after each observation

Track the frozen control for absolute acceptance and the best eligible
candidate for replacement. With comparable paired speedups S_old and S_new,
incremental latency reduction is 1 - S_old/S_new. For example, 1.50x to
1.53x saves 1.96%, below a 3% hurdle. A baseline win alone cannot displace
the incumbent. If control drift or variation could erase the margin, use
a direct paired check when it can change the choice and fits the budget.
Otherwise retain the incumbent and report uncertainty.

Reserve independent confirmation first. Give the next search slot to one
open mechanism only when observed evidence supports enough remaining
avoidable time to clear the hurdle. Rank by conservative incremental gain
per remaining device-second spent on that route. Update cost estimates
from comparable attempts, separating compilation. For an uncertain but
plausible route, fund only the cheapest discriminating check and charge it
to search. If no check can change the choice, release unused slots. Do not
spend one slot per idea by default. Record the chosen or skipped route,
supporting observation, remaining budget and stop condition. When no
candidate qualifies, retain baseline or repair a specific failed gate.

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
- Keep datasets, weights, checkpoints, traces, dumps, and large logs outside
  Git; reference immutable hashes and controlled locations.
- Push every stage to the current workstream branch.
- Merge the completed branch non-fast-forward so intermediate learning remains
  reachable from `main`.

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

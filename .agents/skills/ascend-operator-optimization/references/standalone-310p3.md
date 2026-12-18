# Ascend310P3 standalone profiling with CannBot

Use this route for an existing Ascend C build and ACLNN runner when the
standalone controller does not deliver device counters to the coding agent.
Keep this knowledge transfer one-way. The device job used an external
project adapter and the unmodified official plugin. The maintainer scripts
below validate exported copies offline. They are not dependencies of the
device job and cannot change its selection or verdict.

The [measured example](../../../experiments/exp-20261217-add-example-310p3.yaml)
covers an FP32 AddExample fixture. See the [reproduction guide](../../../../examples/add-example-310p3/README.md)
for the full reports, both patches and original adapter sources. The direct
two-build comparison does not issue a workflow verdict. Adapt the capture and parser together for
any different operator. Keep the [official workflow](cannbot-workflow.md)
responsible for scoring, recovery, selection and independent verification.

## Check the actual backend

At official `cann/cannbot` commit `ba2de6e5e30f4512d970974feb4aac7db410c878`,
inspect `campaign_foundation/staged.py` and the effective config in
`optimization/state.json`. In this revision `_profile_installed` returns
immediately when `self.standalone` is true. The installed `msprof` and
`device_profile_cases=1` did not override that branch. In the first official
search, all six exploration records had `device_profile_evidence=null` and
`profile_coverage=[]`. If this recurs, check the selected backend before
reinstalling tools. Distinguish an unavailable executable, a skipped call,
an incomplete export and a valid CSV missing from the next agent's input.
When profiling is required, disclose the gap before another proposal and
verify the separate capture path below. Mark a timing-only run explicitly.

Without a compatible projection the 310P3 route uses `code_first` and
disables report calibration. A device-only profile can contain zero
primitive records. It supplies platform limits but cannot explain a stall.
Do not enable the single-core 910B1 donor projection for a multi-core launch.
Recheck those assumptions at each new revision.

Freeze the actual adapter, runner sources, profiling binary, build flags,
target device, score anchors and budget. Use a fresh project for a changed
adapter. Point the campaign at a project-owned wrapper and pin its digest.
Pin its dependencies as well. Reseal the reference with the installed
`prepare_reference.py`. Keep the official checkout clean. Use
`run_workflow.py` with the harness, workflow YAML and actual provider.
A provider relay must preserve the separate execution and verification roles.
Where the executor blocks waiting for the controller, let inner agent calls
run on a separate channel.

## Probe before the campaign

Run a known-correct installed build on the assigned device. For the 310P3
example, enable `AddConfig("ascend310p", aicoreConfig)` and package with
`bash build.sh --pkg --soc=ascend310p --ops=add_example`. Check the package
contains the kernel and that the launched operation actually uses it.
Use the same runtime and dependencies as the real child process.

The example profiling binary runs the same five four-dimensional shapes,
inputs, dtype and oracle as the scoring runner, in order, within one process.
It selects device 0 explicitly, warms up three times per shape, then submits
20 measured calls per shape. It checks the final output of each shape.
Require a fresh output directory and successful application checks.

```bash
# Device-side example using only CANN and the project runner.
test -x "$profile_runner" && mkdir "$capture" || exit 1
ASCEND_VISIBLE_DEVICES=0 msprof --application="$profile_runner" \
  --output="$capture" --task-time=on --aic-mode=task-based \
  --aic-metrics=PipeUtilization || exit 1
```

On the analysis machine, copy the unique CSV out of the capture. In the
maintainer checkout, point `csv` to the copy and `summary` to a new local
file outside Git. Verify the source hash after transfer.

```bash
python3 .agents/skills/ascend-operator-optimization/scripts/summarize_add_msprof.py \
  --csv "$csv" > "$summary" || exit 1
```

Check the export itself even on exit 0. A parser fallback can still yield
valid counters. Match the device, kernel, dtype, shapes, block counts and
sample order. Require 115 tasks for this fixture. Remove warmups per shape
before taking per-metric medians. A CSV cannot establish binary identity or
numerical correctness. Preserve those checks separately.

## Feed evidence into each decision

1. **Score first.** Delegate build, install and the uninstrumented evaluate
   call to the original evaluator. Keep its event boundaries, report file and
   mean unchanged. Record the report SHA-256, snapshot ID and repeat index.
2. **Profile the same installation.** Before returning from a successful
   evaluate step, launch the separate profiling process under the same device
   lease. Verify installed library and kernel hashes across the capture.
   Verify the report hash again. Reject mismatches, failed CPU checks or
   incomplete captures. Bound any telemetry-only retry. Keep each attempt in
   a separate directory. Do not use timed data from the instrumented run to
   fill missing scores.
3. **Join by identity.** Map each verified report to a unique CSV digest,
   candidate and repetition. Supply current accepted parent and most recent
   successful measurement to both exploration and implementation. They can
   differ after rejection. Label an older winner as context only. A failed
   build has no counters. Forward its compiler diagnostic separately.
4. **Require a testable idea.** Supply the graded event means and medians of
   task, core, vector, scalar and MTE activity. Ask the agent to cite the CSV
   marker, shape and exact metric in the proposal and implementation response,
   name one change and predict what would disprove it. Verify the citations
   against the saved CSV and record both input digests. Preserve the full
   digest alongside the short `PMU-` label. A marker alone proves little.
5. **Compare like with like.** For nearly flat scalar time across sizes, test
   fewer queue operations or fewer tiles. Enumerate aligned slices, verify
   complete coverage and budget all live buffers. High MTE2 activity alone
   cannot prove a memory stall. Pipeline activities can overlap. A task may
   improve while the ACL event or official score regresses. Retain all three.

## When the kernel improves but the caller still waits

Start a [new operator comparison](../../../../examples/aclnn-quickstart/README.md)
from its real dispatch site. Use an uninstrumented host timer through result
readiness. Compare the same transfer boundary in both paths. Separately align
API, task and synchronization on a single timeline. Event markers and host
scheduling gaps can move even for identical kernel durations.

In the [follow-up study](../../../../examples/add-example-310p3/host-sync/report.md)
all 16 short-case task comparisons improved after tiling. Four independent
five-size event comparisons split 2/4, with means 54.416 → 54.614 µs.
Keeping the winning kernel fixed and changing only the stream policy reduced
resident caller time by 51.35% and 50.10%. A repeatable executor with bounded
polling on an ordinary stream reduced it by about 61% versus the original
per-call preparation. The [evidence](../../../experiments/exp-20261218-add-example-host-sync.yaml)
keeps the weaker transfer results, CPU pinning miss and timing definitions.

Require supported repeatability and stable tensors, addresses, attributes and
context. Never share a pending plan. Rebuild on change. Limit polling, check
the final sync even after a complete query and count CPU cost. Revert to the
ordinary synchronized caller if correctness or resource limits fail. Never
carry the fixture's workspace size, polling bound, shapes or speedups into
the next operator as defaults.

## What changed the AddExample decision

Use the [case record](../../../experiments/exp-20261217-add-example-310p3.yaml)
to test a hypothesis. Recheck the assumptions for each chip and operator.

| Observed outcome | Action on the next attempt |
| --- | --- |
| The single-block trial failed to link due to duplicate definitions of `IS_FP32<float>`. | Check header linkage across translation units. Charge the build attempt once and retain the last valid measurement. No timing or counters exist for this trial. |
| At 4096 elements, combining queues cut median task time from 8.229 to 6.042 µs. The paired ACL event mean rose from 48.492 to 52.111 µs. The conservative score gain was −2.1581. | Reject the combined queues. Keep separate queues and the original core count to isolate the loop change. Never substitute a profiled task duration for the scored API interval. |
| Short blocks showed nearly constant scalar overhead. The selected host tiling reduced loop iterations from 16 to 2 with 8 cores and double buffering. At 4096 elements scalar time fell from 6.674 to 1.3025 µs in the last captures. | Try fewer iterations only for an aligned split. Prove the host tiling library was loaded as well as the device kernel. Verify coverage, live buffer sizes and excluded inputs before extending the claim. |
| Explicit vector repeat counts and prefetching the next tile both lost to the selected parent. At 1048576 elements the unchanged path's task time rose from 11.771 to 11.914 µs despite 86.35% MTE2 activity on the selected version. | Do not infer a stall or a large-input win. Compare new proposals against the change, shape and failed prediction already recorded. Retry a similar idea only if the new test can distinguish the cause. |

For this FP32 patch, check `N % 8 == 0` first. Let `n = N / 8`. Set
`tileNum=1` only for `0 < n <= 8192` and `n % 16 == 0`. The two buffer
slots give two iterations, each moving a multiple of 32 bytes per tensor.
For a future boundary check, 65536 takes the short path, 65535 is uneven,
65528 has a misaligned per-core length and 65664 exceeds the per-core
limit. Check the original path for each excluded case and non-FP32 input.
These are proposed controls. Only the five listed FP32 sizes were measured.

## Decide and hand off

For quicker diagnosis, check the installed build on one known case before
paying for a full search. In the measured run the project runner then
profiled all five shapes in one process per successful evaluation. This
amortizes profiler startup while retaining independent warmups. Never batch
or shorten the frozen scoring protocol to make a run appear faster.

At this revision a trial that looks better may consume two more evaluations
to confirm parent and candidate. Count attempts, including build failures.
Reserve confirmation capacity before planning the search. If the controller
continues without that capacity, describe any new best as provisional.
Report the requested candidate count separately from `max_cycles`. In the
profiled example 10 slots paid for one baseline, five new attempts and four
retests. One attempt failed to link, leaving nine score reports. In a
different early run, ten baseline measurements produced zero new candidates.
Neither run delivered ten new implementations. If the user requests ten
new versions, clarify the budget conflict before launch. Never increase a
fixed limit silently. After each attempt show its kind, remaining slots,
best confirmed score and whether another comparison can be confirmed.
Record build and install counts separately. Restoring a winner can require
another install without another scored evaluation.

Report the approved comparison set and the descriptive means separately.
Here the selected candidate used parent repeats 2 and 3. Across all three
baseline and both selected reports the five-size mean fell from 53.648 to
47.119 µs (12.17%). The same baseline at 1024 elements ranged from 46.495
to 69.384 µs. Avoid attributing a small difference to profiling itself.
State the independent verdict (`pass`), final score (79.7458), target
(85, missed) and stop reason (`evaluation_cycle_budget`) separately.

Run the [revision-specific confirmation check](cannbot-workflow.md)
on the exact report ranges. Preserve failures, repeated scores, per-case
regressions, package restoration, the independent verdict and the target
gap. Check the restored package against the selected build. If the task
ends at a standalone operator decision, leave service and quality impact
unknown. Keep large logs, raw captures and host-specific transport outside Git.

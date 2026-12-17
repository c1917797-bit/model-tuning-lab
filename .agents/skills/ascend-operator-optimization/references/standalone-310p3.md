# Ascend310P3 standalone profiling with CannBot

Use this route for an existing Ascend C build and ACLNN runner when the
standalone controller does not deliver device counters to the coding agent.
Keep this knowledge transfer one-way. The device job used an external
project adapter and the unmodified official plugin. The maintainer scripts
below validate exported copies offline. They are not dependencies of the
device job and cannot change its selection or verdict.

The [measured example](../../../experiments/exp-20261217-add-example-310p3.yaml)
covers an FP32 AddExample fixture. Adapt the capture and parser together for
any different operator. Keep the [official workflow](cannbot-workflow.md)
responsible for scoring, recovery, selection and independent verification.

## Check the actual backend

At official `cann/cannbot` commit `ba2de6e5e30f4512d970974feb4aac7db410c878`,
inspect `campaign_foundation/staged.py` and the effective config in
`optimization/state.json`. The built-in profiler skips standalone calls.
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

Run the [revision-specific confirmation check](cannbot-workflow.md)
on the exact report ranges. Preserve failures, repeated scores, per-case
regressions, package restoration, the independent verdict and the target
gap. Check the restored package against the selected build. If the task
ends at a standalone operator decision, leave service and quality impact
unknown. Keep large logs, raw captures and host-specific transport outside Git.

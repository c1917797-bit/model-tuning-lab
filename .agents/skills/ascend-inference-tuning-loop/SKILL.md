---
name: ascend-inference-tuning-loop
description: Use for Ascend inference tuning, including lossless speedups, bottleneck selection, performance budgets, paired trials, rollback and decisions on failed routes.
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

## 选路与接续

先读取[当期整模目标](../../INFERENCE_GOAL.md)，按有效期自动继承两档工作负载、性能和精度指标。
按[现行协议](../../INFERENCE_GOAL.md#共同协议)执行。两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥10%、64K ≥15%。每档 LongBench v2 全量 503 题与达长子集分别比较答对数。A 为原生答对数，B 为插件答对数。两组均要求 A > 0，精度相对损失 (A−B)/A < 1%，按整数 100*(A−B) < A 判定。同时报告 B ≥ A 是否成立，争取逐题零回退。两档共用一个独立 monkeypatch wheel，全部通过后交付一份含两组完整命令的 HTML 报告。仅复用同制品、同配置、同输入和同口径的完整证据，MTP1 历史成绩单列。保留原数值与状态门槛，分列逐 token 差异、逐题回退、实际缓存和各秩算法命中。有回退时对齐原生 A/A 与 A/B 的同题记录，区分原生波动和插件影响。不得从相对损失中扣除自波动。
如当期目标与历史案例不同，验收取当期目标，案例保留原始口径。

精度退步时先保留失败证据，冻结原生基线和评测输入。按[插件精度回退排查](../ascend-benchmark-evidence/SKILL.md#插件精度回退排查)定位首个计算差异。一次仅改变一个相关的插件步骤，对照原生重算。修复后复测原失败整批，再按原协议检查全量、达长子集和实际接管。不得靠识别评测集、针对题号或长度关闭优化来通过测试。

先读[任务台账](../../TASKS.md)和[交接](../../HANDOFF.md)。新增目标只追加或更新相关行。
逐项检查可并行的离线工作、等待资源的作业、暂停原因及恢复条件。插问后继续原任务，
按真实调度记录区分已排队、运行中、退出和验收。每次阶段交接同步更新台账，
保留已暂停和已结束项目的证据。运行 `python3 -B scripts/check-task-ledger.py` 检查遗漏。

1. **先确认任务。** 用户要无损加速时，以实际部署的原生基线和指定整模指标选路。
   保留已启用的通用优化。指定论文复现另按[论文协议](../paper-to-ascend/SKILL.md)
   对照原文，两种结论分列。旧论文、历史卡号和旧窗口不自动成为当前任务。
2. **核实执行版本。** 换机、换分支或继续旧工作时，按[接续检查](references/architecture-and-bottleneck-selection.md#跨工作区接续)
   核对实际载入的规则和最新同版本结果。先处理能改变决策的差异。
3. **先算再改。** 按[收益预算与退出条件](references/architecture-and-bottleneck-selection.md#收益预算与退出条件)
   选出可检验的下一项。记录生产基线、目标、可影响的关键路径、净收益上限、
   失败即停止的条件和独立备选。缺计时只做能区分原因的诊断。
4. **分别给出结论。** 按[无损与性能分开判定](../ascend-benchmark-evidence/SKILL.md#无损与性能分开判定)
   核验确定性、数值与状态、整模配对及任务质量，按本实验约定的先后顺序执行。
   每轮把下一步和重开条件写回同一实验记录。

## Four-question execution contract

Before a new launch, after a terminal event, at an authorized periodic resource
audit, and before upgrading any result, read and apply the relevant rules below. Practice source: the user's Oct9
request to make utilization, validity, attribution and smoke-first execution
durable rather than dependent on chat memory.

- Effective card use: [portfolio admission](references/portfolio-preparation-and-serial-admission.md),
  especially CURRENT/NEXT/BACKUP; count executable successors and useful
  evidence, not source deliveries or artificial occupancy.
- Valid success: [the validation DAG and matched controls](references/paper-validation-dag-and-matched-controls.md);
  no stage may borrow a later stage's PASS or another algorithm's evidence.
- Failure and route selection: [causal recovery](references/failure-root-cause-and-next-action.md);
  preserve first fault, classify with confidence, and choose a bounded repair,
  diagnostic, measured-configuration closure or advance within the fixed clock.
- Early feedback: the smoke-first section of causal recovery; preregister
  production-relevant smoke before full gates, without weakening final coverage.

Each stage decision must leave its successor entry, evidence prerequisites,
owner, remaining budget and missing gates in the active workstream. Skill
validation or a policy update is not an algorithm acceptance result.

## Long-running matched A/B campaigns

For a campaign that runs for hours or days on an exclusive lease, apply
[long-running matched A/B campaign operations](references/long-running-matched-ab-campaign.md):
preregister the measured-throughput metric and three alternating-order pairs,
prove per-arm smoke and frozen evaluator input hashes, dispatch a detached relay
with explicit stage-exit polling, and prove port/PID/NPU cleanup after each arm.

## Experiment Contract

For mechanism comprehension, hardware mapping, numerical diagnosis or a new
paper adaptation, use the scoped [AI Infra / Ascend knowledge base](../../../docs/knowledge-base/ascend-infra/INDEX.md).
Read only the module needed for the decision. Produce the actual model/path,
mathematical invariants, adaptable seams, competing failure hypotheses and a
discriminating experiment before changing the candidate. Distinguish source
facts, derivations, measured cases and pending hypotheses; knowledge-base tests
are not NPU or model acceptance. Promote reusable evidence-backed cases at
coherent stages, not every polling tick.

Before ranking or resuming optimizations, apply
[architecture and bottleneck selection](references/architecture-and-bottleneck-selection.md).
Bind the installed hybrid-model stages and actual hardware execution costs;
official code, publication year and previous adaptation effort do not establish
local end-to-end opportunity. Keep unresolved opportunities as bounded diagnostics.

Use one ID such as `exp-YYYYMMDD-short-name`, one `work/*` branch, and one
`.agents/experiments/<id>.yaml` record. Declare before implementation:

- objective and bottleneck hypothesis;
- model, workload, hardware, framework, and source identities;
- one primary variable to change;
- correctness guardrails;
- acceptance, regression, abort, and resource thresholds;
- benchmark commands, repetitions, and artifact destinations;
- rollback and cleanup commands.

## Agent-assisted implementation and validation cost

For a new or proved defective Ascend kernel, prefer a compatible native
implementation or the maintained CANNBot workflow; verify actual tool and
target support. For an already-qualified kernel, fix the demonstrated
production binding or report defect without rewriting its math. Apply
[agent-assisted kernel porting](references/agent-assisted-kernel-porting.md)
to choose the tool, supply a complete operator contract, reuse unaffected
evidence and move directly to the next real consumer. Tool installation,
source delivery and a successful component test are separate from model
qualification. Keep host-only source/RAW inside the authorized boundary.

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
Before selecting a successor after any failure, apply
[root-cause classification and next-action recovery](references/failure-root-cause-and-next-action.md).
A proved adaptation defect requires repair and regression, not paper rejection;
unknown causes require discriminating evidence and remain inconclusive.

When the user permits combined techniques, apply the performance target to the
final combination, not automatically to every component. Retain a correctly
verified, repeatable sub-target gain as a component candidate; historical
single-technique promotion thresholds still describe their old experiments.
Preregister a new combination ticket and matched production baseline/A/B/A+B measurements.
Do not sum speedup percentages. Audit cache ownership, graph keys, lifetime,
allocation and numerical interactions before combining hooks; revalidate the
combined implementation and final task quality, even when A and B passed alone.
No component or combination is accepted without its actual required evidence.

## Ready-before-resource execution rule

Maintainer instruction2026-10-06: prepare the next algorithm migration while
resources are unavailable or the current experiment runs; dispatch a complete
source-reviewed validation matrix promptly after admission, not a placeholder
load. This rule does not guarantee the first real-device attempt will pass.

- Keep a ranked ready queue. Each packet names the algorithm-specific seam,
  immutable dependencies, independent oracle, full numerical/slot/graph matrix,
  matched E2E and task gates, exact commands, new output roots and failure policy.
- Complete all safe device-independent checks first: syntax/import, software
  contracts, no-device compile, defined export/dlopen/schema/Meta, actual receipt
  format compatibility, CLI argument paths and source pins. Do not discover a
  known missing schema field, smoke-only plan admission or batch restriction
  for the first time after reserving scarce cards. Unrun prerequisites remain
  explicitly pending, never fabricated to mark a packet ready.
- Test real CLI/aggregate entry points and the fresh-clone transitive source
  closure, not only helper mocks.
  Use the exact delivered interpreter flags (including -I when specified) in
  fresh-process default-OFF and negative-admission tests. A helper imported
  after the test runner changes sys.path cannot prove standalone CLI imports.
  Before device reservation, execute the real source/admission path in a
  same-image no-device container with exact read-only transitive source and
  immutable-evidence mounts. Host imports alone do not prove container path
  visibility; validate destination coverage and reject writable overlap.
  Old failed/software snapshots are historical
  evidence, not current source manifests; retain them without rewriting pins.
  Distinguish static prerequisites from genuine hardware-dependent imports.
  In this pinned stack a full runner import may query HAL/Triton architecture:
  do not fabricate CPU architecture stubs or call that a paper no-go. Move only
  that evidenced dependency into the first admitted real-device source/ABI
  stage before model allocation, preserving all static/source checks.
  Check required plugin names in their actual platform/general entrypoint groups,
  not one invented group. Reuse SHA-verified valid child results when a parent
  predicate fails; correct only that predicate without relabelling the old exit.
- Before scarce-card reservation, check the actual cross-stage handoffs:
  numerical producer -> model launcher -> paired comparator. A new report
  schema or host absolute Ref needs an explicit consumer and inspected mounts,
  not fabricated legacy PASS. Bind and interpret actual Python/NPU ownership
  separately from a prelaunch waiting PID or tiny canary. Helper-test PASS may
  coexist with a proven model-entrypoint gap; retain that gap as preparation
  pending rather than an algorithm failure or end-to-end readiness.
- Check actual engine/cgroup CPU capacity before create; threads are not CPU
  quota. Admit concurrent jobs against ONE summed RAM/CPU/workspace budget plus
  the unchanged reserve. Separate per-job checks cannot admit their combination.
  Prove no-device CPU fitting avoids device-backend autoload using the supported
  pinned-stack mechanism; an import canary is not actual fitting or NPU evidence.
- MAIN alone admits and launches device jobs. Prove fresh physical mapping,
  actual process/HBM usage, aggregate host-RAM/disk/cgroup limits and source
  identities. Device declarations do not prove occupation; idle accelerators
  do not authorize lowering resource gates or reclaiming protected workloads.
- Respect the latest explicit concurrency authority recorded in the active
  window, not an older serial-only template. MAIN serializes admission and owns
  physical-device leases; that does not require all independent correctness
  stages to execute serially. Disjoint concurrency requires explicit authority,
  compatible reviewed controllers, exact mappings and ONE summed resource
  budget. Preparers never self-admit devices. A frozen four-card matrix is one
  lease; TP4/model/profiling/formal paired timing remains exclusive. Overlapping
  timing is not comparable. An unknown exit or release keeps its lease reserved.
- Parallel agents prepare the next gates/adapters during a running job, with
  frozen live sources and distinct edit scopes. Observe terminal exit, retain
  evidence/release only owned resources, then dispatch the admitted successor
  without waiting for report prose. Preserve proven OFF/calibration artifacts
  when only a missing arm is needed; never repeat expensive valid work blindly.
  Check the actual agent status before replenishing work: a message-only call
  does not restart a completed or errored preparer. Use the execution-triggering
  follow-up, then verify it is running. If capacity prevents continuation, retain
  its existing files and transfer the missing narrow gate to an available owner;
  do not count queued messages or a source delivery as active preparation.
- Separate preparer completion from device dispatch: completing an independent
  preparation node submits artifacts for MAIN review and queueing, not permission
  to launch. Reassign its agent to another independent preparation node without
  waiting for card availability. A dependent repair or downstream gate waits for
  its actual predecessor evidence; MAIN alone dispatches a qualified ready node
  after fresh resource admission and verified release of overlapping leases.
- A real-device failure retains the first raw-before/exception/nullable-after
  and has a scoped implementation diagnosis. No unchanged deterministic retry,
  relaxed threshold, fake padded batch, dummy utilization or paper-wide no-go
  from source/CPU-only evidence. Report idle time with its concrete blocker.
- Review throughput of evidence, not card occupancy alone: track admission and
  terminal times, real per-card compute ownership, ready-queue gaps and the next
  bottleneck toward E2E acceptance. Update short goals against medium/long goals
  and the fixed per-paper/portfolio deadline after every stage.
- Balance correctness shards by estimated oracle/native-call, transfer and CPU
  costs, not just equal case counts. Pre-register complete coverage and each
  source-bound group before launch. A frozen live grouping is not silently
  reordered or restarted to hide tail waiting; use its measured progress to
  design the next packet. Separate lightweight no-device preflight budgets from
  model budgets, while preserving the full model's admission and reserve gates.

## Adaptive phase scheduling

Treat each paper as a dependency DAG, not a card reservation held until the
paper finishes. On a terminal/release event, replenish preparation work and
admit the next ready node without waiting for report prose. A failed node goes
to bounded device-free repair; it does not block another paper's ready node.

For open-ended speedups, first remove proposals that cannot contribute to the
objective. Prioritize a credible net gain and low risk to output parity. Among
equally promising source- and gate-qualified nodes, prefer the next acceptance
edge with the smallest remaining critical path; break ties by deadline slack,
waiting age and bounded phase duration. Pack compatible disjoint correctness
nodes against physical devices and summed RAM/CPU/disk limits plus the unchanged
reserve. Once a four-card comparison is ready, reserve its earliest safe start;
backfill only work whose full budget and cleanup cannot delay that reservation.
Do not duplicate a complete case merely to fill the fourth card.

Improve this policy during the active campaign, not by repeatedly restating it:
use measured stage durations, ready-to-start delay, handoff defects and useful
validation completions. Attribute idle gaps to preparation, admission, resource,
release, controller or unavailable evidence; change the responsible component.
Evaluate the next comparable cycle before claiming an improvement. Missing
continuous telemetry means utilization is unmeasured. Freeze live tickets;
scheduling/controller fixes create new versions and preserve failed evidence.
Keep the workstream's CURRENT/NEXT/BACKUP ledger current at stage transitions;
persist reusable skill changes at coherent milestones, not every polling tick.

Treat idle HBM as a versioned environment observation, not a permanent exact
snapshot or arbitrary lower bound. After a host restart, recheck health, compute
processes, device FD ownership, utilization and the justified memory ceiling;
repair a proved admission false-negative without relaxing numerical gates.
Bind operation continuity to the target, boot/session, source and command.
After an interrupted mutation, inspect actual bytes or owned process state
before resuming; a reused operation number is not proof of the previous run.

## Git and Artifact Rules

- Commit small configuration, code, summaries, commands, and checksums.
  When relocating a patch, rewrite only its file-header paths; never replace
  path prefixes across the patch body. Verify deployed bytes against the
  reviewed source before execution; a successful patch response is not a
  source-identity check. Distinguish transport success from nested action errors.
- Keep datasets, weights, checkpoints, traces, dumps, and large logs outside
  Git; reference immutable hashes and controlled locations.
- Push every stage to the current workstream branch.
- Merge the completed branch non-fast-forward so intermediate learning remains
  reachable from `main`.

## Verification

- The experiment record advances monotonically through named stages.
- Every result points to the exact code and environment commits.
- All outcomes include a reason and next-loop recommendation.
- Failed active changes are recovered before integration.
- Local branch equals its upstream after every stage checkpoint.
- After changing code mounted into a reusable container, prove the imported
  module realpath and source identity in every relevant process. Restarting a
  container is insufficient when startup copies into a persistent directory:
  use a fresh container or a non-nesting replacement such as `cp -aT`, then
  re-record module paths and hashes before spending an NPU validation run.

For a multi-paper queue with parallel preparers, apply
[portfolio preparation and serialized admission](references/portfolio-preparation-and-serial-admission.md).
It distinguishes executable readiness from source screens and prevents a
single active paper from consuming every preparation slot.

Before scheduling a prepared paper or comparing its speedup, apply
[the paper validation DAG and matched dense controls](references/paper-validation-dag-and-matched-controls.md).
It defines actual predecessor/consumer edges, data-dependent capture branches,
the only-paper-delta OFF/ON contract, and scoped failure/recovery paths.
An authored packet, canary or software PASS does not satisfy later gates.

For packed recurrent-state ports, also apply the evidence-backed
[DAMP migration gates](references/damp-migration-gates.md): native tokenizer
and plugin registration, static versus device-dependent preflight, untouched
slot preservation, and prepack-versus-quantization failure attribution.

For deferred-state GDN failures or copy-only observation kernels, read
[KVBuffer numerical diagnostics](references/kvbuffer-numerical-diagnostics.md):
native ABI versus FP32 proxies, production anchors, failed-build retention,
actual receipt consumers, card attribution, and ordinary/HugeTLB memory ledgers.

For RSS observer first-identity/exit races or child reports that change during cleanup,
read [controller observation and quiescent results](references/controller-observation-and-quiescent-results.md).
Keep controller failure distinct from algorithm failure; freeze Refs after writers stop.
The same reference covers thread-list lifetime fences and short-lived admission
evidence. For relocated selector/oracle regression contracts, use the ranking
reference below before any new native admission; preserve original failures.

For almost-tied token support, mixed-dtype packed-view persistence, or an
unjustified CPU template, read [ranking and packed snapshots](references/ranking-and-packed-snapshots.md).
Keep the failed run intact; a diagnostic hypothesis is not a revised acceptance gate.

## Live E2E admission and evidence ladder

Use this section whenever a source bundle is repaired, an authorization window
is renewed, or a full-model Ascend run is started after a failed gate.

1. Bind the exact current authorization identity (batch ID, start/cutoff,
   resource scope) to the successor source, controller/worker gates, command
   records, and a fresh unique output root. Refresh every manifest/readset and
   inverse-edit ledger affected by the change. A valid hash/readset audit is
   necessary but does not prove that every nested runtime gate was updated.
2. Keep old batches immutable. Never reuse a prior output path or overwrite a
   terminal receipt. A retry gets a new source root and a new output root.
3. Reuse unchanged, hash-bound same-image software evidence and run focused
   controls for the changed source/ABI/entry boundary before device admission.
   If the actual model owner already includes its required CPU -> release ->
   canary chain, do not launch that CPU suite separately. Fix mismatches at
   their owning layer; preserve numerical assertions and historical checks.
   A changed kernel still needs its affected numerical/state/model coverage.
4. Keep source audit, same-image software preflight, physical-device admission,
   native model load, real HTTP/request smoke, numerical/state correctness,
   matched performance and task quality distinct. Follow the frozen stage
   order. Run a separate screening pair only when specified. Never select
   the best runs for the formal series. Apply the declared performance gate
   before launching deferred task evaluation. Final production acceptance
   requires all applicable gates, including the prescribed task evidence.
5. For Ascend proof, combine a fresh npu-smi snapshot with the exact container
   device mappings, container/process state, and per-rank receipts. A software
   report with Devices=[] is explicitly device-free and is not NPU evidence.
   Host-side NPU telemetry or container existence alone is not enough.
6. Interpret model-load receipts narrowly. A receipt that identifies the
   unmodified native MTP class, says BOLE=false, and forward_modified=false
   proves that the native loader ran; it does not prove the paper adaptation
   is active, numerically correct, or accepted. Require the registered
   algorithm-specific consumer and real request/numerical gates.
7. Before retrying a long operation after a control-plane timeout, poll the
   original operation and inspect the exact host/container process and output
   milestones. A retryable AWMCP transport timeout is not proof the remote
   process failed. Never launch a duplicate while the original owned server,
   worker, or cleanup is still active.
8. If a client fails on an ancillary command or admission utility, preserve its
   terminal receipt and stderr, identify which process issued the command, and
   classify the failure at that boundary. Do not call it a model numerical
   failure without a model response; do not call it a successful smoke without
   the actual HTTP result.

Verification for this ladder: record the source/output refs and hashes, exact
authorization batch, target peer, container image digest, CANN/framework
versions, physical device mapping, per-rank receipts, client terminal result,
and cleanup receipt. Keep model readiness, algorithm qualification, task
quality, and performance as separate fields; leave each unobserved gate
pending rather than inferring it from a neighbouring pass.


## BOLE/GDN: saved-input recovery and bounded service qualification

For continuous GDN replacement, a faster recurrence with slower service, or
conflicting client and worker results, use
[recurrent takeover and replay](references/recurrent-takeover-and-replay.md).
Identify the exact candidate and measured scope before counting completed pairs.

For precision-boundary diagnosis, saved-consumer recovery, hook installation
order, dynamic backend provenance, or short-service evidence, read
[saved-input diagnosis and bounded BOLE qualification](references/bole-saved-input-and-service-qualification.md).
It retains the earlier failed entry and the later component/service successes
with their different source identities. Neither history nor a short-request
PASS replaces the missing production-control, long-output, task and formal
performance gates. Use the latest explicit task contract for new experiments.
For source-to-guest readset gaps, frozen-byte provenance, metadata-only reader
recovery, exact ELF bindings and controller transfer, apply that reference's
October21 closure and evidence-boundary rules before any new admission.
For copied renderer/module-cache defects, prepared-versus-bound identities,
current-clock seams and replay-versus-generation authorization, read that
reference's reachable-entry section before calling the next packet ready.


For captured-production versus standalone numerical discrepancies, follow
[actual library and runtime consumer attribution](references/production-library-dispatch-attribution.md).
Keep diagnostic completion, wrapper qualification and model acceptance distinct;
revalidate the real runtime identity predicate when artifact Refs change.


## BOLE f65 registered wrapper one-frame closure, 2026-11-04

For rebuilt libraries, close complete registered Ref identity and genuine new proof, self-file pin, transitive imports/mounts, all owner-required inputs and fresh mutable roots. Keep predecessor file/CID/PID/start and numerical/ACK schemas consistent. Apply the detailed runtime attribution reference. One-frame success does not qualify matrix, state, model, performance or task accuracy.

- Device-scope changes require agreement between owner mapping, REQUEST, execution guard, observer and emitted report. Saved source TP ranks differ from physical execution cards. Preserve a mislabelled original result; require a narrowly provenance-bound registered consumer correction before model promotion, without repeating numerical work for a label.
- Native materialization preview and execution need distinct immutable report paths. Check all anti-overwrite destinations before generating a source tree. If only final report publication fails, preserve exit1 and verify exact file set/FullRefs/no-writers for separate source-completeness recovery; this never creates SOURCE_BOUND or test PASS.

## vLLM-Ascend 0.30 GDN fused-path binding closure, 2026-12-09

On the Qwen3.8-27B TP4 candidate, installing a BOLE wrapper for all 48
`linear_attention` layers did not by itself prove all-layer takeover. The
Ascend 0.30 runtime can select the fused GDN/MTP decode custom op for layers
after layer 0; that path bypasses the Python `_forward_core` hook. A run may
therefore show layer-0 recurrent evidence while layers 1--47 only emit
installation/geometry records. Treat this as a binding defect, not as a
negative BOLE result and not as all-layer qualification.

The correctness-first interim is to disable `enable_fused_gdn_decode` only in
the active candidate transaction, leave native MTP1 untouched, and require
per-layer, per-rank recurrent receipts plus the existing BF16/FP32/FP64 and
long-range gates before performance comparison. This can regress throughput;
its purpose is to expose the true continuous path. A fused-op adapter with
identical gate/state evidence is required before re-enabling fusion. Candidate
direct C32 measurements without a matching qualification artifact remain
`REAL_UNQUALIFIED` and cannot be used as a formal BOLE win.

For repeated preparation that is not reaching a real model consumer, read [evidence reuse and concrete next execution](../chicaihong01-host-maintenance/references/20261124-paper-to-card-recovery.md). It covers the verified BOLE state16 and DeltaLog CPU004 boundaries; no historical success grants a current owner or model PASS.
### vLLM-Ascend 0.30 C32 diagnostic and fused-GDN routing guard

When a candidate has no current C32 qualification packet, do not pass an old
qualification file merely to make the client run. The C32 client now has an
explicit `intent=diagnostic` mode for an NPU diagnostic receipt; it is
`diagnostic_only` and must not be used for formal matched rounds or a
performance claim. `intent=admission` remains native-AR-only, while
`intent=matched` still requires a qualification packet whose input, runtime
identity, model revision and NPU list match exactly.

On Qwen3.8-27B with vLLM-Ascend 0.30, the released fused GDN/MTP decode path
can bypass Python `_forward_core` on layers after layer 0. Installing BOLE
objects on all 48 layers therefore does not prove all-layer takeover. Until
each layer has a fused-op adapter and independent numerical/state evidence,
disable `enable_fused_gdn_decode` only for the layer(s) with live BOLE
evidence (currently layer 0); leave layers 1--47 on the native fused path.
Disabling fused GDN globally is a slow-path diagnostic, not a valid speed
experiment. Preserve its receipt separately and label it unqualified.

### TP4 retry/evidence-directory invariant

The retry supervisor must allocate a fresh, unique rank/evidence directory
for every attempt. Runtime rank ledgers are opened exclusively, so reusing a
previous `*-ranks` directory turns a scheduler retry into a false binding
failure (`File exists`) before MAIN reaches the TP4 reservation decision.
Use a nanosecond/timestamp suffix (or an equivalent monotonic run id), and
record a `mkdir_failed` event before backing off. Never remove an old
evidence directory merely to make a retry pass; preserve it for audit and
allocate a new path instead.

For a protected TP4 window, a retry controller must remain alive for the full
lease rather than stop after a fixed attempt count. An external TP4 owner may
legitimately occupy the cards for hours; repeated `not_ready` admissions are
controller backoff, not evidence that the candidate failed. Keep the retry
budget lease-bounded, record the owner-priority receipt, and restart only from
the watcher that proves the external owner and `VLLMWorker_TP` processes have
quiesced. If a controller exits after its attempt budget, retain that receipt
as a scheduling failure and repair the controller before claiming an algorithm
result. Do not start a duplicate loop while the original supervisor or its
child admission process is still alive.

### CANNBot RSI donor boundary

The target already contains a CANNBot-generated N4/B32 head-input UB pair at
`cannbot-rsi-N4-B32-UB-direct-pair.physical-4.pKIPzzOs`. Its independent
NPU receipt reports the original numeric gates passing and a paired candidate
device-time ratio of about `0.986`, but it is explicitly
`actual_model=false` and `formal_performance=false`. The shipped operator
uses a four-node Twig4 ABI and cannot be substituted for the current
three-node v1.8 BOLE operator. Treat it as a kernel-generation donor only:
adapt the ABI (including state-bank stride/alignment and any device verdict
buffer), then rebind the real Qwen3.8 operands and repeat the unchanged
BF16/FP32/FP64 and long-range gates on the target model before timing.

The current 3-node donor inventory is frozen in
`v030-device-reference-batch-20261209/DEVICE_KERNEL_GAP.json`. The available
three-node F65 condition/terminal sources are gate or candidate-condition
kernels, not an independent FP64 recurrence, while the existing BOLE v6
verify/commit operator is only the tree transaction. Do not relabel any of
these donors as the missing device reference; generate or bind a current
three-node FP64/equivalence kernel first, compare frozen inputs to the
row-wise oracle, and only then measure or activate it.

### Batched FP64 reference preparation boundary

The v1.8 candidate's dominant verified-path cost is the independent FP64
reference: `guarded_candidate.compute_read_only` invokes the pinned oracle once
per request and then copies the planes to CPU. A preparation-only batched
implementation now exists at
`v030-device-reference-batch-20261209/device_reference_batch.py`. On synthetic
BS32/Qwen3.8 geometry it is elementwise exact (`max_abs=0`) against the
row-wise oracle and measured 1.153x faster in one CPU run (0.5923 s ->
0.5139 s); this is still not a model or NPU performance result. The evidence
is pinned in `EQUIVALENCE_CPU.json` with source SHA
`ec33c7d245ee0573f0e77b24e94f3c85cf4408a90650d1c500bf72c4741b5649`.
Its device twin is explicitly unbound: first run the frozen-input CPU
equivalence, then compare NPU FP64 timing on one MAIN card, and retain the
row-wise CPU oracle as the independent judge. Do not bind it or relax any gate
merely because it is batched.

The stronger v2 preflight is `EQUIVALENCE_CPU_ROW.json`, produced by
`npu_reference_probe.py --cpu-only`. It loads the pinned row-wise component
oracle (`ec747748c419b7670ff80ff972b43ed3cceb538cd02e97c79590e8b38750d21e`)
and the batched implementation (`ec33c7d245ee0573f0e77b24e94f3c85cf4408a90650d1c500bf72c4741b5649`)
on the same deterministic BS32, three-node inputs; the current result is
`PASS_CPU_ROW_BATCH_EQUIVALENCE` with `cpu_batch_vs_rowwise_max_abs=0`. Only
after a MAIN-owned one-card run reports `PASS_DEVICE_EQUIVALENCE`, with both
device-vs-batch and device-vs-rowwise maxima equal to zero, may an adapter be
considered. That report remains a component equivalence/timing artifact
(`actual_model=false`, `formal_performance=false`), not model qualification.

For the next guarded-candidate iteration, retain the device tensors through the
batched reference call and defer `detach().cpu()` of the candidate node/state
planes until the row-wise fallback is selected. This removes an unconditional
host round-trip while preserving the original CPU FP64 judge and all seven
gates. The change is recorded immutably as
`v030-device-reference-batch-20261209/BATCH_ADAPTER_PATCH_V3.json` (candidate
SHA `15c92b9989d2cec15c7b0e66b2f39db310032a7414a18de45bade95a5eb4e11a`). It is
still `GATED_NOT_ACTIVE`: only a MAIN-owned
`PASS_DEVICE_EQUIVALENCE` proof with both device-vs-batch and
device-vs-rowwise maxima exactly zero may set the batch-proof environment
variable. A component proof is never a model or performance qualification.

The following V4 optimization is also gated and immutable in
`BATCH_ADAPTER_PATCH_V4.json` (candidate SHA
`052fabe6a6021da7b485b3c93a2c7eff80acd4d14b2e26b1ff0ad579e8498c6c`). After the
same proof, evaluate the four unchanged FP64 candidate predicates on the device
and return only the boolean mask plus the output/state planes consumed by the
existing stock proof. Do not copy the full reference tuple merely to recompute
the gate on CPU. The device predicate must remain algebraically identical
(double cast, `ATOL=RTOL=3e-5`, finite check, flatten-and-all); the row-wise CPU
oracle remains the authority and is still the fallback whenever the proof is
absent or any source hash differs. CPU predicate equivalence was checked on
normal and non-finite inputs, but this is not yet a device or model result.

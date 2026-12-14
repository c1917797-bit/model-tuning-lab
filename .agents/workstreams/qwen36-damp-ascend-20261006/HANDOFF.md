# 无损整模调优 · 2026-12-14

[Qwen3.8 协议和分版本结果](YYP_REPLAY_20261213.md)沿用原生 MTP1、固定成功输出量
和原数值判据。以下是两次原生诊断的选路依据，均未测得新方案加速。

| 诊断 | 墙钟秒 | 满 32 路纯解码秒 | 混合阶段秒 | 尾部解码秒 | 仅满批纯解码耗时归零的整模增幅 |
|---|---:|---:|---:|---:|---:|
| 12 月 7 日 | 16384 / 126.99364096 | 10.61508 | 94.63790 | 16.25406 | 8.97% |
| 12 月 8 日 | 128.26807533 | 10.42685 | 94.36312 | 15.88349 | 8.85% |

来源为受控记录 `BOLE-整模瓶颈-20261207-1424Z.json` 和
`current-vMRLhR2e-native-eligible-decode-time.RQkPEvhx/NATIVE_BUDGET.json`
（后者 SHA-256 `8f7317986128471359ca0b526faf628ee40b1cdd11816d472c63f90ba0b3e886`）。
其余阶段不变时，第二次达到 +15% 需省 16.73 秒。即使覆盖全部纯解码和尾部，
仍需净省该区间的 63.59%。各阶段仅列相关子集，不能用其和代替实测墙钟。
混合阶段的 94.36 秒包含必要计算，待测可消除的部分。先对照原生重复运行，
定位等待、同步与重复搬运，选一个能改变净耗时的因素做最小实验。
若只改满批纯解码，保留为可组合组件，停止作为单独达标方案投入。

## 历史交接

以下窗口、任务和验收约定仅适用于各自历史实验。

## DAG / matched-control checkpoint — 2026-10-08

Read the tuning-loop reference paper-validation-dag-and-matched-controls.md
first for the user's parallel-preparation/serial-NPU workflow and exact OFF/ON
comparison contract. Earlier snapshots below remain history, not current
readiness authority. This checkpoint publishes knowledge, not candidate code.

Three independent preparation chains remain SparsePrefix, SparQ and SKVQ;
none is yet admitted as a complete device-ready successor. MAIN has no live
NPU/model job at this checkpoint. SP11 full186/same-image186+7CLIs passed and
all four physical4-7 arithmetic canaries passed, but MAIN13fb failed before
model execution with HYPIC actual runner not installed. Preserve its FAILED
original, stopped-owned CID and all proved software/canary evidence. SP12 is a
new source-supported dependency/worker-context repair, with full software and
device gates still pending; source delivery is not PASS.

SparQ observer MAIN1401 actually passed full174 and three real CLI checks.
The preceding MAIN13e7 same-image arithmetic aggregate failed before any NPU
create; at least one condition failed, not necessarily all four toy cases.
Next is the source-reviewed CPU-only single-run raw-case observer, then causal
repair if justified; full128/20480 NPU, model, E2E and tasks remain unrun.
SKVQ still lacks complete legal teacher/capture inputs and official artifacts.

MAIN140d copied only system_utils.py from the stopped-owned SP11 image660;
10294B/SHA26127b114d896f776da2d5ba90eac5a023704150f07b1703eb66252bedf7eaa6.
It did not start a container/model/NPU and is only installed-source evidence.
The active original operation envelopes remain outside Git under
/cache/cch/qwen36-paper-preparation-20261007; no new E2E or task score exists.

Continue source review and complete actual prerequisites while preparers work
in independent private scopes. When a real successor is ready, fresh-check
resources and admit it without waiting for reports. Physical4-7 only;0-3
protected; HugeTLB32GiB authoritySPENT. Keep fixed cutoffs portfolio1791544651,
SparsePrefix1791529740/SparQ1791486000; do not reopen closed DAMP/KIVI/H8 scopes.
Canonical work branch remains work/qwen36-damp-ascend-20261006, base6d83e14.
Knowledge-only stage excludes unvalidated/unrelated dirty runtime sources.
Validate MST and focused diff, then normal push and independent remote check.

## Latest thread-enumeration / regression learning checkpoint — 2026-10-08

Read THREAD_ENUMERATION_AND_REGRESSION_LEARNING_20261008.md and its structured
Ref JSON first. Earlier sections below are preserved history, not current
readiness authority. User-requested experience ingestion is knowledge-only;
current canonical ANN implementation remains unvalidated/uncommitted.

Actual1387 full167/source219 and138f same-image Devices[]167+7CLIs passed;
1393 independent CPU consumer passed. Actual1397 completed1/44.260s after all4
physical4–7 arithmetic canaries, before model startup: thread.first-stat
PID3121095/TID3121130/errno2. Parent-after fences were not retained, so genuine
thread exit versus parent exit remains unproven. Sampled124MiB is not a peak
bound.1399 independently consumed failure/cleanup; exact owned CID42830e...
is stopped-retained and all owned host children reaped. Preserve1397 FAILED.

ANN canonical source41/OWN31 passed compile/identity but13a7 full170 FAILED:
11failures+3errors. Map each legacy-source/protocol regression to the current
matrix/consumer and verify invariants; do not skip checks or lower thresholds.
MAIN harness default-OFF expectation1 was incorrect; SparQ disabled exit0 is
valid. Full ANN NPU128/20480, model/E2E/tasks remain absent.

Next: MAIN fully review frozen SparsePrefix v10 thread-enumeration delta,
execute real12/full179 then exact same-image prerequisites before any fresh
TP4 admission. No unchanged v9 rerun. Independently repair ANN current-source
regressions/consumer before native admission; SKVQ capture/calibration/packed
service remain pending. Preparer authored packets are not executable PASS.
No new accepted non-HYPIC technique, throughput or task-accuracy result.

Use physical4–7 only, protect0–3, HugeTLB32GiB authoritySPENT; retain fixed
portfolio1791544651/SparsePrefix1791529740/SparQ1791486000 cutoffs.
HEAD before this checkpoint a92ede5e..., already pushed and independently
remote-confirmed. New commit must stage only declared knowledge paths;
preserve unrelated/unvalidated changes and verify normal work-branch push.

## Current executable-readiness learning checkpoint — 2026-10-08

Latest user request: ingest verified successes/failures into maintainer skills
and normally push the current work branch. Read
EXECUTABLE_READINESS_LEARNING_20261008.md and its structured Ref/coverage JSON.
This is incremental knowledge/checkpoint work, not an accepted paper result.

MAIN134d is actually failed/stopped, not live. Four canaries preceded a RSS
observer error; original rejected PID/syscall is unavailable. Actual cleanup
and1352 independently prove exact CIDcdcb5013... stopped-retained/all owned
host children reaped; original operation registry not_found is preserved.
Source/math/thresholds and old failed outputs remain immutable.
MAIN136f completed0:14 real-process core tests; MAIN1373 completed0:25 ANN
private software/source43/default-OFF checks. Neither ran NPU tensors/models.
Do not promote them to the complete v9 host167, same-image or full-native gates.

Three rolling preparers delivered/refine distinct private packets:
v9 owned-tree TP4 controller; ANNv2 official selector plus long-context service;
SKVQ loader/capture/controller then actual-author calibration gap.
All remain default-OFF pending MAIN aggregate/source review and real admission.
v9 full167/same-image/TP4-all48/conv/six-family lifecycle, ANN canonical/native
128/20480/all16FA/full-model, paired1024 performance and final2048 tasks remain
pending. There is no new accepted non-HYPIC performance/task method.
The last independent4–7 observations were idle; this does not prove fresh
resources for the next load. Idle time is a preparation/control gap, not
established outside occupation. No dummy utilization.

Use physical4–7 only; do not interfere0–3.32GiB HugeTLB authority remainsSPENT.
PortfolioOct9 11:17:31Z, SparsePrefix lineageOct9 07:09Z and SparQ conservative
Oct8 19:00Z cap are not reset; closed DAMP/KIVI/H8 scopes stay closed.
Canonical root/branch remain /opt/host/vnf/austinov/model-tuning-lab,
work/qwen36-damp-ascend-20261006. Git basef815419f..., upstream40 ahead before
this checkpoint; unknown untracked files must remain excluded/preserved.
Normal publication must be proved by actual push+remote ref; prior Git HTTPS
authentication blocker is not bypassed, and no main/force update is allowed.
Next goal action after the requested checkpoint: source-review/run the complete
v9 aggregate prerequisites, then one fresh-admitted TP4 successor; keep ANN
and SKVQ independent successors preparing, not all agents on one controller.
Older sections below are history, not live execution authority.

## Current SparQ011 failure / released devices — 2026-10-08 08:47Z

MAIN12a2 is TERMINAL FAILED, not running. Same-image Devices[] ABI and actual
physical6 canary passed; one b1-eager-mean0-t0 case completed160steps. The next
b1-eager-mean1-t0 failed atstep061 on strict same-query CPU32 support/channels.
Do NOT run the full128 matrix unchanged or call this a paper-wide no-go.
Actual terminal completed1/198717ms, primary actual matrix child exit1,
secondary errors empty. Whole128/20480, model/E2E/tasks are absent.
Read the retained native failure, not an invented external0–3 interference.

Original root:
`/cache/cch/qwen36-paper-preparation-20261007/sparse/MAIN-sparq-v6-011-native-20261008-001`.
RESULT SHA97f56172f9c8cc6e5e71b66aa80693a38d55bf71d9cb2e25b9d75f9e95c7c930;
gate REPORT SHA6f8aabee8426f2e8560e6dccc59b362d77768bd553906acffab841936f5d7546.
Failure checkpoint gate/failure-b1-eager-mean1-t0-061.pt (171491473B),
SHAb9e546d69e8e5a948d628698215dac8d94306731c0de9c9e386601d36d8e6875.
Original MAIN12A2 launch/terminal envelopes remain in that root.

MAIN12b1 fresh read-only release completed0/1364ms. Exact NPU CID
f39defe854f6391a0e745a85c3704ed992909eb480dff4eb3940e19e04b23038 and CPU CID
7a7dff809cb5766046833acee1633bc010a805cafeb62d5d0776ac6bde4bf48d are
stopped-retained/Pid0/noExec/OOMfalse; original host absent,4–7 no compute.
External0–3 PIDs580648–580651 remained active. Permission to continue numeric
work is not formal performance comparability. MemAvailable was94596748KiB.
No MAIN exec is live at this checkpoint. Reprove resources before next create.

Source manifestda8a7ab4... and original failures stay frozen. Saved raw omits
selected/channels/alpha/native logits before the failed combined assertion:
workspace.tensors does not include these locals. CPU raw diagnosis must recover
token IDs from unique exact BF16 K+V if possible and explicitly mark missing
channels/scores/precision settings. Do not infer HF32, graph defects, or soften
the numerical contract from missing fields. A newly supported fix/observation
precedes any new full NPU gate.

MAIN12bc completed0/1815ms, read-only copies from the exact stopped CPU CID:
six deployed GDN files and torch_npu/npu Python source, no runtime/import/NPU.
Root `/cache/cch/qwen36-paper-preparation-20261007/sparse/source-gdn-and-torchnpu-660-20261008-0854-002`,
manifest2287ff93333612616c3f552e9137693c4995ea27d206f82dac5a45009bf6c502.
Initial12bb failed a wrong owner-label expectation BEFORE output/copy; correct
actual receipt.OWNER=sparq-token-v6 was used in separate12bc. Retain both.
SparQ FULLv3 preparer now has actual state/metadata sources; lowbit preparer
is preparing the independent011 raw consumer; SparsePrefix preparer is fixing
its independent protected-boundary successor. All API-only, no remote CPU.
KIVI fixedOct8 08:29:54Z is EXPIRED: no restart/reset or more KIVI work.
PortfolioOct9 11:17:31Z unchanged. Hugepage32GiB remainsSPENT; preserve OVS.
No accepted new non-HYPIC throughput or final task result. Normal Git push
authentication remains blocked; do not claim pushed, bypass or force.



## Current protected-card correction / SparQ011 — 2026-10-08 08:27Z

Read PROTECTED_CARD_OBSERVER_CORRECTION_20261008.md first.
KIVI1271 is FAILED and STOPPED, not running: overstrict external0–3 population
equality, four partial cases only; whole176/independent consumers absent.
Actual1291/1297 proved own exact CID stopped/Pid0/noExec/noOOM, original host
absent and4–7 compute empty. Old registry not_found is not a fabricated terminal.
Preserve all raw data; no unchanged rerun. A new3600s KIVI attempt cannot fit
its fixed08:29:54Z cutoff. Do not reset it or label observer failure paper no-go.

Canonical SparQ host/independent consumer now retain external0–3 churn and
reject ownPID/CID crossing. Actual145 software:129b had2 old fixture failures;
corrected129f completed0/6391ms, full29 closure/default-OFF passed.
MAIN12a2 was RUNNING at that historical poll; the current section above records
its actual terminal failure/release. Whole128/20480 NPU matrix never completed.
Poll only exec-00000000000012a2, direct currentma; no second MAIN exec while live.
New output /cache/cch/qwen36-paper-preparation-20261007/sparse/MAIN-sparq-v6-011-native-20261008-001
contains original launch and real resource PLAN. Source frozen:
da8a7ab465412789d51ee44b1b460f5325e89509b3e700592dd0cfb97c044cfe.
host3cabf289... /consumer96746088... /test68d17b56...; mathematical/PA/oracle/
limits unchanged. Same660image Devices[] ABI then physical6->logical0,
guest8GiB/CPU1, MAIN256MiB/CPU0, reserve8GiB/CPU2,3, whole5400 incl90cleanup.
Numerical, complete authority, actual TP4/lifecycle, matched1024 and2048 tasks
are separate gates. No performance/task success claimed.

Three parallel API-only preparers continue owned eager lowbit, SparsePrefix
namespace-corrected TP4 and SparQ FULLv3 source/model consumers; no preparer
remote CPU/Docker/NPU/Git admission. v2/old manifests stay immutable.
32GiB authorization remains SPENT; OVS24GiB/pools unchanged.
PortfolioOct9 11:17:31Z unchanged. Git8576cf4 remains local-only before checkpoint;
authentication unchanged blocked, no repeated push/force/main mutation.

## Current actual KIVI full176 diagnostic — 2026-10-08 07:36Z

MAIN1271 is RUNNING, not full numerical/model/E2E/task PASS.
Poll only exec-0000000000001271 on current ma a6109/direct/tpc;
do not launch another MAIN exec or repeat this output while it is live.
Actual host started07:28:24.191747Z with the original3600s total including90s
cleanup; fixed KV08:29:54Z and portfolioOct9 11:17:31Z remain unchanged.
Actual reviewed12-source manifest9b2c5190fa7dad4f0ea0d06fc196bb113b42bd961aebb4d5bfc00a36d4663255;
host5a73b519b735b65d665c02e41417f18e6ec50c0c16bb61dc694954bec992a976.
Original16stdlib1269 and actual source-closure126b passed; not NPU readiness.
New output /cache/cch/qwen36-paper-preparation-20261007/lowbit/run-kivi-native176-host-001-main-20261008-01
contains ORIGINAL_MAIN_1271_LAUNCH.json and MAIN_LAUNCH_SOURCE.json.
Exact own CIDe28c08b4cdca9d30d4fedaf0a33ee10a071838151a1394fc73819087012a5173
maps physical5->guest0 only+control nodes, image660, nonprivileged/private,
guest8GiB/oneCPU1, MAIN.5GiB/CPU0, reserve8GiB/twoCPU2,3.
Actual precreate ordinaryMemAvailable119122141184B; no HugeTLB write.
Static arithmetic canary and8 new vector/scalar CPU byte checks passed.
First b2/FP16/B1/L1/eager case has160 steps/packing/reader/guard/parent/reuse
checks complete. This is ONE partial case, not original176/28160/239360 pass.
Full changed-NPUGraph/independent raw and host consumers are still pending.
After actual terminal, preserve whole operation/first raw/error and verify
exact stopped-retained/Pid0/noExec/noOOM release before admitting a successor.
If whole producer and CPU raw consumer succeeded, execute the separate
consume_host.py once with exact manifest/new INDEPENDENT output; no promotion
to serving/model/author-CUDA parity or matched performance/quality.

OVS PID27118/start11471/24GiB and NUMA pools439/485/486/474 were rechecked
read-only immediately before1271. The original32GiB authorization is SPENT;
no second release, service stop or permanent configuration change.
SparsePrefix1268 remains failed import namespace, not algorithm no-go.
Existing DeltaLog source_origins/actual126c proves the real builder namespace
is vllm_ascend.ops.gdn_attn_builder (not attention.gdn_attn_builder).
New plugin-only compat-v6 is source-only; keep original14 checks and byte/class
identity, old v3/v4/v5 unchanged. Preparers remain API-only/no remoteCPU.
SparQ010 canonical139/Torch/full128 numerical remains pending and unchanged.
No accepted new non-HYPIC E2E/task technique exists. Git8576cf4 local-only;
this handoff and canonicalSparQ9 edits are uncommitted, auth block unchanged.

## Latest actual TP4 device/source attempt — 2026-10-08 07:16Z

MAIN1268 completed1/90298ms; exact source af32b155..., host4abe34f....
Real physical4–7 canary passed (guest0–3, nonprivileged same660image).
Real device source gate then failed ModuleNotFoundError for
vllm_ascend.attention.gdn_attn_builder BEFORE EngineArgs/stock4worker/corpus.
Classify as namespace/import ABI failure, not a paper no-go or model result.
Exact CID1e1081801ced74f3ca755044121ad9f475d9cdf343cd9d1ab4fedfcdfd0ddd66
was stopped and retained; all owned CLI children reaped, noOOM, no cleanup
errors, physical4–7 compute empty at release. No MAIN NPU runtime remains.
Whole original and stage summary are durable in
/cache/cch/qwen36-paper-preparation-20261007/recurrent/MAIN-sp5-tp4-cpu7-20261008-001/
(ORIGINAL_MAIN_1268_OPERATION.json, MAIN_STAGE_SUMMARY.json, RESULT.json,
cleanup.json and raw tp4 stderr/stdout). Preserve the failure; no unchanged retry.
Next: verify actual same-image GDN module namespace/class bytes and adapt
only a new plugin successor; do not remove imports, fake a module or edit upstream.
KIVI176 full producer/consumer/once-host is still preparing; fixed08:29:54Z
cutoff and whole3600 including90cleanup must not reset or shrink coverage.
SparQ010 prospective CPU32-support/FP64-output gate's three reviewed patches
are now applied to canonical plugin files, uncommitted; canonical139 and
actual Torch/NPU128case20480step remain PENDING. Private139 is software only.
Variant is probability-GQA-SUM (not mean, not author ANN logit-GQA recipe).
The current model bridge is reallocation-OFF; numeric meanON coverage would
not prove a model meanON implementation. Original009 FAILED/005 observation unchanged.
Hugepage32 authorization is SPENT (Oct7 16:04Z, OVS24GiB/health preserved);
no second release. Git8576cf4 remains local-only; unchanged auth block not retried.

## Latest actual selector observation / full KIVI CPU gate — 2026-10-08 06:31Z

Read SELECTOR_OBSERVATION_AND_KIVI_CPU_20261008.md first.
SparQ005 MAIN121f completed0 with8eager+8graph, observed paths/guards/pointers
consistent and raw FP32 cutoff361/1157 exactly tied. MAIN1228 independent0
retains observed-not-a-pass:009 stillFAILED, native PA/full matrix/model/E2E
NOT executed; no causal graph proof or retroactive gate change.
KIVI fullCPU004 MAIN122e completed0/37820ms, all4 packing/readout cases;
MAIN1232 independent0. Sourcec625ba8..., HOST_RESULT c0059109....
Not NPU/model-ready.003 stale-output predicate was caught before launch.
Next short goals: completeKIVI176native host; prospectively justifySparQ oracle;
finishSparsePrefix actual TP4 aggregate controller (child/software alone notready).
Three authorized preparers remain; MAIN sole device/Git actor.7CPU diagnostic
TP4 requires pausing preparer remote CPU jobs, not shutting their source/API work.
32GiB authority remainsSPENT/OVS preserved; original failures/cutoffs unchanged.
Normal push auth unchanged-blocked, no redundant retry. No new non-HYPIC
accepted result and no new paired throughput or final task-accuracy result.

## Latest actual CPU diagnosis / KIVI persistence failure — 2026-10-08 04:25Z

Read SPARQ009_CPU_DIAG_AND_KIVI_CPU_FAILURE_20261008.md before selecting a retry.
SparQ MAIN11b1 actual Devices[] CPU diagnosis completed0: all128 exact recovered
scratch tokens match independent FP32; FP64 swaps361/1157 at0.018457124 FP32ULP.
Fifteen snapshot lifecycle checks pass but graph lifetime/native intermediate
cause unproven. Original009 FAILED; no threshold change or unchanged rerun.
Whole11b1/11b4 originals and actual reports saved outsideGit; a new fixed-checkpoint
source-bound NPU ranking observation is next, not a full-matrix repeat.
KIVI MAIN11b9 actual CPU run completed1: firstcase torch.save rejects shared
mixed-dtype views; checks=[]; not a numerical no-go. Exact ownCPU CID
cdd4a68f2049edc2382992893dbad45503015647afb2e5e1aeea1c51a1882abb
stopped-retained/Pid0/noExec/OOMfalse. Prepare snapshot-only003 plus tiny
same-image serialization prerequisite; never rerun002 unchanged.
Fresh04:24Z ordinary~111.2GiB, OVS24GiB/samePID and pools439/485/486/474 unchanged;
the one-time32GiB authority is SPENT. Source, E2E/tasks and fixed cutoffs unchanged.
Parallel preparers continue; SparsePrefix19CPU template corrected as a new
proposal, not by bypassing frozen gates. No accepted new non-HYPIC method.
Normal remote push remains blocked by previously verified unchanged auth.

## Latest SparQ009 real numerical failure — 2026-10-08 03:47Z

Read SPARQ009_NPU_FAILURE_20261008.md and its original terminal/summary.
MAIN118f completed1/212281ms after actual Devices[] ABI and physical6 canary.
Four B1 cases and689 steps completed; graph mean0 trial1 step049 selected-token
support differs from the independent same-query oracle. Full128case PASS,
model, E2E and final task evidence are absent. Cause not yet established;
retained CPU checkpoint diagnosis precedes any minimal source-supported repair.
No unchanged rerun or relaxed gate. MAIN1196 independently proved both exact
owned CIDs stopped-retained/Pid0/noExec/OOMfalse and all4–7 idle.
OVS PID27118/start11471/24GiB and pools439/485/486/474 are unchanged;
32GiB authority remains completed/SPENT. Canonical116 software checks passed,
source manifest2af9e35649d8e1b8b8220968bedd819a5fc6c2afa5c1abfb77ebf768dd4b49af.
Parallel preparers continue distinct model graph/KIVI/SparsePrefix seams.
Old global MTP and opportunity-only no-go entries do not select current work.
Branch and fixed deadlines unchanged; push authentication still unconfirmed.


## Latest memory completion / SparQ008 direct recovery — 2026-10-08 02:53Z

## User-authorized memory release: completed/SPENT, do not repeat

The once-only32GiB of idle1GiB HugeTLB release was already completed at
2026-10-07T16:04:28Z: node0 nr_hugepages471->439 only.
Ordinary MemAvailable immediately rose from58.0451126 to90.0446625GiB.
Do not interpret the latest user authorization as a second32GiB release.
Original receipt root:
`/cache/cch/qwen36-paper-preparation-20261007/hugepage32-release-20261007-1605-v1`.
RESULT754B SHA069cae7b82a614fd377dea7498c084286db1bd80425cb32efb3e9d98382bac58.
No OVS service stop, permanent configuration change or extra hugepage write.

Actual MAIN1167 read-only final verification at2026-10-08T02:53:24.878925Z:
MemAvailable116666348KiB=111.2616997GiB. Later memory drift is not all attributable
to the32GiB release. OVS remains PID27118/startticks11471, HugetlbPages25165824KiB
(24GiB).1GiB pools node0/1/2/3=439/485/486/474; node3 free450 with its entire474GiB
pool preserved. Initial automatic approval timeout had no operation id;
the explicitly allowed one retry acquired1167 and really completed0/176ms.
Do not bypass or silently reinterpret this approval timeout.

## SparQ008: real native setup failure, not running and not algorithm no-go

MAIN1154 passed106 canonical tests/source27/actual default-OFF/public ATB SHA.
Native-only int32 slot boundary repair is bound to manifest
04d564da6039f904758543cea538b13574b699f07dd6963b44d3a86a67146fe1.
MAIN1158 launch ACK was genuine. Subsequent operation_get transport timeouts
and eventual not_found do NOT establish that the job never ran or finished.
Do not fabricate the lost1158 terminal/duration or start it again.

MAIN1161 directly recovered actual immutable output and fresh process state:
root `/cache/cch/qwen36-paper-preparation-20261007/sparse/MAIN-sparq-v6-008-native-20261008-001`.
RESULT81959B SHA2e764aa352f5cdf735614573fb2f3a6685a5d70b3b33c64cee5ad5f2acdd09dc,
REPORT25087B SHAc43b044ea135d46a782b46f1fa3075071cf08da899a55e1330adb8bf2720597d.
CPU actual ABI/canary passed, then PagedAttentionOperation setup failed.
0case files/0step files: no numerical PASS, model/E2E/task result.
Exact CPU291140b148c7accf916a02937ebd87a52c7828c2417a1108ae7e127ddd33b845
and NPU51440c134049cc7351f409a55b069e477bbbf74a0af1297c07b98303c07a89eb
were stopped-retained/Pid0/noExec/OOMfalse; all8 physical cards had no NPU process.
NPU mapping was physical6->guest0. Missing operation authority is separate from
direct real producer failure and exact stop evidence. Source-only failure correction
and file hashes do not replace relevant NPU numerical/full-model verification.

MAIN1167 read-only copy from that exact stopped-owned CID recovered457B ATB log:
`atb/atb_103_20261008023221.log`:
- param.cpp:29: tensor.hostData is null
- paged_attention_ops_runner.cpp:227: build param from host tensor fail
- operation_base.cpp:553/653: runner setup fail; error1
This identifies host-metadata setup, not query-rank or tensor-error evidence.
Do not guess from the asynchronous Python synchronize traceback or format warning.
The preparer is tracing actual deployed CPU seq_lens metadata and graph task updates
to make a source-supported successor. No graph .cpu/.item repair, threshold change,
algorithm change or unchanged rerun is authorized by this failure.

## Original checkpoint identity is now actual byte evidence

MAIN1152 inventoried actual `/cache/efim/Qwen3.6-27B`:29files,15weight shards,
55,586,107,940 total bytes. Config SHA
69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c.
MAIN1156 fullhash launch is real but its terminal registry was also lost.
MAIN1161 recovered completed ACTUAL_MODEL_MANIFEST5813B SHA
11ac18fa31878609b6b56a9c9213d12729cdb466d14c587efcf6d261566a706c
and REPORT8502B SHA439c834204631d78e756da1ccf74c9bfaf34c8d840aa84ead96181147e6e7a32.
MAIN independently read the complete files afterward. All29file hashes are complete;
Torch/Docker/NPU/model/scorer not executed. Do not repeat55.6GB I/O or infer alternate
Qwen3.8 weights equal from similar architecture. Official checkpoint identity is
not claimed. Actual datasets/frozen prompts/scorer source+CLI are still missing.

## Next work and boundaries

Short: native PA host metadata + actual graph update seam, preserving all original
SparQ guards/matrix/tolerances; independent papers prepare faithful consumers.
Then relevant native gate -> TP4/full-model/lifecycle -> same-budget paired1024
E2E/TTFT/TPOT -> final no-thinking2048 tasks. No accepted new non-HYPIC method exists.
OVS/NPU0–3/external tasks/reference source/original image remain protected.
Memory permission is SPENT. Per-paper and portfolio cutoffs are unchanged.

Branch work/qwen36-damp-ascend-20261006; before this checkpoint HEAD
a628f70de0854137314120fd3f11e7b904803a26 (ahead35). New008 native source is currently
uncommitted; historical foreign changes remain untouched. Normal remote push remains
unconfirmed because the previously verified credential-helper blocker is unchanged;
do not retry unchanged, bypass auth, force-push or modify main.

---

## Latest terminal SparQ007 result / memory completion — 2026-10-08 02:15Z

MAIN1139 completed1 in188456ms with source manifest
40875a65f5a493a1b1c0da94bc3ef2802b4b84d1e6d5dbd6e5bd40e16bed506b.
Actual canonical1138 passed all100 tests/source27/true default-OFF numeric CLI.
The original1131 fixture-count failure remains preserved; private16 helper tests
were not a substitute for full canonical execution. Exact UTC nanosecond order
repair passed actual CPU stop-before-NPU-start in this run.

CPU Devices[] actual ABI and physical6->guest0 canary passed. The matrix really
started, then ATB ReshapeAndCacheOperation setup failed at initial cache writing.
Gate REPORT has0cases and0step files, not a numerical PASS or paper-wide no-go.
Async traceback points to mean.prefill, which is not evidence that mean is the
causal failure. Preserve matrix.stderr4321B, REPORT25086B SHA
b8d534d3f921a3ad73df2ea8be1721413f3d9d99bcfe8b633ee3717cbc2255c8
and RESULT81961B SHA1046e29049865199671f83b2d04d3126ce156cd95bb2e9d3d80bfd6548e3affa.
Do not repeat unchanged1139 or relax any original tensor/resource gate.
Next short task: compare actual native cache writer layout/format/strides/dtypes
and owned ATB error logs, then review a single evidence-supported successor.

Actual MAIN1149 readonly Docker cp from the same stopped owned NPU CID
read all6 lines of atb_103_20261008020904.log (907B). CheckIniMatch:
actual inTensor4(int64,nd), while ALL supported combinations require
inTensor4(int32,nd); actual fourbf16,nd payload/cache arguments match comb2.
This identifies slot_indices dtype as the native setup blocker, not a mean
or SparQ accuracy failure. Prepare only int32 native boundary buffers, retain
internal int64 indexing/mean lease semantics and every preregistered gate.
No NPU rerun until minimal successor source/tests/manifest review.

MAIN1145 independent readonly release audit at02:15:33Z proved exact CPU CID
65a4c21fea6728320e3fa6d28b4660c0a691a50519cae264f179cbfa8157b74c
and physical6 CID3f9ed75cc9c66a7cb65cc6de0c2d5c4c72224ed02041b2d834dcee4345635d91
stopped/retained/Pid0/ExecIDsnull/OOMfalse; both cleanup errors=[].
All8 NPU cards have no processes; protected0–3 before/after=[].
MemAvailable116680776KiB (~111.28GiB); OVSsamePID27118/start11471,
HugetlbPages25165824KiB=24GiB. Node pools439/485/486/474, node3free450.
Exactly32GiB release remains completed/SPENT; no second32GiB release is allowed.

Original checkpoint path is now source-confirmed /cache/efim/Qwen3.6-27B:
config4308B SHA69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c.
Other /cache/austinov/Qwen3.8-27B config differs only transformers_version,
but neither semantic equality nor18 filenames proves weight/tokenizer identity.
Use the original path; complete model/task hashes remain pending.
Sparse preparer closes this failure and thin TP4/task entries; lowbit closes
KIVI true compact allocator+reader; recurrent closes SparsePrefix real provider.
None is model/E2E/task-ready. H8 full numericalFAIL and 3-file source-export
denial remain unchanged; no equivalent read/bypass or unapproved replay.
Fixed KV08:29:54Z/portfolioOct9 11:17:31Z deadlines and active goal unchanged.
Known push authentication blocker persists; local commit is not remote push.
Earlier006/007 RUNNING entries are historical.


## Latest terminal SparQ006 result — 2026-10-08 01:48Z

Actual exec-0000000000001121 completed1 in158785ms; no running model or
numeric child remains. Result status failed, SHA
9274a8b001b2ecb7a30a9f8a9a3ac01ef1333dc991ad06d5a204acabdedc0667.
CPU no-device ABI passed and physical6 canary passed, but BEFORE the128-case
matrix Python3.9 datetime.fromisoformat rejected Docker's8-digit nanoseconds
at proof.py45. This is a controller timestamp-compatibility failure, not a
SparQ numerical/E2E/task verdict. numerical_child=null and component=false.
Preserve the original006 result, terminal and output; never relabel it PASS.

Actual MAIN1126 readonly1.154s independent release audit:
CPU fb6ebbabee553f139c7c27e98b360a4377b650df2b98245ad0a4744c45371294
and physical6 e3960eabea41e8231c586aa67a3d43277807216835430d6a2e9021abc5eccf5b
are stopped/retained/Pid0/ExecIDsnull/OOMfalse. Both cleanup errors=[].
All8 cards have no NPU processes;0–3 protected before/after=[].
Ordinary MemAvailable116704116KiB (~111.30GiB), OVSsamePID27118/start11471
and HugetlbPages25165824KiB=24GiB; pools439/485/486/474, node3free450.
Exactly32GiB release authority remains completed/SPENT; no further release.

Sparse preparer now prepares006→007 exact UTC nanosecond-order parser/tests/
manifest repair only; source algorithm/tensor gates/budgets stay unchanged.
No rerun until MAIN reviews the actual minimal repair and fresh resource proof.
Full-model manifest/final frozen datasets/scorer Refs still missing for TP4;
kernel/canary evidence cannot authorize or stand in for model/E2E/tasks.
W4native002 deferred for missing faithful paper consumer; KIVI preparation and
SparsePrefix immutable byte-commit hypothesis continue source-only in parallel.
H8 original numericalFAIL and source-export security denial remain unchanged.
Fixed deadlines, active goal and known remote-push authentication blocker stay.
The previous01:42 RUNNING entry below is now historical.

## Current actual SparQ006 continuation — 2026-10-08 01:42Z

SparQ006 is actually applied, unchanged algorithm/tensor/resource gates.
MAIN111f completed0:94 canonical stdlib tests/source27/OFF CLI/diff passed;
manifest3705f7970deb2ee6a2997b1cda57aa6c4a61ae42a3141deb568024caeb6eb1d2.
Actual1121 is RUNNING, not yet numerical PASS: same-image Devices[] ABI
must pass and be stopped before the single physical6 guest/canary/matrix.
Poll exactly exec-0000000000001121 on current MA peer a6109/direct/tpc;
never repeat its new output /cache/cch/qwen36-paper-preparation-20261007/sparse/MAIN-sparq-v6-006-native-20261008-001.
Whole original launch/source software/rejected patch and unchanged readback
are retained here. An actual whole-line context failure and one explicitly
permitted automatic-approval-timeout retry were repaired, not hidden.

H8 full-v7 original numerical FAIL is unchanged. New3-file source export was
auto-review denied without execution/operationId; paused, no equivalent read.
The exact denial below is an agent-reported original text, not a fabricated
MAIN native envelope. Existing110b diagnosis supports a common-state/readout
control proposal only; no isolated-cast fix, mixed/model permission or NPU PASS.
Recurrent preparer rolls to a distinct SparsePrefix immutable-commit/restore
hypothesis; HYPIC is historical implementation reference, not a new success.
W4native002 source readiness remains; its A16 native gate does not faithfully
consume QQQ's W4A8/Split-K mechanism, so MAIN deferred4h generic matrix and
rotated lowbit preparation to a faithful KIVI writer/lifecycle consumer.

Memory authority remains completed/SPENT exactly32GiB. Actual111a01:30:45Z
readback: node pools439/485/486/474GiB, OVSsamePID27118/start11471/24GiB,
wholeNUMA3 retained, ordinary MemAvailable116715888KiB (~111.31GiB).
No further pool write/service stop/permanent config/0–3 action.
Three preparers only source/stdlib, MAIN alone device/Git. Known authentication
blocker unchanged; local stage is not a push. Fixed cutoffs unchanged:
KV Oct8 08:29:54Z / portfolio Oct9 11:17:31Z. Goal active, no accepted new
non-HYPIC matched E2E/task method. Earlier running entries are historical.

## Current actual H8 numerical failure — 2026-10-08 01:03Z

Read H8_FULL_V7_NUMERICAL_FAILURE_20261008.md and whole10e2/1106 first.
MA10e2 terminal FAILED1 after56.06min: physical7 B12 graph trial2 step102,
output0.00316456 > original0.00303, while state/guards/pointers pass.
Retained failed raw SHA aef3c1127b29eb9b2be8a2d0b9548218e92723ac0389acdf0269d7b69924ec12.
Independent1106 proves four exact owned CIDs stopped/retained/Pid0/noExec/noOOM;
SMI4–7 no compute PIDs.5252 partial steps/31 complete cases/1failure != full11520 PASS.
Secondary snapshot MemoryError and MCP8MiB body limits are separate failures.
No unchanged rerun, tolerance relaxation, mixed-v3 launch or model/perf claims.
Mixed389 source audit and new client16 software tests remain source-only.
Next: hash-bound CPU raw diagnosis; serial admission of frozen SparQ006/W4native002.
Actual CPU-only MA110a/110b reproduced original metric and8/18432 adjacent1-ULP
BF16 differences. Worst retained native/H8-before single-step FP64 outputs
straddle a rounding midpoint; not an isolated cast bug or new numerical PASS.
Read whole failed-raw stdlib/point-FP64 receipts. Local a3283c01 checkpoint, not pushed.
Exactly32GiB release completed/SPENT, OVS24GiB/NUMA3 retained; no extra memory write.
Cutoffs unchanged; goal active/no accepted non-HYPIC E2E/task method.
Known auth blocker persists, normal local stage only. Earlier RUNNING entries historical.

## Current memory readback / model review — 2026-10-08 00:10Z

Read HUGEPAGE32_H8_MODEL_PREPARATION_REVIEW_20261008.md and whole10ec first.
Exactly32GiB authority remains completed/SPENT; no additional pool release.
OVS samePID/start/24GiB and full NUMA3 pool retained, fresh ordinaryRAM~105.5GiB.
Exact full11520 MA10e2 is RUNNING; four owned CIDs noOOM, firstB13–16 graph
trial1 in progress. Cases arrays include running cases, not full PASS.
Actual model-v2 core/CPU ownership source reviewed; incremental prefix identity,
actual slab budget and TP4/model graph/formal pairing still pending.
Source-bound GPUModelRunner copied from freshly inspected stopped retained own
CID only (10ed0); no exec/start. Three preparers continue, MAIN alone devices/Git.
No new full/mixed/model/E2E/task acceptance. Cutoffs unchanged. Previous entries historical.

## Current actual four-card H8 v7 matrix — 2026-10-07 23:58Z

Full11520 MA10e2 remains RUNNING, not completed or serving-ready. Actual readonly
MA10e8 proves run.py matrix PIDs204962/204981/205017/205146 on physical4/5/6/7,
startticks/cgroup/guest/source bound; firstB16/15/14/13 eager90/91/95/90,
reports running/noerror. Read H8_V7_SOURCE_ADMISSION_20261008.md and original
matrix identity receipt. Do not borrow canary PIDs or restart this operation.
Source95tests/313closure and actual same-image Devices[]+independentconsumer
passed; full/mixed/model/matchedE2E/tasks remain pending. Cutoffs unchanged.
Memory release exactly32GiB remains completed/SPENT; OVS24GiB/NUMA3 retained.
Three rolling preparers continue independent queues; MAIN alone devices/Git.
Git normal local checkpoint only under unchanged authentication blocker.

## Current H8 v7 admission — 2026-10-07 23:54Z

Read H8_V7_SOURCE_ADMISSION_20261008.md and original receipts first.
Hugepage32GiB task is completed/SPENT, OVS24GiB and wholeNUMA3 retained.
Frozen controller-only v7 actual95 tests, same-image Devices[] MA10db0 and
independent original consumer MA10de0 passed. Full11520 MA10e2 is RUNNING;
poll this exact existing operation, never duplicate its output or restart it.
Independent MA10e3 proves four own physical4–7 containers/canary PIDs, no
matrix report yet at23:54:11Z. Full/mixed/model/E2E/task remain pending.
Actual Ascend NPUInputBatch+BlockTable source delivered to thin bridge.
Three rolling preparers continue; MAIN alone Docker/NPU/Git. Cutoffs and
numerical/resource limits unchanged, no further pool release or0–3 action.
Oldv6 failure/staleRef negative is preserved; earlier RUNNING entries are historical.

## Current terminal H8 v6 failure — 2026-10-07 23:28Z

Read H8_V6_ACTUAL_CONTROLLER_FAILURE_20261007.md first. MA109c FAILED1 after
22.05min on RSS observer ProcessLookupError, not observed memory overrun.
Original RESULT/whole109c preserved; strict consumer10c2 failed Ref bytes drift
because reports advanced during cleanup. Independent10c4 found2189 partial
checked steps/12 completed cases/zero failures, not full11520/lifecycle PASS.
Independent10c5 proved all four exact own CIDs stopped/retained/Pid0/noExec/noOOM,
SMI4–7 idle and OVS/NUMA3 protection unchanged;32GiB authority remains SPENT.
New v7 minimal observer/quiescent snapshot source preparation, no frozenv6
retry/no numerical relaxation. SparQ006/W4native002 prepare in parallel.
Actual block_table source delivered to thin model-v2; no model/E2E/task yet.
Deadlines unchanged; goal active. Earlier RUNNING entries below are historical.


## Current actual H8 numerical progress — 2026-10-07 23:10Z

Read H8_MODEL_BRIDGE_SOURCE_AUDIT_20261007.md first. Full11520 MA109c remains
RUNNING; actual four separate matrix PIDs on physical4–7, B13–16 eager160
passed and first graph trials partial. No full/mixed/model/E2E/task PASS yet.
MA10ad whole bounded partial observer is retained; do not treat mutable shard
reports as successful original authority. Old P1 wrapper is H16/eager-only,
not H8 integrated; actual model-v1 directory has reference receipts only.
Recurrent owner completes mixed64 source then actual48-layer thin adapter;
SparQ strict ATB successor and W4native002 remain source preparation.
Local exact18 checkpoint6094fce passed MST20/diff and actual commit10a6;
known authentication blocker unchanged, not pushed. Three preparers active.
Memory32GiB complete/SPENT/OVS intact; no extra release or0–3 action.
KV/portfolio cutoffs unchanged, no accepted non-HYPIC E2E/task method.

## Current actual serial admission status — 2026-10-07 22:52:51 UTC

SparQ005 actual MA108f FAILED1/63.893s before NPU. Read
SPARQ005_ACTUAL_ENTRY_FAILURE_20261007.md and original terminal first.
Ops-before-device_op resolved the circular import. The actual native exports
are torch_npu ATB wrappers with complete atb schemas, rejected by the erroneous
npu-only proof predicate; isolated exact-source successor preparing, no old retry.
CPU79dff6e6... stopped/retained/noOOM; independent readonly1094 verified exact
ownership/release and all NPUs idle. Readonly1093 import-path failure retained.
86 software checks/source27 passed108e but do not authorize native success.

H8 frozen v6 host-ancestor-proof is ACTUALLY present:274 sources, manifest
cbe3902c540f0851590336d1b3fa72a83cee06955b801a7e89b030f01b8ec0dc.
MAIN reviewed resource-attestation/control/consumer deltas; same-image Devices[]
source-admission MA1095 PASSED0/46.078s; independent109b PASSED0/10.426s.
Original SOURCE_RESULTa830f84f... and whole authorityd4f9ae2a... are retained.
It preserves complete host ancestors/default guest leaf, with no new controller
binds/namespace/caps/PID/network. Full four-card11520 MA109c is now RUNNING
(not a numerical result); fresh admission again precedes NPU. Proposed
cgroup-root bind v6 remains paused, missing copy ACKs never constitute delivery.

Only MAIN launches actual Docker/NPU. Three rolling source preparers remain;
lowbit native002 delivery still pending, no native or paper-performance claim.
Memory32GiB authority completed/SPENT; OVS/wholeNUMA3 unchanged, no extra release.
KV Oct8 08:29:54Z / portfolio Oct9 11:17:31Z unchanged. No newly accepted
non-HYPIC matched E2E/task candidate. Prior entries below are historical.

## Current actual serial admission status — 2026-10-07 22:21Z

Read SPARQ004_ACTUAL_ENTRY_FAILURE_20261007.md first. MA107a terminal exit1:
actual Devices[] ABI import has pinned-v0.23 DeviceOperator circular dependency;
NPU CID=null/npu_executed=false. Original failure/raw preserved, no old retry.
Exact CPU CID3fa392c7... stopped/retained/noOOM, independent readonly MA107c0
verified OWNED/inspect/source/device identity; fresh SMI all NPUs idle/healthOK.
MA107b wrong-helper observer1 is preserved; it stopped nothing and is superseded
only for release evidence by corrected readonly107c, not relabelled successful.

H8 proposed v6 cgroup-root mounts PAUSED by safety review. Actual full v6 root
does not exist despite33 internal-copy ACKs; no source package/admission exists.
MAIN failed exact no-clobber copy1070 is retained. No equivalent rejected write.
Recurrent owner prepares truly least-privilege host-full-ancestry/guest-leaf
proof successor, without changing namespace/caps/PID/network/controller binds
or cancelling full ancestor/resource gates. SparQ minimal actual import-order
successor and W4native002 three-control-fault repair continue in other preparers.
No current MAIN NPU job; idle reason is real preparation, not foreign occupancy.

Memory32GiB authority completed/spent, OVS/full NUMA3 preserved. No extra release.
KV Oct8 08:29:54Z/portfolio Oct9 11:17:31Z unchanged. Local36f958e checkpoint
passed MST20 and exact16-file diff; auth blocker unchanged, not pushed. No new
non-HYPIC matchedE2E/task acceptance; goal active and all old entries historical.

## Current actual no-device failure / next narrow repair — 2026-10-07 22:03Z

H8 full-v5 MA104b is TERMINAL exit1/42.334s, BEFORE Torch/NPU.
Read H8_FULL_V5_SOURCE_FAILURE_20261007.md and whole original terminal.
Actual source/artifact/warm closure was reached; inside cpu_view rejects hidden
cgroup ancestors. Independent MA1053 proves CgroupnsMode already host: default
cgroupv1 filesystem exposes leaf roots, not private-namespace flag error.
Original Devices[] CID4df8090b... is stopped/retained, noOOM; no repeat stop.
Independent v6 is preparing only three exact readonly controller-root binds
and real mountinfo verification; math/11520/tolerances/SO/clocks unchanged.

No MAIN NPU job yet. SparQ004 is now canonical software passed:84 tests/source27
MA1047; three-file cleanup/create safety repair, no native/model admission.
W4native001 not admitted; MAIN caught command-hash NUL separator, create CID
persistence and cleanup release-RSS problems; lowbit prepares isolated002.
Three rolling preparers remain active; MAIN alone devices/Docker/canonical/Git.

Memory32GiB release authority COMPLETED/SPENT; OVS/NUMA3 unchanged, no further
release. KV cutoff Oct8 08:29:54Z/portfolio Oct9 11:17:31Z unchanged. No accepted
non-HYPIC matched E2E/task result. Git auth blocker unchanged; local not pushed.
Earlier21:43 and older entries below are historical checkpoints.

## Current MAIN source review / fresh orientation — 2026-10-07 21:43Z

Memory request remains COMPLETED/SPENT:32GiB released, OVS/NUMA3 preserved;
no further release. Actual MA1018 terminal0 was observed in the native tool
output: canonical HEADc7f0173/ahead25/eight worktrees, physical4–7 idle and
ordinary MemAvailable94150020KiB. Protected0–3 workers1965788–91 external;
no outside stop. MAIN first checked poll route at the wrong top-level schema,
then correctly consumed its nested native terminal without command rerun.
Before durable save, a shared code-host generation reset cleared ephemeral
stores and the historical handle later returned actual nonretryable not_found.
Retain CONTINUATION_ORIENTATION_OBSERVER_EXPIRED_20261007.json. Do not claim a
frozen whole original MA1018 envelope or repeat its expired handle. The prior
observation is not a fresh NPU admission; the actual next controller rechecks.

MAIN fully reviewed full-v5 changed host/contract/consumer/mount/namespace/
test/CLI source. Independent MA1026 terminal0 verified six reviewed hashes
and58 stdlib tests (3.184s), without Docker/Torch/NPU. Whole original is saved
in H8_FULL_V5_MAIN_SOFTWARE_20261007.json. This is NOT actual container source
closure or11520 numerical authority. Recurrent owner freezes final238-source
manifest/CLI; MAIN must execute and independently consume same-image Devices[]
source/admission+stop before the once-only four-card full gate. Original math,
11520,512MiB controller/256MiB PythonVAS and fixed KV cutoff stay unchanged.

No MAIN NPU job at this checkpoint. W4CPU005 actual dependency evidence stays
valid; lowbit owner closes native first-raw/controller/mount admission, without
model or performance claims. SparQ003 is NOT admitted: successful create could
throw its RSS guard before saving OWNED; minimal independent004 is preparing.
Three actual rolling preparers continue. No new non-HYPIC matched E2E/task
acceptance. KV Oct8 08:29:54Z and portfolio Oct9 11:17:31Z unchanged. Known
Git publication blocker is unchanged; local is not pushed.

## Latest source-closure failure / corrected release — 2026-10-07 21:33Z

The21:00 checkpoint below is historical. H8 full-v4 MA0fda is TERMINAL exit1:
all four actual canaries fail at a missing read-only full-v3 ancestor contract
before Torch/NPU; npu_executed=false, no matrix result. Source204/host software
checks passed but did not prove the container filesystem. This was MAIN/preparer
review failure, not paper no-go. Read H8_FULL_V4_MOUNT_FAILURE_20261007.md.

Original RESULT4ee146... and cleanup4d200... are frozen; whole native terminal
saved. The revised512MiB controller ledger stayed196096KiB; all four exact CIDs
were stopped/retained. MAIN MA0ff1 observer's list/map mismatch is preserved.
Separate source-corrected READ-ONLY MA0ff6 exit0 consumes original failed
authority, verifies all four stopped/Pid0/noExec/noOOM, physical4–7 idle,
protected0–3 unchanged and original RESULT unchanged. Never repeat stops.

Recurrent preparer now freezes full-v5 with transitive source/evidence RO mount
coverage and an ACTUAL same-image no-device source/admission stage BEFORE NPU.
MAIN must review/run/consume that stage, not substitute host software tests.
Original11520/tensor gates/SO/storage16/horizon8/clocks stay fixed.
No current MAIN NPU job. While it is prepared, MAIN unique W4CPU005 MA0ffa
is running no-device/no-model real imports,2GiB guest+.5GiB host+8GiB reserve/
4CPU/760s bound; wait terminal/exact release before overlapping another CPUguest.
MA0ffa is now TERMINAL exit0/68.048s; no-device real imports/schema/CPU packing
and internal strict release consumer passed. Independent MAIN MA0fff exit0
revalidated these actual receipts and stopped retained CPU guest. Read
W4CPU005_SCOPED_RESULT_20261007.md; do not poll/restart imports. No new NPU,
full240 matrix, model, PERF or task authority is implied.

SparQv6-003 minimal cleanup/cutoff-source repair is PRIVATE software-only;
MAIN canonical review/admission pending. Service successor also needs exact
cleanup repair. Three actual rolling preparers continue. No newly accepted
non-HYPIC matched E2E/quality result. KV Oct8 08:29:54Z and portfolio
Oct9 11:17:31Z unchanged. Memory release32GiB authority COMPLETED/SPENT,
OVS and its24GiB preserved; no extra release or outside0–3 action.
Git known authentication blocker remains; local commits are not remote pushes.

## Current terminal and released-device checkpoint — 2026-10-07 21:00Z

The prior20:48 RUNNING entry is superseded: KVBuffer full-v3 MA0f9d is
TERMINAL exit1. Do not poll/restart it. Actual host+four concurrent Docker CLI
RSS reached262624KiB against262144KiB (480KiB over); the latched guard also
blocked cleanup inspect/stop. Original RESULT c7ab728b20fd09d646fca07ff7352350c7a997fdfb7133bdefa3f04288abf7a7
and cleanup b4512de41e33e6992dfa49759827623b8455ed540dbbbf73bbe6260ef2448717
remain unchanged. This is an infrastructure/control failure before full11520,
not numerical PASS or algorithm no-go. Four actual matrix processes and earlier
partial outputs do not substitute for full batch/graph/lifecycle coverage.

MAIN recovery MA0fad exactly stopped/retained the four original owned fullCIDs,
after source/image/labels/device/mount inspection. All four stopped actions
succeeded. Its final optional observer erroneously called nonexistent F.compute:
parent exit1 is preserved, not relabelled. Separate READ-ONLY MA0fbd exit0
revalidated all four fullCIDs stopped/Pid0/noExec/noOOM, physical4–7 idle,
and protected0–3 identities unchanged. It used actual process_rows/idle_one
helpers; it did NOT repeat stops or overwrite original failure evidence.
See H8_FULL_V3_ORIGINAL_TERMINAL_20261007.json,
H8_FULL_V3_RELEASE_RECOVERY_ORIGINAL_20261007.json,
H8_FULL_V3_RELEASE_READONLY_VERIFY_20261007.json and
H8_FULL_V3_CONTROLLER_FAILURE_20261007.md. Recovery-original SHA
8a2710ac91bddadc1557afb7634875118453e05c69f7a11f30460ed78e787a82.
Original partial result refs may be stale if children wrote after parent abort;
never edit old refs to manufacture a successful independent consumer.

Next device admission requires a NEW frozen source/unique output and original
failure retention. Recurrent preparer is making full-v4 controller-only repair:
Python VAS stays256MiB; aggregate concurrent host/CLI RSS separately512MiB and
ordinary floor40.5GiB; cleanup records resource errors without blocking exact
owned stop. Original11520, tensor tolerances, guards, SO, fences and lifecycle
remain unchanged. MAIN must read whole changed source and actual regressions
before one fresh admission. KV cutoff Oct8 08:29:54Z is NOT extended.
No live MAIN device job at this checkpoint. Different papers remain serialized.

Memory authority is COMPLETED/SPENT: exact32GiB idle1GiB pages released,
OVS samePID/capacity retained. No further hugepage or outside0–3 action.

SparQ002 canonical test+manifest-only repair is SOFTWARE passed:
MA0fa3 actual48+21+10=79 tests/source27, bff8f80c3b5ded4c82feb7bb970cac0d1376ef09adcee12af0a1c1d289789c84.
Old canonical001 MA0f62 failure retained; no actual native CPUABI/NPU/model/perf/
task PASS. Sparse owner audits the same cleanup problem before next admission.
Lowbit W4CPU004 has analogous resource-gated finally and needs independent005
repair; its actual import was NOT run. Lowbit rolling packets are source-only.
Three preparers continue; no accepted new non-HYPIC matched E2E/quality result.
Portfolio cutoff Oct9 11:17:31Z unchanged. Git authentication blocker remains:
local checkpoints are not pushes; no failed authentication retry is implied.


## Current terminal / canonical-source checkpoint — 2026-10-07 20:27Z

Memory request completed:32GiB released, OVS intact, no additional release.
KVBuffer warm MA0f29 is TERMINAL exit0, physical6 only:1280 prelude steps plus
B6 first step. Read H8_WARM_SCOPED_RESULT_20261007.md and both whole original
envelopes. Independent consumer MA0f5b passed; original fullv2 failure retained.
Do not poll/restart warm; full11520/lifecycle/mixed/model/E2E/tasks remain pending.
Recurrent owner prepares full-v3 with first-raw/fences/lifecycle/guard closure.

SparQv5 pre-card owner/argv conflicts remain frozen failures. New v6-001 was
source-reviewed and integrated independently; MAIN canonical MA0f62 actual
48+21 software tests pass, but cross-module fixtures fail5 cases because their
temporary output followed canonical source under /opt instead of required
/cache/cch. Runtime identity guards are not relaxed; independent test-only002
repair is pending. No v6 Torch/Docker/NPU/model dispatch or PASS is authorized.
Read SPARQ_V6_CANONICAL_TEST_FAILURE_20261007.json. Source integration and private
tests are not canonical execution evidence. Lowbit W4 preparation remains pending.

Fresh MA0f6b observed physical4–7 idle/no compute PID and ordinaryRAM~90GiB;
its last optional import failed at missing receipt search path, so it is not
a complete resource admission. Preserve this observer failure; next actual
controller must fresh-check effective cgroup CPU, mounts, devices and canary.
Outside HYPIC workers1965788–91 remain on0–3; never touch them.
Different papers remain NPU-serialized. No accepted new non-HYPIC E2E/task result.
Fixed KV Oct8 08:29:54Z/portfolioOct9 11:17:31Z unchanged.
Known Git authentication blocker remains; local commits are not remote pushes.

## Actual parallel refill and RAM audit — 2026-10-07 12:50Z

Read PRE_CARD_PORTFOLIO_QUEUE_20261007.md actual-redispatch section. Initially
no child agents were live. MAIN actually spawned lowbit_ready_queue,
sparse_attention_ready_queue and recurrent_lifecycle_ready_queue; each began
actual source reads and rolls to assigned successors on packet delivery, without
waiting for NPU results. MAIN remains on KVBuffer native-copy observation and
alone reviews/applies/admits device jobs. Old named agents are not live handles.
Update skills' portfolio reference enforces this event-driven refill and one
complete source/CLI/matrix/downstream handoff, not an idle report-only backlog.

MA0b20/0b24 fresh RAM/container/OVS evidence: ordinary available~79.1GiB;
HugeTLB1916GiB reserved/1892GiB pool-free with OVS24GiB actual. No running
task-name-matched container, no material owned RSS to clean. Outside cannbench
and system pool/OVS untouched; stopped containers retained. MA0b26 current4–7
has no compute PIDs; fresh canary/UDA/joint resources still required to dispatch.
No new algorithm numerical PASS/E2E/task result. Fixed KV/portfolio cutoffs,
full-model72GiB gate and protected0–3 remain unchanged. Local Git publication
is still authentication-pending; no unauthenticated push retry is implied.

## Actual trace child recovered — 2026-10-07 12:21Z

MA0afa is TERMINAL exit1, not live; do not poll/relaunch it. Preserve primary
protected0–3 PID/starttime change and secondary cleanup-protection failure.
MA0b03 original canary child0/20 actual physical6 proofs; diagnostic child0/
8 proofs and complete production/trace eager+graph PT existed despite parent1.
Own693400... stopped/retained/Pid0/noExec/noOOM; release SMI only0–3.

MA0b08 independently rechecked source80/current actual build+Meta, original
child/raw refs and historical launch identity at original12:05:34 probe time.
MA0b05 failed by treating an old identity as fresh; retained, no device retry.
MA0b0e no-device8GiB CPU read independently validated all four real NPU PTs
against original failure, full state/output/inputs/guards/meta/redzones and
actual trace update/flush anchor; eager+graph traces themselves bitwise equal.
CPU reading validates existing NPU evidence, not a new NPU kernel result.
Final actual report006 SHA c29dea1650bde04d5300c78f8a86fea51064d9cefb434e1d391f00aeb493ead9;
entry004 SHA8ae3185a999cd4352f7a0fb4e6f32a518cf02be583a438cea726605f459e9865.
Candidate precast[6,5,6]=.0039825439453125 exactly BF16 midpoint in both modes;
candidate15234/native15235. Native true precast still UNOBSERVED, cause not
proved and B16 .00304878>.00303 original failure/matrix/service remain OFF.
Next independent exact native-source copy trace with deployed-native complete
anchors, then only evidence-supported algorithm repair; no trace rerun.

RAM MA0b00 ~61.2GiB during outside HYPIC0–3; MA0b08 ~79.8GiB after it was no
longer active. MAIN did not stop it; who stopped it remains unverified.
HugeTLB1916/1892free untouched; all own numeric/compile/audit containers stopped.
No new E2E/task result, unchanged KV Oct8 08:29:54Z/portfolioOct9 11:17:31Z.
NEW23 prefix draft bc229... external/review pending; agent MA0aff in-memory
103 software tests only, no canonical/bootstrap/NPU/serving authority.
KIVI writer/allocator/COW preparation and a non-timing protected-churn monitor
continue in parallel; only MAIN admits devices. Push still auth-pending.

## Copy-only trace v2 — 2026-10-07 12:05Z

Read KVBUFFER_COPY_ONLY_TRACE_20261007.md first. MA0ad4 v1 real compile
narrowing failure retained. NEW v2 source82adc9f/manifest176e585c has37software
checks and actual MA0ae9 no-device compile/load/Meta2+12; MA0af9 independent
receipt/source80/release checks passed. This is not NPU/matrix/service PASS.
MA0afa is LIVE once-only physical6 eager+graph copy-only diagnostic; POLL its
handle, never duplicate launch. SO76ed09c7/builddd10951c/meta4271324b exact.
8GiB1CPU+8GiB reserve/600s+cleanup/fixed KV cutoff preserved.
MA0abb canary abort was outside0–3 HYPIC startup; candidate never dispatched.
Original B16 graph37 failure/64sources/77b4 gates remain unchanged.
RAM actual~59.7GiB at11:56 during outside model; pool1916/1892free is not RAM.
No outside stop, HugeTLB resize or material deletion. No new E2E/task result.
Git local source stages remain publication-pending; no new usable acceptance.

## Selected-card B16 diagnostic — 2026-10-07 11:29Z

Read KVBUFFER_B16_LEASE6_DIAGNOSTIC_20261007.md first. MA0a8a actual v1
canary-resource abort is retained; candidate never started. MA0aa0 failed
BEFORE staging because physical4 attribution was wrong. Actual MA0ab3 original
SHA-verified SMI rows show outside1155242 on physical5 and own1150426 on6.
No outside task stopped. NEW lease6 host804ec... changes only non-timing lease,
not original gates/source64/77b4/replay86cd69; MA0a9c same-image7tests/defaultCLI
and source checks passed. MAIN source review/once-only NPU dispatch is next;
no B16 diagnostic result yet. 600s/8GiB1CPU+8GiB reserve/fixedKV cutoff retained.
Latest memory~79.9GiB ordinary, HugeTLB1916GiB reserved/1892GiB pool-free;
135 related containers stopped. OVS/HugeTLB/protected0–3 untouched.
Formal TP4/timing still requires4–7 exclusive; fullmodel72GiB gate unchanged.
No new E2E/task result or usable non-HYPIC acceptance. Git local stages remain
publication-pending (missing auth), not remotely pushed.

## B16 saved-failure diagnostic preparation — 2026-10-07 11:03Z

Read KVBUFFER_B16_SAVED_FAILURE_DIAGNOSTIC_20261007.md first.
B1 actual child640 steps/74 PID proofs independently checked (MA0a79/MA0a7e),
old MA0a5f parent remains failed. B16 MA0a60 graph0step37 actual output
.00304878>.00303; full raw/original operation and release preserved externally.
NEW4 diagnostic is source-reviewed/applied; MA0a83 actual17stdlib and MA0a85
actual image660 no-device CLI/raw-format pass. Saved BF16 active output has3
bit differences, maximumoneULP; that is not tensor/E2E/task acceptance.
Next fresh physical6->logical0 single saved-step eager+graph reproduction/history
branch,8GiB1CPU+8GiB reserve,600s bound; no unchanged full-matrix retry.
No NPU diagnostic launched yet. Source64/SO/numerical gates untouched.
Transient physical4 PIDs disappeared before attribution; no outside job stopped.
HugeTLB/OVS/protected0–3 untouched; ordinary RAM still~77.5GiB last sample.
Current c388 local checkpoint push remains GitHub-auth blocked (normal128);
no fake remote publication. KV/portfolio fixed deadlines/fullmodel72GiB unchanged.
No new formal performance/task result or usable non-HYPIC acceptance.


## Complete-matrix source preflight — 2026-10-07 10:27Z

Read KVBUFFER_FULL_MATRIX_PREFLIGHT_20261007.md first. MAIN MA0a29 actual17
software/default-OFF/source checks and MA0a38 actual23 producer checks passed.
MA0a33 actual immutable-image NO-device Meta14 passed/source70 unchanged;
this is NOT numerical/graph/model/E2E/task proof. NEW7+NEW4 sources are applied
and reviewed; originalsource64/SO/numerical gates remain frozen.
Next fresh summed24GiB/4CPU/18GiB JOINT and actual B1 physical5/B16 physical6
full160eager+3graph640steps each, then actualmiddle/service consumers.
MA0a44 all identified own124 containers stopped/Pid0/noExec; RAM~80.1GiB.
HugeTLB/OVS/protected0–3 untouched. DAMP is closed37/64 at its timegate;
KV Oct8 08:29:54Z/portfolio Oct9 11:17:31Z and fullmodel72GiB remain fixed.
No new throughput/task result or usable non-HYPIC acceptance is claimed.

## Actual saved-step native-order checkpoint — 2026-10-07 10:00Z

Read KVBUFFER_SAVED_STEP_NATIVE_ORDER_RESULT_20261007.md before older notes.
MA09d4 actual NPU terminal0/102.664s; MA09fb independent immutable readback0.
Old saved B1 failure byte-reproduced and remains failed. NEW same-input output
error0/state1.145579e-7, original gates unchanged. This is SINGLE eager step,
not fullmatrix/graph/serving/E2E/task PASS. Owna869... stopped/retained/Pid0/
noExec/noOOM confirmed MA09ee. Next NEW retention-safe summed-budget full
B1/5+B16/6 producer and actual complete gate, then middle/service consumers.
Outside HYPIC0–3 restarted (~18GiB); ordinaryRAM~63.7GiB. Keep it/protected0–3/
HugeTLB untouched, unchanged72GiB full-model floor; small numeric budget24GiB
may proceed after freshcheck. KV/portfolio cutoffs unchanged; no new speedup.
MA09eb missing ss inventory and MA09fc fetch timeout remain historical errors.

## Current pre-device source checkpoint — 2026-10-07 09:45Z

Read the current-source-binding section of KVBUFFER_NATIVE_ORDER_NO_DEVICE_20261007.md.
MA099c original cached whitespace failure is preserved, not a committed stage.
NEW oracle EOF-only fix/current manifest508ff.../replaybf83... leaves all old49
and seven compiled sources unchanged. Reuse MA0993 real build77b4.../ff4c...;
MA09c0 actual refreshed Meta fb765... and MA09c1 software31/default-OFF pass.
NEW source-bound host_run.py only prepares physical5 saved-step admission;
no new numerical/graph/service/E2E/task PASS. Source/Git stage must be validated.
Ordinary RAM~80GiB; own no-device worker stopped; HugeTLB/protected0–3 untouched.
KV cutoffOct8 08:29:54Z and portfolioOct9 11:17:31Z remain fixed.

## Current native-order checkpoint — 2026-10-07 09:29Z

Read KVBUFFER_NATIVE_ORDER_NO_DEVICE_20261007.md first. MAIN applied NEW
native_order_v2+split_gate_v2 without changing old49/bridge60/raw failures.
MA0993 actual no-device build/export and MA0997 actual load/schema/Meta passed;
owned no-device container stopped/Pid0/noExec/noOOM. No new numerical PASS.
NEW saved-step diagnostic landed/defaultOFF; old production must byte-reproduce
the retained B1 failure before any new candidate call. Original gates unchanged.
Ordinary RAM recovered to~80GiB; the prior outside0–3 job is no longer running.
Who stopped it was not checked. MAIN did not resize HugeTLB or stop that job.
The earlier HugeTLB1892GiB pool-free observation is not ordinary freeRAM.
Next fresh physical5/source/canary admission and one saved-step NPU diagnostic.
KV cutoffOct8 08:29:54Z/portfolioOct9 11:17:31Z/fullmodel72GiB unchanged.
No accepted non-HYPIC result; DAMP37/64 time-gated inconclusive remains closed.

## Current terminal checkpoint — 2026-10-07 08:52Z

Read KVBUFFER_FIRST_FAILURES_AND_DAMP_CLOSEOUT_20261007.md before older live
notes. DAMP's fixed08:48:03Z clock has ended: current deployment is no-go/
inconclusive at the time gate,37/64 complete, not paper-wide rejection.
KVBuffer MA0924/0925 are actual completed exit1, both owned containers stopped
and retained. B1 active output exceeds0.00303; B16 finite failure is attributed
to three NaNs only in undefined native inactive padding, NOT candidate/state.
NEW oracle/readout repair is pending; old failure is never relabelled PASS.
NEW6 middle-service bridge is applied and MAIN MA0933 software14/source60/
default-OFF checks passed, but full middle/service/E2E/task is NOT admitted.
KIVI NEW7 software draft delivered for review; Ada-KV preparation continues.
Three agents plus MAIN are the actual four slots; not all papers are ready.
Cross-paper cards4–7 remain serial. KV cutoffOct8 08:29:54Z and portfolio
Oct9 11:17:31Z unchanged; protect0–3 and full-model72GiB admission.

## Actual successor dispatch — 2026-10-07 08:33Z

MA0921 actually completed exit0: prepared JOINT SHA
716dbfd26f417e3d0b7958d3c85ea69b38e1f8a17348745868579ab8d8b59744
at /cache/cch/qwen36-kvbuffer-parallel-20261006/split-dispatch-native-20261007-0830/JOINT.json.
Two distinct actual MAIN operations now exist: MA0924 B1 physical5,
MA0925 B16 physical6. Each phase5400s; outer6200s includes setup/cleanup.
Latest bounded operation_get at08:34:28Z showed both running. Do not
restart, invent terminal authority or call early report existence PASS.
Actual gate PID bindings were observed (B1 3914016, B16 3915626); current
status must be re-read. Only one paper uses the lane; physical4/7 are not
filled with dummy work. After both valid original arm terminals, consume
actual receipts, then admit that paper's full four-card T2..15 matrix.
Middle/service/E2E/task acceptance remains pending; draft is not applied.

## Serial paper admission and actual environmental abort — 2026-10-07 08:34Z

User now explicitly chooses parallel preparation for the existing four cards,
with cross-paper NPU validation serialized by MAIN. This overrides older
cross-paper disjoint-card suggestions in this workstream. Within one paper,
its preregistered disjoint numerical shards may still run together; TP4 and
formal paired performance always remain exclusive. No dummy occupancy.

Actual HOST-v4 MA08ed completed exit1 after183.041s: external identity changed.
Frozen monitor compares ONLY sorted external(container-ID,image) tuples, not
transient command names. A new protected0–3 HYPIC container started08:17:04Z;
it is not this workstream's HYPIC rerun. The failed-time snapshot was not
written by the old monitor, so keep the original exception and post-event
facts separate rather than inventing complete failed-time telemetry.
Only own2107504ac3db...94b2c81 was stopped/retained. MAIN MA090e actual inspect
confirms stopped/Pid0/noOOM/noExec, and4–7 no native processes/idle HBM.
Its exit137 is retained controller stop, not an OOM or numeric result.
MA090e ordinary MemAvailable63,802,364KiB (~60.85GiB) is below unchanged
72GiB full-model admission; idle NPU cards do not imply sufficient host RAM.
Protected0–3 and HugeTLB are untouched. No new pre-guard raw/native numeric,
SOURCE_LOCK, service/E2E/quality PASS. DAMP37/64, deadline08:48:03Z unchanged.

Nearest concrete successor is NEW KVBuffer parallel-fold, not an unchanged
negative serial implementation. MAIN MA0918 independently reused actual
MA06a0 original terminal/argv ONLY for release and actual49 source/artifact
closure; MA091e exact signed-input readback/default plan passed. NEW route
formal start08:29:54Z, fixed24h deadlineOct8 08:29:54Z; phase5400s/arm is a
conservative cap, NOT a measured completion estimate. Inputs are external
/cache/cch/qwen36-kvbuffer-parallel-20261006/kvbuffer-parallel-MAIN-inputs-20261007-0830.json
SHA d6da7990bb983c40859754836f14078ae43ce228dde0079367aaa135d8a9e29e.
MA0921 fresh prepare-joint was dispatched; this note is not its terminal,
canary/numeric PASS or a fabricated future run-arm authority.

Three actual preparers now cover rolling paper groups, not fifteen concurrent
agents or fifteen ready packets: KVBuffer bridge delivered NEW6 Git-external
draft (MA0917 software-only tests; MAIN review/application pending), then
DeltaLog/SparsePrefix/DASC; Ada-KV then Quest/SparQ/Self-Indexing/Kascade; KIVI
then SKVQ/KVarN/FFD/QQQ-W4A16. Safe unimplemented/source-only ideas remain
preparing. Final2048 task-runner source identity is an explicit remaining
closure item, not a newly invented scorer. Read current per-paper queue and
maintainer portfolio-preparation-and-serial-admission reference.

## HOST-only repair and broader preparation — 2026-10-07 08:11Z

Actual MA08be stopped PRE-NPU at previous C1 mounts differ; no model log or
before-guard raw exists. MAIN08c6 later allfields ordered+multiset matched,
so the original failed-time cause is unknown, not proved ordering. Retain
the original failure, not paper no-go. MAIN reviewed/applied NEW HOST-v4
four files: exact duplicate-preserving allfields multiset and raw arrays
before predicates; frozen v3 runtime/guards/math unchanged. MAIN MA08db
actual8 landed stdlib guards/defaultCLI/source chain/MST20 PASS and real
v3 preflight SHA checked. This is preparation, NOT new numerical acceptance.

HOST-v4 caps the same OFF-A/OFF-B/ON33 full protocol at20min including90s
cleanup, bounded further by unchanged08:48:03Z. Fresh actual admission still
required; no SOURCE_LOCK/calibrated192/service/performance/task proof.
Read PRE_CARD_PORTFOLIO_QUEUE_20261007.md: user's breadth correction rotates
two preparers to Ada-KV and KIVI while KVBuffer exact consumer/service code is
prepared. Earlier queue labels are not proof fifteen packets were ready.
No HYPIC rerun, original runtime edits, threshold change or deadline reset.


## NEW pre-guard packet actually preflighted — 2026-10-07 07:56Z

MAIN applied/reviewed fixed_admission_capture_v3 NEW7 files, revision2.
It adds independent exclusive/fsync pre-guard evidence, not a guard/math
change. TP rank/world is resolved at actual forward like frozen v2, not
premature plugin startup. MAIN MA08b2 actual landed13 software tests,
lazy-rank source check, real defaultCLI and immutable-image no-device13 tests
all passed. MA08b9 verifies actual source-bound preflight and exact no-device
41fdb10a...9d4acf stopped/Pid0/noOOM/nodevices/retained. No new NPU pass yet.
Original8b2 terminal is saved outside Git; read V3_PRE_GUARD_PREFLIGHT_20261007.md.

The prior OFF-A failure and unknown field remain unresolved until actual v3
values exist. No unchanged v2 retry or SOURCE_LOCK/final192/service/E2E/task
claim. Next MAIN normal checkpoint, fresh exclusive4–7 admission and one
bounded v3 actual native diagnostic before unchanged08:48:03Z cutoff.
KVBuffer actual state limit is2e-6/output.00303, not copied DAMP1e-5;
the old doc error is corrected from MAIN actual frozen-source grep.
Parallel successor prep also audits trueT report→B1/B16 consumer→service
interfaces and optional equivalent CPU metric caching; these are pending,
not device/performance proofs. Queue and protected0–3 remain unchanged.

## Actual first native failure and executable successor — 2026-10-07 07:45Z

Read NATIVE_C1_FAILURE_AND_KV_SUCCESSOR_20261007.md before earlier ready/live
notes. C1 v2 ran real TP4 native model OFF-A, then child exit1 at
v2_observer.py:169 fixed shape/time admission guard. OFF-B/ON did not run.
All four events files are0B; actual mismatching field is unknown. This is an
observer/protocol failure before native-binding/recurrence evidence, not
compressed-state numeric failure, paper no-go or performance/accuracy result.
Do not replay v2 unchanged or relax its guard. Prepare NEW pre-guard raw
evidence only, retaining frozen v2 bytes and original native exception.

MAIN MA0874 actually inspected owned2e3f31a6...33f0c stopped/Pid0/noOOM and
physical4–7 released. That07:34Z snapshot is not future admission. Later
MA0862 RPC poll is aged/not_found, NOT an original terminal; real child receipt,
original stderr and exact release prove the scoped model failure.

NEW KVBuffer host-job-cleanup adapter2 files are applied; MAIN MA0876 actual
source54/defaultOFF pass, old Meta14 reused by immutable Ref. MAIN signed
formal start/resources/identity and actual NPU56cases/8960steps remain pending.
Queue DAMP -> KVBuffer FP32parallelfold -> groupedAdaKV; no usable new
non-HYPIC technique yet. DefaultOFF, tensor gates, protected0–3, DAMP
08:48:03Z and portfolioOct9 11:17:31Z cutoffs remain unchanged.

## NEW model-entry repair applied — 2026-10-07 07:27Z

fixed_admission_capture_v2 NEW10 files applied; MAIN MA083c8 regressions,
real defaultCLI and MST20 pass. Original52/frozen v1 unchanged. Correct count
is machine-checked37/64 complete and27 missing; no aggregate acceptance.
Real immutable-image no-device RESULT is no_device_preflight_pass at
/cache/cch/qwen36-damp-20261006/fixed-admission-no-device-v2/RESULT.json.
Launch RPC timed out without handle; actual PID/output checked, never restarted.
Next exact owned release/fresh admission then exclusiveTP4 OFF-A/OFF-B/ON
short native forward. No new throughput/task results. V2 retains2700s phase,
72GiB admission/all numerical gates; absolute DAMP08:48:03Z and portfolio
Oct9 11:17:31Z remain unchanged; do not launch past cutoff.

## Actual release and prepared successor state — 2026-10-07 07:05Z

Read PREPARED_SUCCESSORS_20261007.md before older live notes.
MA070e reached the unchanged phase timeout. Actual four owned containers are
stopped/retained/Pid0; final reports contain37/64 genuinely complete cases,
not fullmatrix PASS. Correct FAILURE/STOP/POST paths are run-root/launch/.
Its old AWMCP handle is not_found/aged; never fabricate original parent terminal.
Current6 source tools were applied and MAIN MA077b183 stdlib+MST20 passed;
original52 unchanged and retained-source SHA/actual stops verified MA07f3.
NEW completion and KVBuffer launchers are defaultOFF/preparation, not admitted.
Full-model v1 has a proved OFF binding seam and stale release/peak gaps; NEWv2
repair is being prepared, don't run v1 unchanged. Fresh06:55Z cards4–7 idle and
ordinaryRAM~80GiB; recheck before new load. Protect0–3 despite their currentidle.
DAMP08:48:03Z and portfolioOct9 11:17:31Z cutoffs/queue/quality goals unchanged.

## Verified device-independent preparation — 2026-10-06 20:57Z

Checkpoint291dbeb is normally pushed/exact-remote-verified. Read the newest
section of KVBUFFER_IMAGE_AND_SERVICE_PREPARATION_20261006.md:
MA075b actual fresh-export image consumer11/NEW5 hashes/all49/realCLI/source
freeze/four trueT2–15 audit commands passed; old69/API help reused by raw SHA.
MA0762 actual library/schema14 positive Meta+nonalias/source-after passed.
Exact own no-device containers5e3a.../403baa... stopped and retained, noOOM.
This is device-independent preparation only, not numeric/graph/model/E2E PASS.
Actual middle-T MAIN identity/launch/cleanup/raw report packet remains pending.

Only live NPU handle is MA070e. OriginalMA0766 at20:55:48Z observes29/64 completed
cases/4640 feedback steps and zero failed recorded checks; actual physical4–7
Python owners and protected0–3 unchanged. Full aggregate/source-after/release
pending. OrdinaryMemAvailable56926868KiB below unchanged72GiB model floor.
Do not duplicate the live operation, refit/retest valid old work or change52
frozen live sources. Cutoffs/queue/final performance+task gates remain unchanged.

## Preparation and live progress — 2026-10-06 20:50Z

MA070e remains the only live numerical handle. OriginalMA0749 at20:46:19Z
proves24/64 completed cases,3840 feedback steps,24 native anchors and zero
failed recorded checks; full aggregate/source-after/cleanup remain pending.
Protected0–3 PIDs unchanged, MemAvailable57166256KiB below72GiB model floor.
Do not relaunch or change frozen liveDAMP52 sources.

Read KVBUFFER_IMAGE_AND_SERVICE_PREPARATION_20261006.md. MA0729 actual image
child69 tests/sixCLI/13API flags/49source checks passed, but parentexit1 from
incorrect plugin grouping is retained. MA0734 narrow real grouped inventory
and original-stream verification exited0 without rerunning valid work.
NEW split service consumer/launcher MAIN11 software checks passed/defaultOFF.
TrueT2–15 driver is added/reviewed; its real identity producer/image Meta/mount
packet remains pending. No KVBuffer numerical/model/E2E/task PASS or formal
timer start. Queue remains DAMP -> KVBuffer parallelfold -> groupedAdaKV.
The preparation rule is implemented; do not describe a partial packet as ready.
Individual/portfolio cutoffs unchanged; no usable accepted non-HYPIC result.

## Actual current state — 2026-10-06 20:30Z

MA070e selected_row_bal_v1 is the ONLY live numerical operation; poll that
handle, never duplicate it. MA0712 at20:24:42Z observes24 native anchors,
11 completed cases/1760 feedback steps, zero failed recorded checks and actual
Python PIDs1542060/1542117/1542185/1542244 on physical4–7. Full64×160 aggregate,
source-after and exact-owned stop/retain/release are still pending.
Protected0–3 workers174886/174890/174892/174896 remain unchanged.
Fresh ordinaryRAM is not a proven full-model admission; raw
MemAvailable57690864KiB from MA0712, below unchanged72GiB model floor.

MAIN MA0713 actually passed69 KVBuffer stdlib preparation checks and all49
source pins. Read KVBUFFER_READY_BEFORE_RESOURCE_20261006.md: old service
rejects the NEW split prerequisite schema, extra actual Python/runtime budget
evidence is not consumed by the old bridge, and original host absolute Refs
need explicit image RO mounts. A NEW thin consumer/launcher is preparation,
not current PASS; actual split jobs and model/E2E/task results remain absent.
This coherent checkpoint publishes reviewed service11/split5/bridge4/dispatch5;
unrelated drafts remain excluded. Preserve frozen liveDAMP52 sources.
Individual and portfolio deadlines unchanged; no newly usable non-HYPIC result.

## Ready-before-resource actual image checkpoint — 2026-10-06 19:30Z

Current branch work/qwen36-damp-ascend-20261006 HEAD5291d1c22dde59826cba64a562fc7e9586f216b5
was normally pushed and exact remote-verified by MAIN MA06dd. It contains the
reviewed fixed_admission_capture_v1 14-file packet and two prelaunch evidence
documents; other assembly/KVBuffer/new-reference drafts are not included.
Read FIXED_ADMISSION_SAME_IMAGE_PREFLIGHT_20261006.md and the committed
KVBUFFER_PRELAUNCH_AUDIT_20261006.md before treating an old ready label as final.

MA06d1 actual same-image NO-device preflight ended0; MA06d5 independently read
48/48 target CPython3.12 checks, unique plugin entrypoint/source hashes and
exact owned344b2ed169cfeb7b93c00fe6750bbf4e1aa64878fdda1f43b398c9aa4abaec89
stopped/retained/PID0/noOOM/no devices. Original terminal SHA5be667ac33269604bfeaae93e5dd7197cd6dc68445f3aeb1b26abbaae906edb4;
packet manifest SHAa685970e567b629016470f9a821e97ceb9007404f9a3065615715ce1c0f51aae.
This is source/preparation evidence only: no native frame, model parity,
SOURCE_LOCK, final192, service, throughput or task quality PASS.

MA06a0 remains the existing allT handle, not a command to relaunch. The19:23
actual preflight resource snapshot still saw all four exact owned shards.
At19:19:11Z MA06cc observed800/640/513/399 feedback rows of2560 per card,
six native split anchors each and no failed reported checks. Full aggregate is
pending. Whole-state row transfers and repeated cumulative JSON writes create
budget risk; approximately19:47:27Z is the frozen global3600sec phase limit,
not a promise of completion. Do not change live sources, timeout or matrix.
Prepared NEW local-slot reference has no NPU equivalence yet. On real terminal
retain original tool bytes, verify exact stopped cards, then freshly admit the
smallest evidence-backed successor. Protected0–3 are never stopped or reclaimed.
The model diagnostic still requires actual prior terminal/release and72GiB
ordinary RAM, not just idle cards; MA06d1 only met the separate42GiB preflight
budget. Original DAMP/portfolio deadlines and defaultOFF remain unchanged.

## Active four-card correctness dispatch — 2026-10-06 18:49Z

MAIN MA069f committed the reviewed18-file pre-card package as
3d072488eaa80e038961db4d32a126bfc5908e3f; MST20 and exact staged whitespace
passed. MA06a1 normal-pushed this branch and fresh ls-remote verified that HEAD.
Push RESULT SHA5b4c2a42d9d435a326ffcee3a49ba6e35f5803c951a93adfe8c6958c8eecf847.
MA06a0 is the single live independent_v1 dispatch, original peer MA/direct.
Use operation_get for this handle; do not start the command again. Root:
/cache/cch/qwen36-damp-20261006/allT-dispatch-independent_v1.
MA06a2 actually observed all four gate reports RUNNING, native split-anchor
artifacts/checks underway, fresh live admission and all four canaries retained.
Exact-owned nonprivileged single-card IDs: physical4=644e483333a636130b1310c15f8f694187331391a3d8df0f40ab36051b9a21db;
physical5=d4abaa82dea94ba3132faf33e355de88157787d57d61611e6a28be335b1f30b4;
physical6=305f493062816e210a135c509b5cdebf7571074c898b18db319e2de99c6ff24f;
physical7=5deeeaa5aa9e78ba165ecf5250b8ee8b85b1feb4f30c58eb392e8c5758db7517.
Each maps its physical card to logical0,1CPU/8GiB, no network/no privileged.
AllT new7/reused34/selected5/sourcepreflight4 remain frozen until actual
terminal and exact-owned release proof. No other NPU launch during this run.
Preparers continue NEW fixed-admission diagnosis and downstream evidence DAG.
No numerical aggregate PASS, SOURCE_LOCK, final192, service, E2E throughput or
task accuracy has been established by this running stage. Deadlines unchanged.

## Executable pre-card readiness — 2026-10-06 18:38Z

MAIN fully reviewed NEW independent_allT_dispatch_v1 seven files and selected
source_preflight_v1 four files. MA0690 actual20+15 software tests/defaultOFF
passed; RESULT SHA15405843826671168920be93568eadefdb056e6de039740ed2829cb214440856.
MA0695 derived its NO-device container from the real planned mount/argv set,
passed exact-image9compiled/20runtime/allT source-only admission and stopped
retained exact437969517fce1b2401c2b42daaab71fbcc1fe7b2d7f797fceefef3954cffbdb5.
RESULT SHA88918204c656cbdf7a4ddd4c304654bec52b86aef5c3bb078937ecc1a761a4e1.
The NEW allT PACKET SHA is f182a72c5cea43bc5e12b48751d6d8c51c96050145d349c3e0b90ee0d0b6d89a.
It admits a forthcoming independent restricted trueT1-16 shared-arena/graph
matrix only after fresh MAIN resources/canaries and six actual native B16-vs-
16xB1 anchors per shard. No calibration SOURCE_LOCK is needed for synthetic
identity/power2 correctness. No NPU shard has launched at this checkpoint.

Exact-image CPU fixture and Torch wrapper proof passed MA0691. Actual canonical
GDN import without driver failed missinglibHAL; driverRO successor MA0695
reached Triton get_arch and failed without devices. Dynamic native alias remains
PENDING real device proof; no mocked SoC, relaxed source SHA or unwrapped call.
Preserve both failures. MAIN's auxiliary source-audit v1/v2 also failed missing
parser slots/config mount; v3 retained them and derived the complete filesystem
contract from the actual intended launch, not another partial hand-built list.
Native-only import failure does not block this separate allT torch.ops matrix.

CAPTURE_PARITY_SOURCE_AUDIT_20261006.md/json is reviewed: original ON native
admission1->4/1->2->4 is observed; OFF shapes unknown. C1/1024/33 OFF/OFF/ON
with a common observer is NEW preparation, NOT implemented/launchable yet,
not fullcalibration. FullMA0455 remains failed; no final192/service/E2E/task
acceptance. Physical0-3 now run external quality container eeb65fd2..., never
touch; re-prove identities. Current4-7 are idle in MA0687, not a future lease.
Fixed DAMP/portfolio deadlines remain unchanged. MAIN next admits useful
allT4shards; preparers keep published live dependencies frozen and prepare
fixture/callable successors and fixed-admission diagnostics in distinct scopes.

## Latest terminal/resource state — 2026-10-06 18:20Z

Read NATIVE_SOURCE_GATE_FAILURE_20261006.md/json first. MA0674 is now completed
exit1 before native math (decorated-callable source hash, zero cases/checks);
MA0670 failed the P1 noncontiguous fixture. Both exact owned containers are
stopped retained, protected0–3 unchanged; NO own NPU load. Do not treat older
live notes as current or replay unchanged failed commands. MAIN retained both
original operation JSON and reports. Source/fixture successors and independent
trueT/allP dispatchers are being prepared; no component/service/E2E/task PASS.
Preparation/earlier failure checkpoint f63aebbb was normal pushed and remote
verified. Its then-live native note is historical, superseded by this section.

## Latest actual NPU attempt — 2026-10-06 18:14Z

Read SELECTED_PREFILL_NPU_FIRST_ATTEMPT_20261006.md/json before old live-capture
or prelaunch notes. MA0670 now actual terminal exit1 on host_noncontiguous7
negative; actual card4/runtime/SO/canary were established but zero packing cases
completed. Suspected P1 singleton fixture semantics need proof, not gate waiver.
Owned05470975 container stopped retained; original terminal/report preserved.
Distinct native_feedback MA0674 is live on physical7, run native-repair-v2,
packet06457ede immutable; no PASS/E2E/accuracy claim. Calibration remains FAILED.
MAIN independently reviewed selected terminal repair and43 tests MA066f.
NEW allT/reference seam and allP/shared packets remain preparation only.

## Prelaunch successor checkpoint — 2026-10-06 17:47Z

Read PRELAUNCH_SUCCESSOR_CHECKPOINT_20261006.md and its SOURCE_SCOPE JSON.
MAIN MA061a16 and MA063639 software/default CLI/source checks passed; no NPU
or service/E2E acceptance. Original tool authority/allP parent+validator and
coherent assembly transitive publication remain pending. MA0455 still live;
MA063a17:45:07Z observed32/36 x4096 with all ranks advancing, no finalized
SOURCE_LOCK/RESULT. No competing NPU load. CPU oracle cost and symmetric
monitor compatibility now explicitly budget successor scheduling. Cutoffs
and physical0–3 protection unchanged; existing OFF36 is reused.


Activated 2026-10-06T08:48:03Z; hard deadline 2026-10-07T08:48:03Z.
Status: active DAMP plugin migration; no performance/accuracy result.

## Capture closed FAILED and successor guard repair — 2026-10-06 18:03Z

Read CAPTURE_CLOSURE_FAILURE_20261006.md/json before older active-capture notes.
MA0455 now terminal exit1: ON36x4096 child completed0 but OFF/ON token identity
failed (29 divergent,7 identical; prompts all equal). No legal SOURCE_LOCK;
full192 fitting/allT calibration-dependent dispatch remains pending.
MA0656 freshly proves exact owned b6e exited/Pid0, stopped and retained.
MA0658 successor failed before mkdir/Docker/NPU: real nonzero AWMCP error
was incorrectly rejected by reused terminal helper. Repair NEW selected wrapper,
direct-replay ORIGINAL terminal JSON, retest/freeze/MAIN-review, then fresh run.
Do not change old helpers/oracles or repeat unchanged failures. Independent
selected/native components do not require capture success; joint admission
still needs symmetric monitors and fresh disjoint resource bounds.
db4c999 was normal-pushed and exact remote hash read-verified by MA064c.
No compressed-candidate E2E/task result or final acceptance is claimed.


## Device-ready execution packet checkpoint — 2026-10-06 17:20Z

Read DEVICE_READY_EXECUTION_CHECKPOINT_20261006.md and
DEVICE_READY_EXECUTION_SOURCE_SCOPE.json for MAIN-reviewed8-source publication.
Float dispatcher MA05e5 independently16 stdlib/default-dry/actual closure PASS;
selected admission MA05df independently24 stdlib PASS. MA05e6 readonly stopped
image-native binary copy and full SYNTHETIC validator fixture PASS are offline
proof only, not NPU authority or loaded maps. Pre-mkdir primary-error masking
was repaired in NEW wrapper only; frozen gates/math/thresholds remain unchanged.
MA0455 still owns exclusive TP4. MA05cf17:06:23Z observes24/36 x4096 completed,
four ranks advancing, no final source-lock/result then. No new E2E/task result.
New assembly/selected dispatcher/final integration drafts are excluded pending
coherent full review. Actual termination/owned stop + new joint admission are
required before any new NPU matrix; original cutoffs/0–3 protection unchanged.

## Native-seam preparation checkpoint — 2026-10-06 16:56Z

Read NATIVE_SEAM_READINESS_CHECKPOINT_20261006.md and
NATIVE_SEAM_READY_SOURCE_SCOPE.json for the reviewed15-file publication.
Selected gate MA05b0 independent20 stdlib/default-OFF/actual receipt+SO/source
checks pass; observer MA0583 independent31 software checks pass. Neither ran
NPU or establishes serving/performance. Two leave-evidence bugs were narrowly
corrected; original hashes/history, thresholds and frozen binaries stay intact.
New runtime7ea60a45…; MAIN software RESULTce10ed83… . Actual initializer snapshot
MA05ac manifestc1a766ac… closes requested source order only, not execution.
MA0455 still owns exclusive TP4; MA059c16:51Z observes20/36 x4096 completed,
all rank events advancing. Full source-lock/fitting/final gates still pending.
Original cutoffs unchanged;0–3 remain protected. NEW service/dispatcher/
admission and older final-plan drafts are not silently part of this checkpoint.


## Prefill/compiler readiness checkpoint — 2026-10-06 16:29Z

Read PREFILL_READINESS_CHECKPOINT_20261006.md and
PREFILL_READY_SOURCE_SCOPE.json for the new56-file source boundary (51new,
5already tracked), actual no-device builds and pending device admission.
Float probe MA0526 and selected prefill MA053d actually compiled/exported/
loaded/schema/Meta passed with no NPU; selected Meta32+/44- is not numerical
acceptance. Continuous-core/cache MAIN51 contracts passed MA054e.
Fixed-address supplement is NEW and source-reviewed; MAIN focused96 stdlib
tests all passed MA056a. Its outer CLI verifier made a schema assumption and
failed afterward; the unchanged actual CLI contract passed separately MA0574.
Keep both receipts. No final service/E2E/task claim.

MA0455 still runs exclusive TP4 native ON calibration, and MA0556 at16:29:22Z
observes16/36 completed4096-token TRAIN clients (superseding earlier8/36).
No full SOURCE_LOCK/RESULT or192 plans yet. Keep OFF36, exact parent ID and
all original failures unchanged. Physical0–3 remain protected; cutoffs unchanged.
After success, persist actual terminal receipt, fresh canary and joint40GiB/
quota4 (or44GiB/quota6 with optional fit) checks before disjoint all-T shards.
New observer/selected device-gate/final-admission drafts remain unstaged.

## Latest readiness checkpoint — 2026-10-06

Read READINESS_CHECKPOINT_20261006.md and READY_SOURCE_SCOPE.json for exact
source/publication boundary, actual no-device evidence and successor commands.
MA0455 remains the only live TP4 NPU job; MA04fe at15:55:46Z observes8/36 ON
completed4096-token TRAIN clients, no capture_failed, with source28 unchanged.
No SOURCE_LOCK, fitted192 plans, candidate service, performance or task result
exists yet. Protected0-3 remain untouched and per-paper/portfolio cutoffs do not reset.

MAIN independently passed97 current software contracts and actual default CLIs
MA04fd. Real CPU import/CLI canary MA04ed passed with NO devices,4GiB/quota2;
MA04e8 quota8 create failure is retained, no container was created in that arm.
Actual Docker capacity7 was observed then, not assumed forever. New all-T
shards use quota1 each; joint optional fitting requires6 CPU quota and44GiB
ordinary RAM, not separate40/12GiB checks. Current ordinary available RAM is
below40GiB, so future cards being idle would not itself admit four shards.

Prior4e8dd78c WAS normally pushed and exact remote branch verified MA04a9;
the older15:18Z push-failed paragraph is superseded history.
This checkpoint publishes only reviewed70-file source closure plus governance.
Final/calibrated11 software-pass files remain excluded pending the older
untracked smoke-loader test dependency's coherent publication; never claim
fresh-clone/full numerical/service readiness. Evolving prefill/service/controller
drafts are retained and not silently staged. Current defaults remain OFF.

MA0503 validates20 maintainer skills and bundled skill-creator validation; exact
70 source hashes/staged75-file scope and new-governance whitespace pass.
Full whitespace exits2 only for retained .patch blank context and frozen
MEMORY_BUDGET extra EOF, preserved without changing hashes. No blanket style PASS.


## Latest actual execution / preparation — 2026-10-06 15:18Z

MA0455 is the NEW source-bound ON-only full-TRAIN recovery, freshly RUNNING:
poll exec-0000000000000455 on chicaihong01/ma, never restart/duplicate it.
Container qwen36_damp_full_reference_resume_20261006_v1, ID
b6e2a1510fb809d0913ee214d28cf0df238930eadd1e39189eba54b0d2f9e1f1.
Actual inspection proves nonprivileged physical4/5/6/7 -> logical0/1/2/3 only,
immutable original image, repo/model/driver read-only. Actual model load and
capture have started, superseding the older import-only snapshot. Fresh MA049f
maps only owned workers2796882/2796883/2796884/2796885 to physical4/5/6/7;
HBM26423-26428MiB and instantaneous AICore5-6%, not100% utilization. Each rank
has1152 anchors,1152 fit-RMS snapshots and960 future events, with2876-2889
completed turns. First4 TRAIN requests are live; completed client rows remain0.
This is actual native calibration collection, NOT candidate service/timing/quality.

Audit root: /cache/cch/qwen36-damp-20261006/full-reference-resume-v1-launch.
ON output: /cache/cch/qwen36-damp-20261006/full-reference-resume-v1-on.
Original complete OFF36 x4096 is reused byte/source-locked; original failed
launcher/container stay unchanged. Fresh admission MA0447 had86,736,711,680B
ordinary available RAM, above unchanged64GiB. Subsequent MA049f has53,762,668KiB
available: external HYPIC restarted on protected0-3 by itself. MAIN never stopped
it;0-3 remain out of scope. Retain8GiB runtime reserve, source28 freeze, original
24h deadline and bounded capture timeout. No HugeTLB reclaim, automatic retry,
premature source lock or competing NPU job during live TP4.

NO-device prerequisites now completed (none proves numerical/serving success):
- Arena wrapper-v2 build MA0439 and actual load/schema/Meta MA0470 terminal0.
  SO1c5d433c0a4a13aa5cb4ebacb247c4b7799258e7b5a0f2eea721a3da34083632;
  original receiptc1713f3edec99510b0007a79b770d90f26ad2acff204ce7dc1222edf9f073165;
  Meta reportaaf8fcf9dc7e76c77732cd612e438fe9e0f60d33709866821923320dc25eda2b.
  The original receipt lacked nested CANN identity. MA0470 observed real OPP
  version bytes, command logs and export audit, then generated a separate,
  provenance-bound compatibility projection, leaving original bytes unchanged.
  Use /cache/cch/qwen36-damp-20261006/arena-wrapper-v2-meta-v1/compatibility-receipt-projection.json,
  SHA2663d929fe1e50123454fdb9fc4edcfc193af882dd38c3f0fcee502c756f7cf2.
  MAIN actual shared-gate admission MA047b passed9 compiled/18 runtime bindings
  and8 stdlib tests, with no Torch import/NPU.
- All-batch wrapper-v3 build MA0475 and actual load/schema/Meta MA0489 terminal0.
  SOa802d2584f6342acd198406a94c4a4cb3dd0e9cd6cc360569e58f3f117ac0ade;
  actual receipt a9c8a6824f3f0948d4395eabcc731a0b4e0da6a7f94d6053d3159cf008e23d36;
  Meta report83faf6d19bbadf93217a8559ab85452107a0d0216dfb5ec22bdd3dfc8007502e,
  32 positive/6 negative calls. This is real-T1..16 ABI admission, not a T2-15
  numerical pass. Original fixed-B kernel/numerical helpers remain unchanged.
- MAIN fully reviewed NEW all_batch_gate_v1 seven files. MA049f passed11 stdlib
  tests and actual build/source receipt admission9 compiled/20 runtime sources.
  Four disjoint physical shards cover actualT1-4/5-8/9-12/13-16,64 restricted
  SR/layout cases; no fake token padding. Runtime manifestSHA
  1755f39069b18b10aaabfb7ff341e6879ba741af3cbb72703b64ffe1070f38d5.
  These source-only checks are NOT NPU, general-SR, final192 plans or service.
  NEW no-device full runner Meta preflight MA04a0 is terminal0/retained:
  actual32 positive/46 negative checks passed, reportSHA
  131824824ae447f6c26bb53abf49c01a418f08bd30738c2d24f7c55a5cd0ccd0,
  at /cache/cch/qwen36-damp-20261006/all-batch-gate-v1-preflight-v1/report.json.
  This tests the exact runner admission before scarce-device launch; no NPU.
- NEW KVBuffer split5/6 and DAMP shared arena4/7 packets are prepared/queued,
  not launched; all-T correctness is an alternative exclusive queue, not an
  additional simultaneous all-card load. MAIN must still finish actual parent
  launch commands, native binding and fresh physical/aggregate resource proof.
- Parallel agents prepare calibrated192-plan admission/final-plan numerical
  runner and the real all-T service receiver/allocator seams. Do not relabel
  integration-smoke plans as calibrated serving plans. Source drafts and
  no-device passes cannot make the service ready.

The human's ready-before-resource rule is now in the maintained
ascend-inference-tuning-loop/SKILL.md; MA047b validates20 skills and the focused
three-file whitespace check. Recheck goals/deadlines at every terminal stage.
The ready queue requires actual schema/receipt/CLI/import admission before cards;
observe terminal exit and retain/release only owned resources before successor
dispatch. Independent numerical shards may overlap on disjoint cards; TP4
model/calibration and every formal timing/profiling run remain exclusive.
No new E2E throughput/TTFT/TPOT or LongBench-v2/GSM8K result exists.
The separate NEW service_all_batch_v2 draft was applied, not reviewed/admitted:
mixed/continuation rejects and CPU prefill importer make it diagnostic-only,
NOT ready for the formal C16 workload. Explicit real192/allT gates are pending.
Local HEAD580b6e0 was one commit ahead at MA049f; earlier normal push failed
GnuTLS-110/strict-TLS timeout. No successful new push is claimed. Unreviewed
service/calibration draft directories remain excluded from checkpoint scope.

Latest utilization correction supersedes the older graph-running status below:
MA040d ended terminal0 at2026-10-06T14:43:22Z, restricted_graph_metadata_pass.
Four B1/B16 x SR1/power2 cases each completed160 changing steps and8 reset/
identical replays;40 invalid metadata cases also passed. Recorded state/output
metrics0 and no failed guards; reportSHA
58479dfa97ee667b96f428e764f9ace8f63ea8a6c169e37e1fcdbdc0efcfb00e.
This is restricted independent-storage graph evidence, NOT shared-arena/cache/
service/performance/task acceptance. Exact owned container is exited0/retained.
Fresh MAIN snapshot then found4-7 no compute PIDs/AICore0, HBM2859-2864MiB;
protected0-3 still host external HYPIC and must never be touched. Ordinary
MemAvailable65012690944bytes is below the unchanged full-model64GiB admission.

The human identified under-utilization. Read updated SCHEDULING.md: independent
source-reviewed per-card numerical packets may overlap, but TP4 model runs and
every formal timing/profiling run remain exclusive. MAIN owns all launches;
preparers now ready split KVBuffer P1 B1/B16 physical5/6 and the new DAMP shared
arena gate. MAIN reviews/builds arena-wrapper-v2 without devices. None of those
new packets has launched/passed yet. Do not equate assigned cards with utilization.
Local checkpoint580b6e0 exists; normal push failed GnuTLS-110 and a subsequent
strict-TLS connectivity probe timed out before another push. One commit ahead,
not pushed; do not disable TLS/force-push or repeat unchanged network failures.

Latest14:28Z stage overrides older live-status paragraphs below:
native full capture MA0161 is terminal FAILED/stopped/retained. Its off36/36
x4096 outputs completed; ordinary-RAM64GiB admission blocked on before start.
No actual OOM, fitted plans or full source-lock. Preserve off and only resume
missing on under source/config proof; do not repeat off. Protected0-3 now run
external HYPIC workers2058953/2058954/2058955/2058956; never touch them.

Actual NPU4 integer-certificate721cases/37negative and compaction49cases/
5negative passed. New production integer-compaction v3 compiled/exported,
load/Meta passed4positive/44negative calls, and saved-step45 full packed state/
BF16 output repaired bitwise with complete-state error0. Original v4 failure
unchanged; no numerical gate relaxed. Read
projects/damp-ascend/operator/production_integer_compaction_v1/ACTUAL_GATES.md.
The B1/B16 x two restricted variants x160steps matrix MA03c8 ended terminal0:
all640steps, all state/output errors0, full packed bitwise and guards passed.
Report47c6120134ba788ff3e4a40f949aba1de9ae052726745437482a0bcbc3a71444.
Independent reference actual no-device load/schema passed MA03da. General
NPU MA03e5 ended terminal0: six native/reference bitwise anchors and four
synthetic general-positive-FP32 candidate cases,160steps each, all passed;
reported complete/selected state/output errors0. ReportSHA
d4d71a45ae75c36a6ed9f5dc02c23272a1fef44e18f0a62226b4fcb3b35423d8.
NEW restricted graph/metadata MA040d started; poll it rather than relaunch.
Final192 calibrated plans, graph/cache/
service/paired timing/final quality remain missing. Zero new non-HYPIC final
joint-accepted candidates; DAMP and72h deadlines above remain unchanged.

Parallel NEW on-only recovery, KVBuffer service and AdaKV grouped service
drafts remain excluded from this checkpoint until MAIN full review and their
actual prerequisites. Source preparation/software tests are not device success.

Latest 11:17Z checkpoint: read MIGRATION_PREP_RESULT.json. Actual operator v4
compiled/load/schema/Meta PASS is preserved, but restricted native NPU v2 is
FAILED: B1 identity closed-loop packed state was bitwise exact for44 steps;
step45 changed one INT8 code by1, state max-head relative1.3174993668816764e-4
exceeded frozen1e-5. Output, FP16 payload/scales, untouched slots and pointers
passed. Container stopped/retained. Fixture and independent CPU repack bind the
failure to a half-integer boundary. Actual saved-fixture trace v2 supersedes
that CPU FMA hypothesis: updated FP32 state is bitwise native, while vector
Div returned -117.49999237060547 rather than IEEE FP32 -117.5; RNE produced
-117 instead of -118. Target the quantizer division seam, never relax the gate.
General positive-FP32 SR and graph/service correctness remain unproven.

Collector v3 is terminal FAILED/stopped/retained: pure-text MRoPE passed, but
donor-only patching missed the actual Qwen receiver's copied function binding,
observed zero GDN hooks and failed exact48 coverage. A later nested-turn error
was secondary, not the root cause. Source/alias/actual-instance repair is now
in the plugin only. Collector v4 MA exec-0000000000000128 is terminal FAILED,
stopped/retained: both native off/on runs completed, but the original validator
compared external client IDs to internal worker IDs. MAIN's new source-bound
legacy audit MA exec-0000000000000151 passed TP4/all48 layers/anchors/futures
and exact nine-output-token parity. AUDIT.json SHA is
f51cd439a576f44159f2d849b812747838dddeaf445429751966b70d70c8000e.
Original failed validator/raw bytes are unchanged; this proves native collector
smoke only, not compressed recurrence, full calibration or E2E/quality.
New runs observe the original parent-engine add_request return on both arms.
The source-reviewed observer passed12 MAIN software tests. Full capture's native
off arm now has four live source-bound external/internal request identities;
this does not yet prove full capture validation or off/on output parity.

Actual diagnostic trace v1 compiled (MA0148) but failed before kernel launch
on physical4 (MA014f): default4D FP32 output was not physicalND. Original
production binary/state gate remain unchanged. The deployed public
npu_format_cast declaration/export was confirmed without devices (MA0153).
Only the two diagnostic outputs now use that conversion; keep check_tensor.
Trace build-v2 MA0154 and saved-fixture NPU trace MA015d completed PASS;
trace container is stopped/retained. report.json SHA
685e6cf1011d29a4c31f70b254c5192252e1a296717994246a1f5291093ad0b4.
This proves attribution for one immutable failed step only; the original
closed-loop numerical gate remains FAILED. All13 source-body checks pass;
raw report's source_gate_status scalar is stale, not rewritten.
Same-image calibration software19 tests passed (MA0149). Full TRAIN native
capture MA exec-0000000000000161 is RUNNING on physical4-7; poll that same
handle. Native off arm model load/warmup completed; MAIN observed TP worker
PIDs744181/744186/744190/744192 bound to physical4/5/6/7 (MA0179).
Container qwen36_damp_full_capture_tp4_20261006_v1, ID4505fd9eb29e4079768a2b0ea49f2bacd198f77023672bbc297c3c2aa86dd8ff.
36 TRAIN prompts x1024 inputs x4096 reference outputs, batch4, eager,
native off/on. Not formal timing or task evaluation. No full validation,
source lock or fitted plan has passed yet. Collector source remains frozen.
General-SR reference/gate preparation is not NPU proof.

Full TRAIN input builder v3 passed in the same immutable image with NO devices,
isolated pinned PyArrow, exactly36 rows x1024 IDs, fixed4096 reference output,
nine hash-verified TRAIN files and398 disjoint target/context records.
Full manifest file SHA f348e0b0404e2f3a619b986f5c1152427c52f1a3550386ee1f894eafa6986b33.
Five proven template-boundary gaps needed the next unused same-partition TRAIN
reference; no padding, target cuts, author-exact sample claim or eval leakage.
Input readiness is not model calibration. Parallel lanes are integration
real-receiver/media admission, source-bound device trace, and offline generalSR
selector preparation; main owns all NPU/Docker/Git actions.

The previous KIVI closeout and training-free preference were pushed normally
at e63df71 after GitHub HTTPS connectivity recovered. No force push or main
edit occurred. This existing clean target-host checkout is reused on a new
work branch; no ninth worktree is added and all older branches/checkouts are
preserved. Canonical repository remains /opt/host/vnf/austinov/model-tuning-lab.

Primary change: DAMP's offline decay-weighted mixed-precision recurrent-state
storage, not unrelated fusion, MTP, training or distillation. Source is
arXiv 2608.27513v2; no official code link has been verified. Equation-derived
port and project-chosen SR candidate grid must be labeled honestly. Reuse
native Ascend recurrence and existing plugin/operator scaffolds only where
semantics/ABI agree; independently named opt-in code fills the packed-state
update gap if it is proven to exist.

Native source/ABI/reuse audit completed. Nonprivileged physical4->logical0
canary passed. Packing v1 failed FP32 scale bitwise parity; FP16 and INT8
payloads passed. A separate diagnostic isolated1-ULP constant-division lowering.
Revision2 froze an explicit FP32 reciprocal multiply without relaxing gates
and passed packing plus lossless native covariance for batch1/16×160steps.
Full-state max relativeL2 was1.443e-7; max output relativeL2 was3.259e-4.
See STAGE_RESULT.json and PROBE_QA.md: this is NOT compressed recurrence,
graph, service, performance or quality acceptance. Owned gate container is
stopped and retained. Next live collector smoke, remaining quantizer QA and
the genuinely packed recurrent kernel. Collector Agent owns only collector/**;
operator Agent prepares a ready-to-apply source draft, no independent load.
NEXT_KVBUFFER.md preserves another paper's unmet parallel-fold hypothesis;
its preparation has not started its formal24h timer. SCHEDULING.md records
the active30-minute product heartbeat and parallel preparation rules.
Freeze full-precision reference trajectories before selecting any
precision mask. Numerical implementation parity uses the same quantization
algorithm as its oracle; quantized-vs-dense drift is a diagnostic, not the
maintainer's 1% task-accuracy tolerance. Require complete state, untouched
slots, changing inputs, multi-step and graph checks before performance.

The maintained goal remains >=10% fixed-1024 E2E output throughput gain,
TTFT/TPOT separately, and final non-thinking max_tokens=2048 normal-EOS
LongBench-v2/GSM8K. Latest explicit user permits up to 1% E2E task loss:
report both pp and relative loss and also audit the original no-loss target.

At orientation NPU4-7 had no compute PIDs, AICore0 and ~2653 MiB baseline
HBM (card4~2860 after prior gate, still no compute PID/AICore). One external
sleep-only container declares0-7; declaration alone is not
an obstacle. Recheck before every new load. Never stop it without an actual
mapped conflict and applicable narrow authorization. Current collector live
load/phase must be obtained freshly: v2/v3/v4 and trace-v1 are stopped/retained;
trace-build-v2 and saved trace-v2 are stopped/retained. Full-capture-v1 is
currently the owned real TP4 model load. Do not launch a second NPU job.

Artifacts: new non-overwriting /cache/cch/qwen36-damp-20261006 subdirectories;
raw tensors/weights/profiles stay outside Git. Stop and retain only owned
containers after runs. All operation handles must be polled, not relaunched
because an observation times out. Close the current route with scoped
accepted/rejected/failed/inconclusive evidence by its deadline.

## Latest maintainer deadline — 72-hour portfolio closeout

Human instruction observed 2026-10-06T11:17:31Z: finish the existing paper
queue within3 days and deliver at least one usable non-HYPIC technique.
Portfolio cutoff: 2026-10-09T11:17:31Z (14:17:31 Europe/Moscow).
DAMP's earlier individual deadline remains 2026-10-07T08:48:03Z.
Read THREE_DAY_CLOSEOUT.md and SCHEDULING.md. Parallel agents prepare/audit;
MAIN serializes all real NPU4-7 and matched TP4 measurements. A sample,
source/ABI pass or local kernel result does not meet the usable requirement.
No new formal accepted performance/accuracy result exists at this checkpoint.

## 11:33Z live resource and evidence reconciliation

Full-capture MA0161 remains running; native off first four TRAIN requests are
admitted, client rows not yet complete. No full source lock/fitted plan exists.
An external cannbench_ds evaluator genuinely used physical4 (PIDs748251 and
780561, 106+6662MiB), alongside our TP4. MAIN identified its exact device4
grouped_matmul_swiglu_quant launcher subtree. MA01c0 stopped only that subtree,
not the privileged all-device container, its watchers, or anything on0-3.
Original container/files/logs are retained. Four owned workers remain live;
postcheck shows only owned worker744181 on physical4 and HBM26092MiB.
External receipt /cache/cch/qwen36-damp-20261006/external-npu4-release-v1/receipt.json
SHA2569605aeca18e89063c03dbaba13feb46d168a88eb159a4c4f633acd0babc2dbc6.
First release precondition MA01b5 safely failed before signals/output creation:
the native process row combines NPU and Chip in one pipe column. Corrected
parser was checked against the actual snapshot before the bounded release.
Resource interference is recorded; reference capture is not formal timing.

Read PAPER_EVIDENCE_INVENTORY_20261006.md before quoting paper completion counts.
Audit found25 current IDs,3 historical IDs and8 missing archival conclusions.
Several entries are only applicability/diagnostic screens, not full migration.
MXR/GoodEnough old service-opportunity claims used Qwen3.8 profiling and must
not be treated as Qwen3.6 E2E rejection. Later DeltaLog/KVBuffer developed
negative screens supersede stale portfolio opportunity-only labels. No blanket
all-papers-no-benefit conclusion is valid. Parallel lanes now prepare exact
DAMP quantizer, independent mathematical review, and distinct KVBuffer FP32
parallel fold; MAIN alone executes NPU/Docker/Git. Current code/source hashes
used by the live collector must remain frozen across off/on arms.

Checkpoint scope: native collector/calibration, deployed v4 production and
trace source snapshots, existing integration preparation, raw-result summaries
and72h governance. Future reference/generalSR/quantizer drafts remain local,
excluded until MAIN review/build. The staged full whitespace check found only
trailing/extra-EOF whitespace in copied licenses and frozen source files;
retain this negative check and exact source bytes rather than silently changing
the sources bound to existing binaries. See SOURCE_CHECKPOINT.md. This is an
attempt/evidence checkpoint, not correctness, performance or quality acceptance.

## 12:08Z reviewed build and live checkpoint

MA027a freshly verified NPU4-7 contain only owned TP4 workers744181/744186/
744190/744192; protected0-3 have no compute PID. Native off client capture has
8/36 completed rows; on has not started. MA0161 remains RUNNING. This is TRAIN
trajectory collection, not a formal timing or task-accuracy result.

MAIN fully reviewed the frozen16-file isolated quantizer and independent
reference/gate. Quantizer NO-device ASC build actually exited0; library SHA
6819530a2ca5c9e11fef283e36090224170c3ac9566b15bd527a73c21dfee9d8.
Its C++ host test116015 pairs had0 mismatch; MA0267 actual load/schema/Meta
also exited0 with npu_executed=false. Never promote these to NPU correctness.
The first build-launch response had no structured route proof; MAIN did not
duplicate it. Later exact-container inspection and terminal receipt confirmed
the owned no-device build outcome. Production v4 remains unchanged/FAILED.

General-SR independent reference now uses public ND conversion for its4D FP32
eager allocation; native copied arithmetic remains source-bound and unchanged.
Raw after-state/output is retained before shape/format/finite/alias assertions,
with complete byte-interval and stable-pointer guards. An anchor-only mode
allows six native-reference cases without rerunning unchanged failed compression.
Initial software MA024a misplaced-test-loop NameError was repaired; the original
failure is not erased. Actual MA0262 native source contract,15 software tests and
ASC build all passed. Library SHA
853f655c45c11cb5de5a1b0810c9a8850c0b66aea4c9aa049e01ac89f1aeccc8.
Independent native NPU anchors are still pending, not yet general-SR acceptance.

Next: preserve live collector bytes, finish full source validation; only then
use newly inspected4-7 mapping for exact-bit quantizer and independent native
anchors. No parallel NPU microtest during TP4 capture. fast_integer_certificate
is a new uncompiled draft, excluded from this reviewed checkpoint, as is the
unreviewed KVBuffer parallel project. Its real CANN Broadcast temporary UB and
producer/consumer synchronization require review before device deployment.

Read SOURCE_GAP_AUDIT_20261006.md: seven ofeight previously unarchived source
titles were verified; OpenReview title remains unresolved. Applicability/source
screens are not eight completed migrations or eight negative service results.
No new non-HYPIC final performance/task acceptance exists. Portfolio cutoff
2026-10-09T11:17:31Z and DAMP cutoff2026-10-07T08:48:03Z remain fixed.

## 12:53Z actual build/load checkpoint and production seam review

MA02eb at12:43:43Z observed native off20/36 TRAIN client rows complete,
4096 outputs each; capture-on had not started. MA0161 is still RUNNING.
Only owned TP4 workers744181/744186/744190/744192 used physical4-7.
Protected0-3 now have an external HYPIC service; do not interfere. No competing
NPU probe is authorized while full capture lives. No full source validator,
source-lock/fitted192 plans, new formal throughput or task quality result exists.

KVBuffer parallel-fold P1 source was fully reviewed. MAIN MA02b0 actually
compiled its seven bound source files; library SHA
0e7c64b53314f1e822a27b5f373376d82d3f73c01264a384cf58ee4bc6e3477b.
MA02d4 actually loaded it, checked mutable schema/prepare registration, B1/B16
positive Meta and25 stdlib tests. All no-device, not NPU correctness.
Results: /cache/cch/qwen36-kvbuffer-parallel-20261006/build-p1-v1/ and
meta-p1-v1/. This is an equation-derived FP32 deferred parallel fold, not an
author-code claim or the already-negative serial implementation. P1 model
integration is eager-only; operator graph proof and full lifecycle/state160step
matrix remain unrun. Candidate119296 auxiliary bytes/layer/slot must fit the
common total memory budget; no persistent candidate-only FP32 shadow state.

DAMP integer-certificate probe v1 MA02be failed when its frozen device header
reached the host pass. V2 MA02dc compiled/linked successfully, actual SO SHA
4fd87e85a0ecf97b4613477f9d52517e80e90c3bb9931f378d5d37238ce21b53,
but MA02f1 no-device load FAILED: undefined
qwen36_damp_integer_certify_bits_kernel. Actual MA02f6/02f7 nm/readelf confirmed
U/UND in both the ASC object and SO. Keep build-v1/build-v2/meta-v1 and exact
source archives unchanged. Their source/compiler success is NOT registration
or NPU acceptance. V3 must keep the annotated kernel definition visible to
host while guarding only device includes/body; no parent2201 gate deletion.
Only MAIN runs the new nonoverwriting build, exported-symbol and load checks.

Read PRODUCTION_QUANTIZER_INTEGRATION_REVIEW.md (MAIN fully reviewed):
preserve raw low FP32 state, unchanged group32 scale/readout/DMA, vector
integer certificate and sparse exact fallback. Accepted lanes must not incur
the diagnostic probe's all-lane scalar scan. A separate packed-mask/GatherMask
count/order/guard/scatter seam is being prepared, not yet compiled/NPU proven.
N448 UB sums are a cautious design, not a measured allocator or speed pass.
Original v4 state gate remains FAILED, threshold1e-5 unchanged. Latest1% user
allowance is task accuracy, not tensor correctness. After actual seam proof,
use a fresh production SO and step45 -> B1/B16x160 -> source-bound generalSR/
all final plans -> graph/typed-cache -> same-dense E2E/task-quality chain.

Current short target directly repairs this proven DAMP quantizer blocker;
parallel KB preparation remains next-paper readiness. Do not replace these
with unrelated fusion, MTP, another paper survey or report-only work.
Individual and portfolio deadlines above remain unchanged.

At12:57:33Z MA0312 observed native-off24/36, capture-on0, all completed rows
have4096 outputs, and only the four owned workers use physical4-7. Native
collector/source/helper/launcher28 file hashes were verified unchanged MA0303.
The actual run/validator bind source bytes, not a changing documentation Git
HEAD; no capture module or protocol is edited by this preparation checkpoint.

V3 kernel642afb... now actually built MA0309, completed12:58:52Z, both compiler
commands0; actual exported launcher is T rather than U. SO SHA
f21105e61577f938fb8e039d1481e912c22760061bcd38a11348af5ec4472619.
New no-device Meta MA031e is running; do not claim its result until terminal.
No real NPU certificate, production repair or compaction pass exists yet.
V1/v2 failed load/compile histories remain unchanged.

Reviewed KVBuffer/operator/source bound checks and scripts/validate-mst.sh
passed MA0303. Staged full whitespace check MA031a exited2 only for three
copied LICENSE.cann trailing-whitespace lines2/16/23; retain exact upstream
license bytes and this negative, not a blanket whitespace PASS. The separate
authored-code/document whitespace check passed. This checkpoint includes the
reviewed21-file KVBuffer preparation and production seam review plus these
maintainer lessons; the evolving certificate/compaction drafts remain outside
this specific commit. No raw tensors/datasets/binaries enter Git. It is not
an accepted performance/quality milestone.

## 13:09Z certificate actual load result and frozen source checkpoint

Normal branch checkpoint 0c9db4557af2345c2c587a7b86c0aef771c7c8d4 was pushed
and its exact remote ref verified MA0324. It contains the reviewed KVBuffer
parallel preparation and scoped maintainer/production-review lessons, not an
accepted serving result. No main/force push or reference runtime edits occurred.

The previously running certificate no-device Meta MA031e now ended terminal0.
Actual report status=pass, SHA
d89c57e3430874707b8a8524ad951e327dfc3088fb0f3a92aff8223054b1eb05,
at /cache/cch/qwen36-damp-20261006/integer-certificate-meta-v2/gate/report.json.
It actually loaded build-v3 SO f21105e61577f938fb8e039d1481e912c22760061bcd38a11348af5ec4472619
and observed both operator schemas, two positive Meta geometries and the
source-bound runner's negative admissions. It explicitly has npu_executed=false,
graph_supported=false and production_integrated=false. Compiled9/runtime16
were unchanged before/after. Do not call this device correctness or performance.

MAIN readback MA0330 verified all30 certificate source/document/audit files,
parsed current Python sources, and observed native-off24/36 rows; native-on
has not started. MA0161 still runs. Only this reviewed certificate subtree
plus this handoff update is checkpointed now. Compaction's separate12-file
draft is excluded pending MAIN review/build; its49 software cases and static
scan are not NPU evidence. No collector/production/frozen helper bytes change.
Keep v1/v2 failures, source archives and their unchanged hashes in the record.

Next physical-device action is still serial after the TP4 collector releases:
isolated quantizer/certificate/compaction and independent native anchors before
any new packed production SO, then step45 and multi-step/general-SR/graph/cache
gates before serving. Individual/portfolio deadlines do not reset. No new
non-HYPIC final throughput/LongBench-v2/GSM8K acceptance exists.

MA0333 checked the actual compiled9/runtime16/source30/SO bindings and current
Python AST/JSON files, and validate-mst.sh passed20 skills. The full staged
whitespace check exited2 solely for13 extra-EOF blank-line notices in frozen
source/helper/template/archive files. Preserve bytes bound to prior runs;
this is a recorded negative style check, not a whitespace PASS or device gate.

## 13:30Z compaction readiness and live capture

Normal checkpoint86c078fe1140027c39b31cb8801c9b892f99be1b was pushed and its
exact remote ref verified. It contains the reviewed30-file certificate, not a
usable performance/quality result.

Full-capture MA0161 is freshly RUNNING at13:30Z. Last completed-row observation
MA0361 at13:26:05Z: native-off28/36, all4096 outputs, native-on0. Full validator,
source lock and fitted192 plans are pending. The fresh resource snapshot
MA0336 at13:12Z had only owned workers744181/744186/744190/744192 on4-7 and an
external HYPIC service on protected0-3. No new NPU load during this TP4 capture.

MAIN fully reviewed the separate compaction probe and its minimal v2 fixes.
V1 MA0335 failed compilation on device std::array indexing and uint8 Duplicate;
original logs and byte-exact source archives are preserved. V2 MA0346 actually
compiled/linked and defined its launcher symbol; MA0358 actually loaded both
schemas and passed Meta plus18 separately recorded negative rejections.
Read projects/damp-ascend/operator/quantizer/compaction_probe/ACTUAL_BUILD_META.md.
SO080075a52c8a9b3736e9077149268bb48481b15a8e855e3dca82617bf8489b9c;
build receiptb874ed8b88d2343e3f4457a6090b34f386b4a891ef047695cb02c8306f53b98d;
parent Meta report5f87f31d1b70a7c481787e6a39a53a740b71c8d4a37642701276b1c8def40bfa.
Compiler8/runtime13 were unchanged. These no-device checks are NOT actual
NPU compaction, production, recurrence, graph, timing or task-quality proof.

Only this reviewed16-file compaction subtree, scoped maintainer lesson and
handoff are included in this checkpoint. New production_integer_compaction_v1
and KVBuffer tools/service drafts are excluded pending MAIN full review.
Production v4 remains FAILED at step45; no threshold changed. After capture
releases, fresh serial device seam/native-anchor gates must precede a new
production run, then full feedback/generalSR/graph/cache and matched service.

Portfolio cutoff2026-10-09T11:17:31Z and DAMP individual cutoff
2026-10-07T08:48:03Z are unchanged. Zero new non-HYPIC techniques have final
performance plus LongBench-v2/GSM8K acceptance. Compilation/sample/shadow or
same-eager screening success must not become the required usable conclusion.

## Latest MAIN continuation — 2026-10-07 16:43Z

This supersedes the older live-DAMP/collector status above: DAMP closed at its
original cutoff with scoped37/64 evidence, no further DAMP device dispatch.
Current branch remains work/qwen36-damp-ascend-20261006; canonical workdir is
/opt/host/vnf/austinov/model-tuning-lab on chicaihong01/ma, physical4–7 only.
Read SERIAL_ADMISSION_DISPATCH_20261007.md and H8_MATERIALIZATION_ATTEMPT_20261007.md
before resuming; they bind actual operations, raw hashes and current owners.

Completed authorized memory task: exactly32GiB released, OVS and full NUMA3
capacity retained, ordinary available RAM restored near90GiB; MA0d8d/0d8f.
Memory checkpoint commit1a8f640257063f1e993b9216711321b0fa73bf1d was local,
not pushed; HTTPS credential-helper blocker unchanged. Authority spent; no
more hugepage release. No protected0–3/foreign service/container deletion.

H8 B16 eager1+graph3/640 steps actual MA0db7 exit0, independent MA0dd3 accepted;
original H16 and H8 v1 external-event abort preserved. Only B16 numerical
correctness verified, not a successful deployable technique/performance/task.
DeltaLog v6 complete entry MA0dd7 actually failed B1 eager slot-reorder step69
state0.27304594; first append160 passed, no full matrix. Owned exact CID is
released and retained; MAIN raw consumer MA0de1 observed4–7 idle. No NPU task
is running at that observation; do not say cards are externally busy.

Next: MAIN source-review/diagnose the first failed DeltaLog evidence or admit a
fully reviewed next native packet; recurrent owner prepares H8 full batches
and model bridge, sparse owner FlashInfer v3 then SparQ, lowbit owner KIVI/SKVQ
handoff then QQQ. All default-OFF. New native/model/matched fixed1024/final2048
results are pending; HYPIC stays historical exemplar. KVBuffer Oct8 08:29:54Z
and portfolio Oct9 11:17:31Z cutoffs unchanged. Goal active, not complete.

## Latest prerequisite checkpoint — 2026-10-07 17:08Z

Memory task remains complete: at most32GiB authorization was fully spent,
OVS and NUMA3 unchanged. Do not release additional pages. No new task accuracy
or formal throughput result exists. H8 B16 remains the current native numerical
positive; full all-batch/lifecycle/model evidence is being prepared.

Read FLASHINFER_ABI_PREFLIGHT_20261007.md. MAIN integrated reviewed default-OFF
v3; actual47 source/software tests MA0e00 pass. Actual no-device MA0e01 exit1
and independent raw MA0e03 exit0 prove old-FIA.out uses Tensor[] out, not the
prepared separate output keywords. v3 NPU dispatch is forbidden in this stack;
independent v4 ABI repair is underway. Exact no-device CID is stopped/retained,
Pid0/noExec/noOOM, Devices[]. Actual installed attention/runner snapshots were
provided for SparQ model preparation. This is useful source/interface evidence,
not a numerical, model, speed or task acceptance.

MA0df8 shows4–7 idle and ~111.75GiB ordinary available RAM. Idle time now is
preparation/readiness, not outside occupation. MAIN next admits the highest-value
complete native entry; no dummy utilization or unchanged failed retries.
Recurrent H8 full gate, sparse v4/SparQ, lowbit W4 continue rolling preparation.
KVBuffer and portfolio cutoffs are unchanged; shared sources/defaults remain
OFF. No main/force/ref-runtime mutation or credential bypass is authorized.

## Latest actual full-gate entry failure — 2026-10-07 17:27Z

Read H8_FULL_IMPORT_FAILURE_20261007.md and its two original/independent receipts.
MA0e31 ended exit1/155.790s: four canaries passed, four matrix reports failed
real plugin import before any numerical case. Full11520 remains pending;
do not invalidate the earlier actual B16 PASS or claim paper no-go. MA0e3e
fresh exact4CID inspection proved stopped/retained/Pid0/noExec/noOOM.
Recurrent owner prepares independent source-bound import-fix v2; no old retry.
Physical0–3 has protected external HYPIC585850–53; do not touch it.4–7 idle.
Sparse v4 no-device-phase container actually exposes6 plus control nodes;
only emptyFD/initializedFalse is proved, not physical no-device isolation.
v4 dispatch paused for independent CPU-only then NPU-owned v5 preparation.
MAIN continues actual readiness repair, not generic operator tuning/prose.
Memory32GiB task complete, no extra release. Clocks and goals unchanged.

## Latest admitted H8 full v2 — 2026-10-07 17:55Z

H8 full v2 is now actually RUNNING as MA0e6e, not another CPU feasibility
report or old-v1 retry. MAIN independently reviewed the source delta MA0e5d,
actual clean-entry positive/wrong-path negative imports and109-source/library/
build/Meta closure MA0e69. Manifest0dd9db4df1cd0140b7c55201379fdf275d69115f3f7c27216d08615d7ffaac5d;
same frozen H8 native SO3f7cc32e... and unchanged original numerical gates.
Exact launch input, actual ack, successful preflight and failed diagnostic
MA0e65 are in H8_FULL_V2_LAUNCH_20261007.json. Poll MA0e6e, never restart it
from an absent/stale operation handle or reuse its output leaf.

Fresh MAIN MA0e7f at17:55Z found all four gate reports RUNNING, initial
B16/15/14/13 graph trial1 underway, and actual native matrix Python PIDs
982571/982588/982636/982673 on physical4/5/6/7, distinct from their canaries.
This is partial progress, not completed11520 steps or numerical PASS.
Output /cache/cch/qwen36-paper-preparation-20261007/recurrent/MAIN-h8-full-v2-20261007-001.
On terminal preserve original operation/RESULT, independently consume all
reports and exact4CID cleanup. Only then promote numerical/lifecycle evidence
or dispatch a successor. Actual48-layer, mixed/chunk64, paired1024 E2E and
final2048 LongBench-v2/GSM8K remain pending.

MAIN integrated default-OFF FlashInfer native-state v5, sourcec8e99ac8...;
independent MA0e54 actual68 stdlib tests/default-OFF/all12-source audit PASS.
Read tools/flashinfer_native_state_gate_v5/MAIN_REVIEW.md within the portfolio.
Its physically CPU-only ABI then distinct NPU6 two-CID stage is queued,
not dispatched. Native attention composition is not a new scheduler/tiling
benefit. SparQ v3 delivered but remains MAIN source-review pending.
Three live rolling preparers continue H8 model bridge, SparQ/Quest actual
service, and W4A16 dependency/model preparation. No concurrent cross-paper NPU.

MA0e65 was MAIN's read-only diagnostic mistake: Docker inherited the Python
soft256MiB AS cap and its Go runtime failed reservation. No algorithm child
started in that diagnostic. Preserve exit1; changed Docker-only AS restoration
passed MA0e69. Do not remove the parent RSS/cgroup budget or relabel it numerics.
Protected0–3 HYPIC585850–53 unchanged; ordinary available RAM ~84GiB during
MA0e7f, not an additional release. OVS and memory32GiB authority remain closed.
Clocks unchanged. Git stage local only; known HTTPS credential-helper blocker
is not resolved or bypassed. Goal active, no new accepted non-HYPIC technique.

## Latest real H8 matrix failure and queue correction — 2026-10-07 18:17Z

MA0e6e is TERMINAL exit1, not running. Read H8_FULL_V2_RUNTIME_FAILURE_20261007.md,
original operation and independent receipts before resuming. Physical6 B6 eager
trial0 synchronize507035;5125 prior passing recorded steps across4cards but no
full11520/lifecycle PASS. Native/H8 share the failing fence, cause not yet
isolated; no first-failed CPU snapshot. No unchanged retry or relaxed threshold.

Independent MA0e9c proves all4owned CIDs stopped/retained/Pid0/noExec/noOOM.
MA0e9f at18:17:24Z proves physical4–7 idle/healthOK and protected0–3 original
workers585850–53 identity unchanged. RAM~89.98GiB; memory32GiB authority spent,
OVS/fullNUMA3 intact. Current idle dependency is source diagnosis/preparation,
not an external occupancy claim. First raw-pre/separate-fence B6 diagnostic
is recurrent owner's priority; mixed/model remains separate and pending.

Prior queued FlashInferv5 numerical-ready label is withdrawn for an actual
original-envelope consumer gap (MA0e8a, no device dispatch). Its68 software
tests remain valid, not NPU evidence. Independent FIv6 follows. SparQv4 software
packet delivered; MAIN review/CPUsmoke/ABI/NPU/model pending. Three preparers
continue rolling private work. No new pairedE2E/tasks/non-HYPIC acceptance.
Fixed paper/portfolio clocks unchanged; original defaults OFF. Git local-only
publication blocker retained; no main/force push or credential bypass.

## Latest separate-fence diagnostic and source correction — 2026-10-07 19:02Z

MA0ec6 H8 B6 diagnostic is terminal exit1, not a full gate PASS. Both native
and H8 separate target fences completed and actual pre-target snapshots match.
Original CPU numeric metrics meet limits, but whole-backing guard equality
failed. Source review proves the observer incorrectly treats writable payload
as a sentinel; actual redzone correctness is still pending CPU-only retained-raw
reanalysis. Preserve original fail and unchanged thresholds; no NPU rerun or
old CID restart. Read H8_B6_COMPARATOR_FAILURE_20261007.md and original envelopes.

MA0ece/0ed1 independently verify original authority and exact owned stopped/
retained CID,4–7 idle/OK and protected0–3 unchanged. Historical fullv2 B6
warm-transition507035 remains unresolved; fullmatrix/lifecycle/mixed/model and
pairedE2E/tasks remain pending. Current idle dependency is CPU evidence review/
successor preparation, not proven external occupation or continuous utilization.

SparQ native-statev4 MAIN review and actual48 stdlib/default-OFF/source checks
passed; exact preparation integrated in local commit604537116d2f3fdaa85b894148cd59bfa4751667.
Actual CPU Torch/nativeABI/NPU matrix and model/service/task gates are unrun.
FIv6 is privately delivered but MAIN review/admission incomplete; FIv5 readiness
withdrawal remains. W4v004 is still preparation. Three actual rolling preparers,
not eight active agents. No non-HYPIC final accepted technique and no fake
readiness inherited from a partial or failed predecessor.

Authorized32GiB free HugeTLB release is complete, OVS and24GiB NUMA3 intact;
do not release more. Fixed paper/portfolio deadlines remain unchanged.
Git commits remain local; known HTTPS credential-helper publication blocker
is retained, not bypassed. No main or force push.

## Latest SparQ actual ABI failure — 2026-10-07 19:17Z

MA0ef8 terminal exit1/49.658s before NPU creation: actual CPU-only ABI observer
expected lower-native slot_mapping, but pinned BaseDeviceAdaptor translates
wrapper slot_mapping into native slot_indices. This is a source-proven API
observer/adapter defect, not a paper no-go. Actual CPU golden/NPU/matrix/model/
E2E/tasks are pending; source48-test preparation is not native correctness.
Read SPARQ_V4_CPU_ABI_FAILURE_20261007.md and whole original operations.

MA0efd independently verifies exact CPU-only CID63d09431... stopped/retained,
no device owner created,4–7 idle, protected0–3 unchanged and ordinary RAM
96493445120bytes. No new release or external-stop action. Source-supported
independentv5 parameter/observability repair is sparse owner's immediate
priority; no unchanged v4 retry. H8 retained-raw CPU reanalysis packet is
being finalized by recurrent owner; warm/full/model pending. W4 preparation
continues in the third actual agent. Fixed deadlines and original gates unchanged.

## Latest retained-raw CPU partial / memory readback — 2026-10-07 19:35Z

MA0f05 terminal exit1: actual old raw reanalysis reports unchanged numeric and
12x5 guards true, then fails explicit no-torch_npu-import predicate. Preserve
parentfailed; no NPU rerun/fullmatrix/model/pairedE2E/task promotion. Read
H8_B6_CPU_REANALYSIS_PARTIAL_20261007.md and whole original receipts. Independent
MA0f14 consumes failed authority and proves sole CPU CID stopped/retained/Pid0/
noOOM/noDevices. Historical H8 fullv2 warm507035 remains unresolved; source-bound
1280-prelude->B6 diagnosis is being prepared, not yet admitted.

SparQv5 independently delivered25files/26source and69actualstdlibtests; actual
CPUABI/golden/NPU/service remain pending MAIN review+fresh admission. Its
source-supported wrapper slot_mapping->native slot_indices correction does
not change SparQ math or original numeric thresholds. W4 preparation continues.

Memory request is complete: exact32GiB already released, latest ordinary
MemAvailable100953868KiB. NUMA1/2/3 pools unchanged, OVS samePID27118/start11471
and24GiB actual hugepage backing intact. No further release or service stop.
Fixed cutoffs unchanged; goal active, no accepted non-HYPIC E2E+task method.
Git is local-only under the known credential-helper publication blocker.

## Latest actual selector evidence — 2026-10-08 09:36Z

Read SPARQ011_FIXED_SELECTOR_EVIDENCE_20261008.md before further dispatch.
MAIN12d7 actual same-image Devices[] CPU diagnosis recovered all128 original
selected tokens. MAIN12de is TERMINAL exit0/66.487s: eight source-bound physical6
eager-prefix observations agree with FP64 and original recovered support, while
CPU32 ties425/801. Channels agree; original runtime flags/full graph remain
unproved. Original native011 FAILED is preserved, not promoted by diagnosis.
No full128/20480 numerical, TP4 model, paired1024 E2E or final2048 task PASS.

MAIN12e0 independently proves exact bf17a4... stopped/retained/Pid0/noExec/noOOM,
4–7 idle and no protected0–3 mutation. Ordinary MemAvailable93872260KiB,
not a renewed hugepage release.32GiB authority remains SPENT. It also copied
exact stopped-image api_server.py for the real HTTP receipt consumer audit.
Three rolling preparers remain API/source-only; MAIN serially admits next
fully reviewed SparsePrefix TP4/lifecycle gate after CPU and resource checks.
Explicit SparQ first-start fields are missing; known attempt Oct7 19:12:54Z
is not proof of earliest start. New observation used conservative Oct8 19:00Z
cap without reset. Portfolio Oct9 11:17:31Z unchanged; KIVI/DAMP remain closed.
No new accepted non-HYPIC performance/task method. Goal active, no push claim
under unchanged verified HTTPS authentication block. Do not resume old live
statuses above, relax numerical gates or restart a finished/unknown operation.

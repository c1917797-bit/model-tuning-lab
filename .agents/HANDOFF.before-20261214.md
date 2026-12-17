# 维护者复核 · 2026-12-13

[Qwen3.8 BOLE + DeltaLog 分版本结论与 HYPIC 独立对照](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md)。四步版三轮性能未达标，后继仅有局部成功及未通过的诊断。下方各历史窗口不授予新任务设备权限。

# 当前交接 · 2026-12-01

[DeltaLog 真机状态误差和 BOLE 四卡队列](workstreams/qwen36-damp-ascend-20261006/delta_resume_20261130T143218Z/HANDOFF_DUAL_NATIVE_STATE_RESULT_20261201.md)。窗口截止于 12 月 2 日 14:32:18 UTC。实时执行以主机窗口最新 EXECUTION 回执为准。

# Current dual-paper checkpoint — November 24, physical 4–7

Read the [current DeltaLog and BOLE handoff](workstreams/qwen36-damp-ascend-20261006/dual_resume_20261124T075410Z/HANDOFF.md) and its latest EXECUTION record by actual modification time. The approved window ends at 2026-11-26 07:54:10 UTC. MAIN may schedule physical 4–7 after fresh admission checks. Preserve physical 0–3 and external workloads.

## Previous windows

### November 4 checkpoint

Read the [current dual-paper handoff](workstreams/qwen36-damp-ascend-20261006/dual_resume_20261104T091749Z/HANDOFF.md) and its newest EXECUTION record by actual timestamp before dispatch. The frozen window ends 2026-11-05T09:17:49Z (1793870269). DEVICE_SCOPE_AUTHORIZATION_20261104_0_3.json supersedes only the original window's device scope: use physical0–3; preserve4–7 and vllm-au-test. Original timing and historical closures remain unchanged.

A real physical1 new/old/new single-frame BOLE comparison now reproduces zero numerical mismatches for the new f65 library twice and six mismatches for production8e7, with the same adapter. This is diagnostic attribution, not operator/model qualification or performance. Physical0 UDA ownership is still unproved; do not stop an unknown process or the protected container. DeltaLog's old CPU004 logical-close policy still binds the expired window; a current-window source successor is being prepared, with no close applied. Source bodies and RAW remain on chicaihong01.

---

# Maintainer Handoff

## BOLE numerical-failure checkpoint — 2026-10-29

Use the current [BOLE workstream handoff](workstreams/qwen36-damp-ascend-20261006/bole_resume_20261020T154710Z/HANDOFF.md)
and the latest append-only EXECUTION record by timestamp. The human window has
the fixed cutoff 2026-10-29T19:28:56Z (epoch1793302136); it does not reset the
original start1792828303 and grants no automatic extension.

Actual model_v6 (operation exec-00000000000007dd) exited3 after1015.185s.
Its built-in CPU25/25 and four-device canary passed; real TP4 dense loaded on
NPU4–7 and generated a numerical capture, then failed the independent GDN
math checks. Candidate BOLE, whole-model performance and task accuracy did
not pass or run to completion. Older V17/component results do not qualify
this source. No successful new technique is claimed.

The four owned workers and exact containers were freshly verified released
at18:49:43Z. That snapshot is not a 30-minute utilization measurement. The
next device step needs a reviewed single-case entry with the real captured
input, actual callee/library identity and independent reference. Source-only
preparation is not device readiness. Do not repeat the unchanged failed model.



## BOLE source-only handoff — 2026-10-26

Read the current [BOLE workstream handoff](workstreams/qwen36-damp-ascend-20261006/bole_resume_20261020T154710Z/HANDOFF.md) before dispatch. V17 short8 scope passed, but formal performance/accuracy are not accepted; V15 remains PARTIAL/NOT_READY: R4 import binding and R5's current-direct-controls registration are source-only passes, with no actual BOUND/guest. This checkpoint's explicit MAIN authority closes new model/NPU/pair admission. Use the linked evidence index and preserve the original start/cutoff.


## 0. Status

- Last updated: 2026-09-04.
- Repository: Model Tuning Lab, a Git-native Ascend NPU model-inference optimization workspace.
- Integrated maintainer model: `orient -> hypothesize -> baseline -> change -> verify -> measure -> decide` with pushed evidence and recovery checkpoints.
- Fresh clones route machine-bound work through
  `chicaihong01-host-maintenance`: resolve `chicaihong01/ma` through AWMCP,
  prove the direct target, then enter the canonical target-host repository.
- The repository-specific active worktree budget is eight.
- Active branch-local tuning workstreams (not integrated truth):
  - `work/exp-20260904-qwen35-dense-mtp-paper-to-ascend@07d723a`: dense-model Paper-to-Ascend, `planned / not-ready`, claims physical NPU0-3 and loopback port 8220.
  - `work/exp-20260904-qwen38-prefix-cache-general-eval-final@5d28f45`: fixed 2k40 Prefix Cache A/B, `started / not-ready`, claims physical NPU4-7 and loopback port 8210; Prefix Cache OFF baseline is complete and candidate is next.
- Superseded audit work: Dynamic MoE direct lowering is retained remotely at `work/exp-20260904-dynamic-moe-paper-to-ascend@55cc0a2`; its local worktree was reclaimed after the NPU lease was released. Do not merge that implementation into `main`.
- Runtime/process/device facts can change independently of Git; re-check all NPU, container, port, memory, and competing-process state before acting.
- Durable takeover guidance: `docs/LESSONS_LEARNED.md` and `docs/RUNBOOK.md`.
- Handoff/docs integration validation: Maintainer Skill Tree PASS (17 skills), full merge diff check PASS, workstream JSON parse checks PASS. `python -m pytest` was attempted but could not run because the host Python environment does not have the `pytest` module installed; no test PASS is claimed.

## 1. North Star

Make every Ascend inference optimization claim reproducible, auditable, rollback-safe, and resumable from Git alone. Preserve successful, rejected, inconclusive, and failed experiments while keeping failed active code out of the final safe tree.

```text
orient -> hypothesize -> baseline -> change -> verify -> measure -> decide
   ^                                                           |
   +---------------- Git evidence and next loop <---------------+
```

## 2. Current Focus

Maintain two isolated tracks without cross-contamination:

1. **Dense Paper-to-Ascend:** evaluate exact speculative decoding using the installed dense checkpoint's built-in Qwen3.5 MTP head. The primary variable is speculation OFF -> `qwen3_5_mtp` with three speculative tokens; baseline/candidate must run on physical NPU0-3 / port 8220 with exact-match correctness and repeated throughput/TPOT evidence.
2. **Prefix Cache A/B:** complete the frozen 2048-input/40-output protocol on physical NPU4-7 / port 8210. Prefix Cache OFF baseline is already recorded; next run is Prefix Cache ON followed by natural-prompt correctness and decision.

Keep the distinction between three kinds of knowledge explicit:

1. integrated repository truth;
2. branch-local active experiment state;
3. live host state that must be re-proven each session.

## 3. Recent Progress

- Integrated the Ascend maintainer skills, experiment schema, workstream policy, and commit-implies-push tuning flywheel.
- Diagnosed the host's low ordinary memory as a ~1.9 TiB 1 GiB HugeTLB reservation rather than ordinary process consumption; no risky hugepage release was performed.
- Migrated the personal repository to `/opt/host/vnf/austinov/model-tuning-lab` with integrity checks and rollback backup; the old `/cache/austinov/model-tuning-lab` path remains a compatibility symlink.
- Repaired Git HTTPS runtime/CA handling without disabling TLS verification.
- Prepared source workspaces for `vllm-ascend`, CANN `ops-transformer`, `cannbot-skills`, and `cann-recipes-infer` under `/home/mtuser/cch`.
- Verified the vLLM-Ascend container provides `torch_npu.profiler`, `msprof`, and `asys`, and that the vLLM-Ascend profiler source uses Level1 + PipeUtilization.
- In the active prefix-cache workstream, added the general-eval harness, froze model/eval-data identity, established an isolated 8200/NPU4-7 baseline, and proved the target worker processes on those physical devices.
- Added durable success/failure history and maintainer takeover procedures in `docs/LESSONS_LEARNED.md` and `docs/RUNBOOK.md`.
- Built a Paper-to-Ascend exemplar around Dynamic MoE and obtained a real negative result: the dynamic policy reduced token/expert pairs and accelerated expert GMM, but direct sort+cumsum+boolean compaction made whole-block latency much worse. The implementation was rejected, the paper/full-model conclusion remained inconclusive, and the workstream was superseded when the active installed target was confirmed to be dense.
- Selected a dense-compatible next paper direction: exact speculative decoding backed by the checkpoint's built-in MTP head, with immutable model/runtime identities and acceptance/abort thresholds recorded before baseline.

## 4. Current Action

Read both active branch-local handoffs before touching hardware. NPU0-3/8220 belongs to the Dense MTP experiment; NPU4-7/8210 belongs to the Prefix Cache experiment. Re-prove both leases and current processes before starting/stopping anything.

For the user's latest Paper-to-Ascend direction, continue the Dense MTP workstream from its `planned` checkpoint: live orientation, fresh baseline on NPU0-3, exact-match correctness gate, then candidate A/B. Do not mutate vLLM/vLLM-Ascend source unless profiling shows the built-in path is insufficient.

## 5. Next Actions

1. Dense MTP: read `.agents/workstreams/exp-20260904-qwen35-dense-mtp-paper-to-ascend/HANDOFF.md` and its experiment YAML, then re-prove NPU0-3/8220 isolation and run the declared fresh baseline before enabling speculation.
2. Dense MTP: compare speculation OFF vs `qwen3_5_mtp` with the exact frozen request protocol, three repetitions, greedy exact-match correctness, acceptance rate, throughput, TTFT/TPOT, and HBM evidence; checkpoint every stage.
3. Prefix Cache: read `.agents/workstreams/exp-20260904-qwen38-prefix-cache-general-eval-final/HANDOFF.md`; re-prove NPU4-7/8210 isolation, then run the three Prefix Cache ON repetitions against the already-recorded OFF baseline and perform natural-prompt correctness verification.
4. Keep the two tracks resource-isolated and never compare measurements across materially different model/runtime identities.
5. If either bounded method fails, preserve the negative result and profile the measured hot path before selecting another paper or changing low-level code.
6. Treat Qwen3-32B and HugeTLB release as separate future work: pass the Hugepage safety gate before any memory-pool change.
7. Reconcile global handoff/lessons only during serialized integration; branch-local progress remains branch-local truth until merged.

## 6. Validation Commands

```text
./scripts/validate-mst.sh
python -m pytest
git diff --check
```

For tuning evidence, also run the exact benchmark/profiling commands declared in the experiment record and verify the intended NPU processes.

## 7. Do Not Do

```text
- Do not use chat history as the only handoff state.
- Do not overwrite global HANDOFF just to announce unmerged branch progress.
- Do not ignore workstream claims or resource leases; NPU4-7 currently belongs to the active prefix-cache experiment until live state proves otherwise.
- Do not claim an improvement without an apples-to-apples repeated protocol and correctness evidence.
- Do not choose a paper by novelty alone. First prove that its required model mechanism exists in the installed checkpoint/runtime and that it addresses a measured bottleneck.
- Do not apply MoE-only optimizations to the current dense model just because the algorithm showed theoretical compute savings.
- Do not convert a rejected implementation into a rejected-paper claim; keep implementation, block-level, and full-model decision scopes explicit.
- Do not discard rejected, inconclusive, or failed experiments; recover active code in later checkpoints while preserving evidence.
- Do not merge failed active code into main.
- Do not release the 1 GiB HugeTLB pool merely because many pages look free; identify OVS/DPDK/VNF consumers and define rollback first.
- Do not assume a container is ready because it exists; prove listener and NPU workers in the same session.
- Do not disable TLS verification to repair Git.
- Do not commit credentials, SSH material, shell history, private certificates, datasets, model weights, checkpoints, or large generated profiler outputs.
- Do not commit or print the AWMCP verification value; obtain it through the
  approved runtime channel and pass it only in the connector `verify` field.
```

## 8. Recovery / Resume Commands

```text
git status --short --branch
git log -8 --decorate --oneline
git worktree list --porcelain
sed -n '1,260p' .agents/HANDOFF.md
sed -n '1,280p' docs/RUNBOOK.md
sed -n '1,320p' docs/LESSONS_LEARNED.md
./scripts/validate-mst.sh
python -m pytest
git diff --check
```

If a `work/*` branch is active, read its `.agents/workstreams/<task-id>/task.json` and branch-local `HANDOFF.md` before touching files or hardware resources.

Active worktrees at this handoff:

```text
/opt/host/vnf/austinov/worktrees/exp-20260904-qwen35-dense-mtp-paper-to-ascend
/opt/host/vnf/austinov/worktrees/exp-20260904-qwen38-prefix-cache-general-eval-final
```

Dynamic MoE is audit-only on its retained remote branch; recreate a worktree from that remote branch only if a future MoE target justifies reopening it.


## BOLE f65 registered wrapper one-frame closure, 2026-11-04

Branch-local evidence: .agents/workstreams/qwen36-damp-ascend-20261006/dual_resume_20261104T091749Z/HANDOFF.md. Physical1 f65 wrapper and saved-output FP64 readback passed original18 checks; this is one-frame qualification, not model, performance or task acceptance. Current physical0-3 authority/cutoff1793870269 preserves4-7/vllm-au-test; other isolated workstream records remain authoritative for their own scope.

## 2026-11-04 physical0–3 actual matrix192 / Delta precise close

Authoritative branch-local continuation: .agents/workstreams/qwen36-damp-ascend-20261006/dual_resume_20261104T091749Z/HANDOFF.md, latest physical1 matrix192/CPU004-close section. Physical4–7 preserved;0 driver reservation owner unknown. Matrix stale device label awaits explicit registered correction consumer. Delta176 files complete after final report collision; original capture005/nativebind pending. No model/performance/accuracy acceptance. Frozen Nov5 09:17:49Z cutoff unchanged.

## 2026-11-13 BOLE + DeltaLog manual 48-hour renewal

Latest user-approved window and next actions:
[renewal handoff](workstreams/qwen36-damp-ascend-20261006/dual_resume_20261113T032117Z/HANDOFF.md).
Cutoff2026-11-15T03:21:17.480Z; old windows and original start are immutable.
Prioritize independent physical1-3, preserve4-7 and all external workloads;
physical0/TP4 needs fresh admission. No new model/performance/accuracy PASS.
CANNBot routing and validation-cost lessons are linked from the tuning skill.

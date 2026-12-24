---
name: chicaihong01-host-maintenance
description: Use before maintaining code, inspecting runtime state, or running Ascend experiments on Ascend 310 or 910 hosts; resolve the live AWMCP peer, prove the route and target, enter the canonical remote repository, and keep verification credentials out of Git.
---

# chicaihong01 Host Maintenance

## Purpose
Make a fresh clone sufficient to enter the real machine-bound maintenance
environment safely. The local clone carries governance and discovery knowledge;
the canonical target-host checkout and live machine state produce authoritative
code, runtime, and performance evidence.

## Current targets
Resolve AWMCP node `ch310` for 310 and `cch910` for 910. Select the live
`ma` child only after checking topology. Require force_direct and peer_direct
on these gateways. Confirm accelerator model, device mapping, Git remote,
checkout and source identity for the task. Do not infer the available cards
or checkout path from the previous host. For read-only replay use
`git --no-optional-locks status -sb` and omit fetch on shared checkouts.

## Historical target (only on explicit request)
- AWMCP topology path: `chicaihong01/ma`.
- Canonical target repository:
  `/opt/host/vnf/austinov/model-tuning-lab`.
- Compatibility path:
  `/cache/austinov/model-tuning-lab`.
- Expected host baseline: EulerOS on aarch64, 8 Ascend 910B4 NPUs, about 2 TiB
  RAM, and a large 1 GiB HugeTLB pool.

Topology peer IDs, processes, containers, ports, free memory, NPU ownership, and
software versions are live facts. Resolve or measure them every session; never
copy an old snapshot forward as proof.

## Verification credential boundary
Obtain the AWMCP verification value from the operator or approved secret
environment at session start and pass it only in the connector's `verify`
field. Refer to it in instructions as `AWMCP_VERIFY`.

Never commit, print, log, echo, cache, or embed the literal verification value
in this repository, scripts, shell history, handoffs, examples, or command
arguments. A clone intentionally does not contain the credential.

## Fresh-clone connection workflow
1. Read `AGENTS.md`, `.agents/HANDOFF.md`, this skill, and the narrow task
   skills.
2. Confirm the AWMCP connector is available and obtain `AWMCP_VERIFY` through
   the approved runtime channel.
3. Resolve the merged AWMCP topology afresh. Select the requested device family above.
   Use `mb` or `mc` only when explicitly allowed for this task and when the
   host identity, repository, source and physical resource mapping independently
   match. Honor a pinned node. A similar name is insufficient. Stop on ambiguity.
4. Resolve its current concrete peer ID. Never hardcode a peer ID from an older
   session or infer the node role from a familiar peer prefix. A previously
   valid peer can remain reachable after it has moved from `ma` to `mc`.
5. Load the AWMCP `host-development` skill contract before its first action and
   again before every remote mutation. After a timeout, routing error, or long
   pause, refresh topology and re-prove that the peer still owns
   the selected topology path before continuing.
6. Run `a_status` against the resolved peer.
7. Accept the target only when the response identifies the intended peer and
   `routeDecision` is `peer_direct` for a direct gateway route.
8. Use `a_exec` or the narrow filesystem action against that same peer to
   enter the canonical repository. A local clone is not target-device proof.
9. If the canonical repository is missing or resolves unexpectedly, stop and
   report the mismatch; do not silently create a second authoritative checkout.

## Start-of-turn remote orientation

From the verified checkout, capture relevant state. Omit fetch for read-only inspection.

```sh
git fetch origin
git status --short --branch
git log -8 --decorate --oneline
git worktree list --porcelain
hostname
uname -a
docker ps
npu-smi info
ss -lntp
grep -E '^(MemTotal|MemAvailable|Hugetlb):' /proc/meminfo
```

Read `.agents/HANDOFF.md`. For every relevant active `work/*` tree, read its
`task.json` and branch-local `HANDOFF.md` before touching claimed files,
containers, ports, processes, or NPUs.

Use `.agents/git-policy.yaml` as the repository override for workstream
lifecycle limits. Inventory first and read the current budget there. Never
reclaim a dirty, in-use, unpushed, unmerged, or unsuperseded worktree.

## Host-side Python test environment

Check the interpreter version against `pyproject.toml` first. The historical
Python 3.9 host used these paths for CPU-only tests. Verify them before reuse:

- uv: `/cache/cch/toolchains/uv/bin/uv`;
- managed Python: `/cache/cch/toolchains/uv/python`;
- virtual environment: `/cache/cch/python-envs/model-tuning-lab-py311`;
- CPU dependency cache: `/cache/cch/toolchains/uv/cache-cpu`.

From any fresh clone or worktree, run
`./scripts/bootstrap-host-test-env.sh`, then use the printed command. The
script is idempotent, keeps large dependencies on `/cache`, and passes the
current clone's `src` through `PYTHONPATH` instead of binding the shared
environment to one worktree.

This environment is only for host-side unit tests. Device execution remains
inside the pinned Ascend container with its matching CANN, `torch_npu`, vLLM,
and vLLM-Ascend stack. Do not install device packages into the host-test
environment. If dependency resolution selects CUDA/NVIDIA packages or an
unpinned newer Torch, stop and inspect the plan rather than completing the
download.

## Machine and experiment safety

- Re-prove physical NPU/process/container ownership in the same session as each
  action. HTTP health or container existence alone is insufficient.
- Resolve physical devices from Docker `HostConfig.Devices.PathOnHost`, then
  cross-check physical `npu-smi` process/memory state and the collaboration
  lock. Container-local `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3` and logical NPU
  numbers do not prove that physical NPU0-3 are occupied; they can represent
  physical NPU4-7 after remapping.
- Report active processes, explicit leases, ports and passive device mappings
  separately. A device declaration alone does not establish physical use.
  Honor any stricter reservation in the task. Unresolved ownership blocks launch.
  Recheck immediately before start and monitor throughout the run. On foreign
  re-entry, preserve evidence, invalidate the affected interval and release only
  the exact owned resources. Never stop or modify a foreign task.
- Treat NPU0-3, NPU4-7, ports, and running services as leased resources, not
  permanent assignments.
- Do not stop, restart, or replace a workload until its owning workstream and
  rollback instructions are identified.
- Inspect 1 GiB HugeTLB sysfs state and consumers before any memory-pool change.
  Free pages inside the pool are not ordinary free RAM or permission to release
  them.
- Keep datasets, weights, checkpoints, credentials, raw profiles, and large
  generated artifacts outside Git.

For performance work, also use `ascend-npu-environment-orientation`,
`ascend-inference-tuning-loop`, and `ascend-benchmark-evidence`.

For Qwen3.x BF16 runtime work on the pinned vLLM-Ascend v0.23 family, read
[references/qwen35-v023-runtime-lessons.md](references/qwen35-v023-runtime-lessons.md)
before allocating NPUs. It records which upstream and built-in routes were
measured, retired, rejected, or retained as partial components. Treat it as
candidate-screening knowledge, not as proof of current host state or final
performance attainment.

## Editing and checkpoints

Route non-trivial work through one named remote `work/*` branch and independent
target-host worktree. Create and push the remote start checkpoint before
protected-path or product edits. Use AWMCP `a_apply_patch` for remote UTF-8
text edits where available, validate each coherent stage, commit, and push to
the workstream upstream. Serialized integration alone updates `main`.

## Verification

- Target topology path and current peer are resolved, not assumed.
- AWMCP response proves the intended direct target.
- Commands run from the canonical target repository.
- Live Git, container, port, memory, and NPU state are captured before mutation.
- List physical users, leases and passive mappings separately. Identify any
  stricter declaration rule applied to the allocation.
- No verification value or other credential appears in tracked files or diffs.
- `./scripts/validate-mst.sh` and `git diff --check` pass.

## Failure handling

Preserve exact AWMCP errors. Refresh topology after routing drift and retry only
when the response marks the failure retryable. A control-plane timeout is not
proof of host, command, container, or NPU failure and can occur after a command
has already produced partial side effects. Before retrying, inspect the exact
branch, worktree, container, process, or file target idempotently. Do not mutate
the machine to compensate for an unproven diagnosis.

## Historical decisions

- 接管时重验路由、仓库、物理映射及大页可用量。把本机实测故障与上游已知问题分列。旧快照中的端口、节点和卡号只作线索。 (`handoff-readiness-20260904`)

See [review history](../../lesson-review.json) for linked evidence and limits.

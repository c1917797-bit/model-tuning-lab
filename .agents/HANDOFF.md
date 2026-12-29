# Maintainer Handoff

## 0. Status

`main` carries the shared guidance, offline checks and historical evidence.
Start with [AGENTS.md](../AGENTS.md), the [Skill registry](skills.registry.yaml)
and the [runbook](../docs/RUNBOOK.md). For the previous record and historical
host notes, see the [pre-review handoff](https://github.com/c1917797-bit/model-tuning-lab/blob/5c8bb986d550842dafaffd34204d67b293b5c2d3/.agents/HANDOFF.md).

For every model switch, start with the [original query_rewrite.jsonl protocol](../benchmarks/query_rewrite/README.md).
Run `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect` locally.
Keep all 357 requests at fixed batch 1, 5, 8, 16 in both comparisons.
Review the 320 primary and 37 tail rows separately with `joint rewrite report`.
Leave missing cells unmeasured. Device access requires separate authorization.

## 1. North Star

Make Ascend optimization reproducible from the first hypothesis through
diagnosis, matched measurements, decisions and rollback. Preserve negative
and inconclusive results alongside successful ones.

## 2. Current Focus

- Use the [branch guide](../docs/ACTIVE_WORKSTREAMS.md) to choose between
  main, yyp, SlimInfer and Tail-Replay. Other temporary branches may exist.
  Check live refs and the selected branch's task files before acting.
- For HYPIC continuation, inspect `work/qwen36-yyp-maintainer-resume-20261202`,
  its `.agents/TASKS.md` and `projects/hypic-paper-ascend-20261209`.
  Preserve the distinct historical TP4, October and later evidence boundaries.
- Recheck the real checkpoint, Dense/MoE paths, MTP settings and workload for
  each task. Reuse an existing baseline only under matching conditions.

## 3. Recent Progress

- [General metric learning](../docs/GENERAL_EVOLUTION.md) derives scoped
  routes from reports. Keep conflicting evidence pending and restore paired
  inputs together with the metric graph. Historical rejections still apply.

- [Reviewed evidence groups](../docs/SKILL_EVOLUTION.md) link the 58 prior pending materials to 16 scoped actions, 37 supporting records and five exclusions. No new device verdict.

- [Autonomous graph learning](../docs/PG_AUTONOMY.md) extends quality
  triage using paired observations. Keep existing formal verdicts and
  device authorization separate. Publish only verified single-file updates.

- Review [lesson status and task costs](../docs/SKILL_EVOLUTION.md). Keep pending materials separate from adopted actions and deployment decisions.

- [Offline LLM optimizer](../docs/PG_OPTIMIZER.md) uses local Qwen CPU scores
  and validation-gated edits. Fault recovery restored the original ten
  decisions. No claim of new model or device performance.

- [Paper procedural graph](../docs/PAPER_GRAPH.md) guides evidence-based
  resumption and reviewed edits. Ten historical decisions replay offline.
  Recommendations grant no device or deployment approval.

- [Experience checks](../docs/SKILL_EVOLUTION.md) extract candidates at validation,
  match historical warnings and compare routing on retained cases. Keep task
  costs unmeasured until matching before/after logs are available.

- [Archived plugin sources](../deliveries/README.md) include HYPIC v2p2,
  HYPIC automatic prefix dev1 and q38-weave 0.2.0. Use the
  [pinned replay client](../examples/hypic-prefix-replay/README.md).
  The +38.06% hot-prefix result has long-output differences. None of these
  snapshots is a production promotion. Match source bytes before reuse.

- [Qwen3.8 910B4 rebuild](workstreams/qwen38-stable30-20261221/README.md)
  passed all 20 matched comparisons with a minimum 32.70% gain, exact checked
  BF16 results and 23,488 matching output tokens. Use the new preflight
  steps for fresh bridges. Keep the original archive verifier pinned.

- [Qwen3.8 TP4 checkpoint](../projects/qwen38-stable30-20261221/README.md)
  records the 20 paired cases and rejected shapes. The
  [attribution guide](skills/ascend-operator-optimization/references/tp4-window-attribution.md)
  separates device traces, scheduling delay and end-to-end decisions. Keep
  the experiment off by default. Service quality and restart remain untested.

- [December device evidence](../docs/DEVICE_EVIDENCE.md) covers retained
  throughput, GSM8K and service switching on distinct versions. Native
  uninstall and restart remain open. Resolve ch310 for 310 and cch910 for 910.
- [Historical workflow replay](../docs/SKILL_REPLAY.md) checks the 16 earlier
  partial cases against real contracts, outcomes and controller receipts.
  [Scope and version evidence](workstreams/skill-replay-20261219/integration-evidence.json)
  separates CPU replacement from unverified native uninstall and restart.
  Keep quality rejection, performance gains and C3 limitations separate.
- [Skill acceptance](../docs/SKILL_ACCEPTANCE.md) covers a scoped request,
  a recorded decision and a counterexample for each of the 30 entries.
  [Integration evidence](workstreams/skill-acceptance-20261218/integration-evidence.json)
  separates offline checks from historical labels and device requirements.
  Use `python -B scripts/check_skill_acceptance.py --list` for current text drift.
- For a new operator start with the [first paired experiment](../examples/aclnn-quickstart/README.md).
  The [310P3 host study](../examples/add-example-310p3/host-sync/report.md)
  separates device work, caller waiting and transfers. [Offline checks](workstreams/add-example-host-sync-20261218/integration-evidence.json)
  cover the templates and archived evidence. Confirm new operators on their own workloads.
- [Main offline verification](workstreams/main-health-20261218/integration-evidence.json)
  covers Skill structure, navigation, archive integrity, the monkeypatch launcher
  and CPU regressions. Windows tests use Git Bash and the test interpreter.
  These checks do not establish device performance, model quality or all Skill behavior.
- [Archive recovery](workstreams/archive-history-20261218/integration-evidence.json)
  preserves 65 tag names and 8 branch names in `archive/history-20261218`.
  Six paper result tags remain independent. Historical names are lookup keys.
- [Qwen evidence](skills/ascend-benchmark-evidence/references/qwen-delivery-and-switch.md)
  covers T32's TTFT improvement, the T36 miss and T37 rejection. The BF16
  switch comparison remains incomplete. See the [operator case](../examples/add-example-310p3/README.md)
  and [profiling record](skills/ascend-operator-optimization/references/standalone-310p3.md)
  for bounded 310P3 evidence.

## 4. Current Action

Run the offline check from the repository root. Read the selected workstream's
`task.json` and `HANDOFF.md` before claiming files, services or devices.
Branch names, old manifests and past leases alone cannot determine current activity.

## 5. Next Actions

1. Confirm the remote tip and local changes before resuming an existing task.
   Preserve unrelated work and keep shared integration serialized.
2. Before another BF16 comparison, check the original manifests and release
   evidence. Before another HYPIC run, check the latest yyp project evidence.
3. For machine-bound work, follow [host maintenance](skills/chicaihong01-host-maintenance/SKILL.md).
   Resolve the authorized route and verify repository, host identity,
   physical processes and ports again. A container view may differ from the host.

## 6. Validation Commands

A full clone requires Git, Bash, Python 3.10+ and PyYAML 6. Use Git for Windows
on native Windows. The first command includes the checks in the next two lines.

```sh
python -B scripts/verify_main.py
bash scripts/validate-mst.sh
python -B scripts/restore_archive.py --verify
git diff --check
```

## 7. Do Not Do

- Never overwrite dirty work or import experimental histories just to reduce branch count.
- Do not infer a device lease from past snapshots or use governance as authority
  to launch experiments, stop services or release shared memory pools.
- Keep secrets, models, datasets and large traces outside Git.
- Keep quality and performance conclusions independent. Restore a historical
  name only when needed. A restored branch does not reactivate its old task.

## 8. Recovery / Resume Commands

```sh
git status --short --branch
git worktree list --porcelain
git log -8 --decorate --oneline
git ls-remote --refs --heads --tags origin
python -B scripts/restore_archive.py --list
```

For a clone created without tags, use `git fetch origin --tags`. A shallow clone
also needs the history. Check the [recovery guide](../docs/ACTIVE_WORKSTREAMS.md)
before recreating a specific name. No old tag is required for normal replay.

# Maintainer Handoff

## 0. Status

- Last reviewed on 2026-12-18. This file describes integrated repository truth.
- Governance starting main: `23ec33d7d692bb77d17fb5b81aabacf57adad5c7`.
- Main contains 30 maintainer Skills. Validate functionality separately from
  structure. Keep branch-only experiments and partial evaluations scoped.
- The governance snapshot and retention decisions are in
  `docs/REPOSITORY_GOVERNANCE_20261209.md`; current entry points are in
  `docs/ACTIVE_WORKSTREAMS.md`.
- Use `archive/history-20261218` for the four historical archive roots.
  In a full clone, `python -B scripts/restore_archive.py --verify` checks
  65 tag names and 8 branch names without creating any local refs. Use
  `--list` to see the names and `--resolve FULL_REF` to retrieve a commit.
  Former archive names are lookup keys. Fetch only the aggregate tag if
  needed. See the [recovery guide](../docs/ACTIVE_WORKSTREAMS.md) and
  [verification record](workstreams/archive-history-20261218/integration-evidence.json).
  Historical decisions and device permissions stand.
- Continue HYPIC on `work/qwen36-yyp-maintainer-resume-20261202` under
  `projects/hypic-paper-ascend-20261209`. The two October histories are
  under the first parent of the aggregate. Check live branch state before
  resuming or comparing performance, quality and long-answer results.
- Historical global handoff remains recoverable from the starting main commit.
  Its September task counts, branch names and hardware occupancy are historical.

## 1. North Star

Make Ascend optimization claims reproducible, auditable, rollback-safe and
resumable: orient → hypothesize → baseline → change → verify → measure → decide.
Keep accepted, rejected, inconclusive and failed evidence with its exact scope.

## 2. Current Focus

Main owns reusable Paper-to-Ascend guidance, performance diagnosis and candidate
selection, runtime monkeypatch delivery, evaluation contracts and maintenance.
Experiment branches own model-specific work and raw-evidence references.
Each task owns its model, quality and performance contract; historical task
restrictions are not universal Dense/MoE/MTP rules.

## 3. Recent Progress

- Keep four long-lived heads for main, yyp, SlimInfer and Tail-Replay.
  See [branch navigation](../docs/ACTIVE_WORKSTREAMS.md) for exact names.
  [Qwen evidence](skills/ascend-benchmark-evidence/references/qwen-delivery-and-switch.md)
  preserves T32's TTFT win, the T36 TPOT shortfall and the rejected T37
  backport. The BF16 model comparison has a single-arm GSM8K score and
  incomplete switch evidence. No runtime was promoted.
- The third parent of the aggregate preserves the former Qwen archive.
  Its first, second and third parents are
  the experience, delivery and switch commits. Resolve the old experience
  branch's read-only delivery dependency at `d54e0123` for the final
  findings. Use each older packet's own commit for historical replay.

- The [310P3 AddExample reproduction package](../examples/add-example-310p3/README.md)
  includes both reports, platform and optimization patches, and the original
  evaluation and profiling inputs. See [integration checks](workstreams/add-example-reproduction-20261218/integration-evidence.json).
  The new comparison runner has CPU checks only. Historical device results
  and the separate official confirmation remain scoped to the recorded run.

- Integrated the [310P3 standalone case](skills/ascend-operator-optimization/references/standalone-310p3.md)
  from `aa7e81920c6aa91f5377e9f7c36227ae4a56abe5`. Check the first unscorable
  baseline before retrying and verify real counter coverage. The selected
  short-block change passed confirmation but missed the 85-point target.
  Keep the [offline evidence](experiments/exp-20261217-add-example-310p3.yaml)
  separate from live device workflows and model adoption.

- Integrated [Skill governance](workstreams/skill-governance-20261218/integration-evidence.json).
  The mandatory YAML check covers routing and file identity for 30 skills.
  Reuse audited baselines only under matching contracts. Select a paired
  [quality profile](skills/ascend-model-quality-evaluation/references/quality-test-contract.md)
  before scoring. Preserve the scope of each historical HYPIC decision.

- Integrated [Ascend operator optimization](skills/ascend-operator-optimization/SKILL.md)
  from `dc7730deee9d07ab4d5eb72f15dee6271680c9b5`. Use it for a paper's
  missing primitive or a measured hot kernel after attribution. The
  [double-buffer example](experiments/exp-20261217-mrope-double-buffer.yaml)
  reproduces a rejected comparison from four device reports. The operator
  requires separate oracle, workflow and model checks before adoption.

- On December 9, reconciled branch navigation against 12 pre-governance GitHub heads.
  All 11 non-main tips contained commits outside main; no blanket merge or
  deletion is appropriate.
- Integrated the bounded lesson-record supplement from exact source
  `816bcb1b802b4145f024ffc1509dcbbc952f24fb`: two existing accepted repair
  records now specify classification, trigger, changed action and verification.
  Historical decisions and the complete direct-CLI record are unchanged.
- Earlier main already includes planning-example and runtime-template repairs,
  performance-optimization guidance, and the CPU test bootstrap.
- User-selected yyp inspection found one registered model-tuning-lab worktree
  at `/home/chicaihong/ascend/qwen36-resume.61jWrLqC/model-tuning-lab`, clean at
  `d8c3ffd1fa1baba0eb1a419410ab36cf2697f44a` on
  `work/qwen36-yyp-maintainer-resume-20261202` without an upstream at that time.
  On December 18, remote tip `22ef44bb` contained that exact snapshot.
  Check the live host for later changes and upstream configuration.
  Its Qwen3.8/BOLE/DeltaLog observations are branch truth, not main acceptance.

## 4. Current Action

Enter through AGENTS.md, this handoff and the smallest relevant Skill.
Read `docs/ACTIVE_WORKSTREAMS.md` to choose a real branch, then read that branch's
task.json and HANDOFF before editing or resuming an experiment.
Do not resume an old paper run merely because it appears in the historical log.

## 5. Next Actions

1. Reconcile the current yyp checkout with the published continuation before
   any cleanup.
2. If the BF16 model comparison is reopened, inspect its original manifests
   and release evidence before scheduling any missing work. The normalized
   performance arm has no confirmed terminal result in the archive.
3. Inventory the original host when it is reachable. Original chicaihong01
   topology paths were absent during this review; yyp is a container view with
   different visible paths, and physical-host equivalence has not been proved.
4. For further branch reduction, prove final task state, main reachability or
   explicit archive retention, and exact remote tag before removing a name.
   Reclaim local trees only after checking modifications, processes and mounts.
   For HYPIC, keep the current yyp line and read the October archive by
   commit when comparing historical evidence. Do not restart old device jobs.

## 6. Validation Commands

```text
git status --short --branch
git fetch origin --prune
git worktree list --porcelain
# Requires PyYAML 6. Run launcher tests under Linux or WSL.
bash scripts/validate-mst.sh
python -B -m unittest discover -s tests -p test_skill_registry.py
# A full clone includes the archive. No legacy names are needed.
python -B scripts/restore_archive.py --verify
python -B -m unittest discover -s tests -p test_restore_archive.py
python -B -m unittest discover -s .agents/workstreams/qwen-retention-20261218 -p test_qwen_lessons.py
python3 -B -m unittest discover -s tests -p test_validate_monkeypatch_package.py
python -B -m unittest discover -s .agents/workstreams/lesson-records-20261013 -p test_lesson_records.py
python -B -m unittest discover -s .agents/workstreams/cannbot-operator-evidence-20261217 -p test_operator_evidence.py
python -B -m unittest discover -s .agents/workstreams/310p3-msprof-feedback-20261217 -p "test_*.py"
python -B -m unittest discover -s tests -p test_add_example_reproduction.py
git diff --check
```

The lesson source also passed its original scoped verifier at exact source
816bcb1b. That verifier intentionally compares its historical task scope; use an
isolated read-only checkout at that source for exact replay. The integrated
tree has separate final-tree checks. No NPU run was needed for this governance.
For code changes, run the focused CPU tests; for device claims, follow the
experiment's actual host/container protocol and independent audit.

## 7. Do Not Do

- Do not equate branch count, worktree count or case count with active tasks or
  verified capabilities. Keep snapshots dated.
- Do not overwrite dirty work, discard negative evidence, or merge whole
  experimental histories merely to reduce the branch count.
- Do not reuse stale peer IDs, occupancy, port ownership or absolute timings.
- Do not treat yyp as the old physical host without identity and path proof.
- Do not allocate devices, stop services or release memory pools for repository
  governance. Existing experiment authorizations belong to their own tasks.
- Keep credentials, models, datasets and large raw outputs outside Git.
- Do not change quality conclusions because a speed test improved, or claim
  all Skills work because structural checks pass.

## 8. Recovery / Resume Commands

```text
git log -8 --decorate --oneline
git status --short --branch
git worktree list --porcelain
git ls-remote --heads origin
git show 23ec33d7d692bb77d17fb5b81aabacf57adad5c7:.agents/HANDOFF.md
```

For target-host work, load chicaihong01-host-maintenance, discover the current
user-designated topology entry, prove direct routing and actual repository
identity. The original host path is
`/opt/host/vnf/austinov/model-tuning-lab`; the observed yyp path above is a
separate continuation checkout, not a silently substituted canonical host.
Read the branch's latest handoff before any runtime action.

# AGENTS.md

You are operating as the repository maintainer for Model Tuning Lab.

This Python repository builds a repeatable optimization flywheel for model
inference on Ascend NPUs. It uses a Maintainer Skill Tree.

Canonical sources:

- Skill registry: `.agents/skills.registry.yaml`
- Current handoff: `.agents/HANDOFF.md`
- Open and paused work: `.agents/TASKS.md`
- Default paper optimization goals, dates and acceptance: `.agents/INFERENCE_GOAL.md`
- Maintainer skills: `.agents/skills/**/SKILL.md`
- Experiment records: `.agents/experiments/**`

Before changing code:

1. Identify the task type and target path. For inference or paper work, read
   `.agents/INFERENCE_GOAL.md` before selecting benchmarks. Apply both active
   targets by default unless the user changes them. Do not ask for restatement.
   Run `python3 -B scripts/check-task-ledger.py` on entry. Review expired goals
   separately from current device authorization.
2. Read `.agents/TASKS.md` and `.agents/HANDOFF.md` for current status and next
   actions. Append new goals, retain earlier tasks and check live receipts before
   reporting active work. Record the next action or resumption condition for each
   unfinished task. Run `python3 -B scripts/check-task-ledger.py` after edits.
3. For work bound to `chicaihong01`, use
   `chicaihong01-host-maintenance` before remote or NPU actions.
4. Select the smallest relevant maintainer skills.
5. Follow the selected skills.
6. For tuning work, use `ascend-npu-environment-orientation`,
   `ascend-inference-tuning-loop`, and `ascend-benchmark-evidence`.
   [Choose the objective and verify the active rules](.agents/skills/ascend-inference-tuning-loop/SKILL.md#选路与接续)
   before selecting an implementation. Track explicit paper reproduction separately.
7. Keep credentials, datasets, model weights, checkpoints, and generated
   experiment outputs out of Git.
8. Record the model, framework, hardware, dataset, and measurement protocol
   needed to reproduce performance claims.
9. Commit and push every coherent tuning stage. Record accepted, rejected,
   inconclusive, and failed outcomes; never erase a useful negative result.
10. Keep failed code off the final safe tree by reverting or disabling it in a
   later checkpoint while preserving its history and evidence.
11. Run `./scripts/validate-mst.sh`, plus focused tests when applicable.

Tool-specific files are adapters, not the source of truth.

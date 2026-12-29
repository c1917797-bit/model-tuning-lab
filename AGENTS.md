# AGENTS.md

You are operating as the repository maintainer for Model Tuning Lab.

This Python repository builds a repeatable optimization flywheel for model
inference on Ascend NPUs. It uses a Maintainer Skill Tree.

Canonical sources:

- Skill registry: `.agents/skills.registry.yaml`
- Current handoff: `.agents/HANDOFF.md`
- Maintainer skills: `.agents/skills/**/SKILL.md`
- Experiment records: `.agents/experiments/**`

Before changing code:

1. Identify the task type and target path.
2. Read `.agents/HANDOFF.md` for current status and next actions.
3. For work bound to `chicaihong01`, use
   `chicaihong01-host-maintenance` before remote or NPU actions.
4. Select the smallest relevant maintainer skills.
5. Follow the selected skills.
6. For tuning work, use `ascend-npu-environment-orientation`,
   `ascend-inference-tuning-loop`, `ascend-performance-optimization`, and
   `ascend-benchmark-evidence`.
   When accepting or rejecting an accuracy or model-quality claim, also use
   `ascend-model-quality-evaluation`. Check baseline compatibility before
   scheduling either suite. For a missing operator or a measured kernel
   bottleneck, use `ascend-operator-optimization` and verify model impact
   separately. A routine reproduction does not require a separate kernel run.
   Deliver new local inference-runtime techniques first as a removable,
   disabled-by-default plugin or monkeypatch against the unchanged official
   image; use `runtime-monkeypatch-delivery` for packaging, activation proof,
   rollback, and promotion gates.
7. Keep credentials, datasets, model weights, checkpoints, and generated
   experiment outputs out of Git. The sole dataset exception is the expressly
   approved, byte-pinned `benchmarks/query_rewrite/query_rewrite.jsonl`.
8. Record the model, framework, hardware, dataset, and measurement protocol
   needed to reproduce performance claims.
9. Commit and push every coherent tuning stage. Record accepted, rejected,
   inconclusive, and failed outcomes; never erase a useful negative result.
10. Keep failed code off the final safe tree by reverting or disabling it in a
   later checkpoint while preserving its history and evidence.
11. Run `./scripts/validate-mst.sh`, plus focused tests when applicable.

Tool-specific files are adapters, not the source of truth.

## Model switch P0

For joint model switching, resume from the [full objective and ten acceptance items](docs/SWITCH_GOAL.md).
Use the [required query_rewrite protocol](benchmarks/query_rewrite/README.md)
at fixed batch 1, 5, 8 and 16 after model switches. Check all 357 rows for
each width independently of online concurrency tests. No device access is implied.
Check for reuse or configuration-only changes before considering code generation.
Run the [joint workflow](docs/SWITCH_JOINT.md) with both communication and compute traces.

For offline model adaptation use the [tuning-loop procedure](.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md).
Start with `python -B scripts/switch_loop.py p0 --help`. Keep CPU receipts separate from service measurements.

## Experience checks

Before tuning or making a historical claim, run `python -B scripts/skill_evolution.py --task "TASK" --claim CLAIM` with the actual task and applicable claim from [the guide](docs/SKILL_EVOLUTION.md). Check version and scope. Stop the affected claim on exit 2. A missing match gives no approval.
For measured comparisons use scripts/task_cost.py from task start through release. At task close, run python -B scripts/lesson_review.py and review changed or pending records. Then record the experiment outcome where applicable, review the candidates from `python -B scripts/skill_evolution.py --json` and run `python -B scripts/verify_main.py`. Preserve rejected, failed and inconclusive evidence.

## Paper workflow decisions

For Paper-to-Ascend tasks use [the procedural guide](docs/PAPER_GRAPH.md) and `python -B scripts/paper_graph.py next TRACE` to resume a matching snapshot. Start a new scope if none matches. Record supported outcomes only. No transition grants permission to run, redeploy or rewrite evidence.
For skill changes compare against the reviewed main commit using --base-commit as documented in docs/SKILL_EVOLUTION.md. Review per-workload regressions before promotion.

For automatic offline Paper-to-Ascend graph refinement use [the local optimizer](docs/PG_OPTIMIZER.md). Never treat fault recovery as a new device result.

For paired quality observations use [autonomous graph learning](docs/PG_AUTONOMY.md). Use --publish only for authorized main updates from a trusted checkout. Keep device and deployment gates independent.

## General metric learning

For new metric reports follow [general evolution](docs/GENERAL_EVOLUTION.md). Preview external material with scripts/maintainer_evolution.py --input PATH --scope DOMAIN and retain conflicting evidence for review. Only checked changes to the metric graph may be learned automatically.

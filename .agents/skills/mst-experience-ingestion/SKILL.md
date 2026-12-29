---
name: mst-experience-ingestion
description: Use after a real repository transformation or maintenance session to turn practice experience into structured Maintainer Skill Tree updates instead of unstructured notes.
---

# Experience Ingestion

## Purpose

Turn real practice experience into structured maintainer skills.

The rule is:

```text
Experience enters the repository only when it is structured as skills, registry metadata, evals, examples, or verification rules.
```

## When to use

Use after:

- transforming a real repository,
- validating this skill library on a demo repository,
- discovering a missing transformation step,
- hitting a tool or environment constraint,
- confirming a maintainer workflow preference,
- or seeing a repeated pattern that should guide future agents.

## Inputs

Collect:

- source repository or session name,
- task goal,
- selected skills,
- what worked,
- what failed or caused friction,
- commands that validated the result,
- files changed,
- commit or checkpoint reference when available,
- whether the lesson is general, repository-specific, or tool-specific.

## Classification

Classify each lesson into one of these destinations:

1. Existing skill update
2. New narrow skill
3. Registry metadata
4. Example repository pattern
5. Eval or verification case
6. Tool adapter note
7. Runtime/product boundary rule
8. Git checkpoint policy
9. Audit-correction: an audit finding that was verified to be a false
   positive. The lesson is "an audit can be wrong; verify before fixing"
   and the destination is the originating practice-iteration yaml that
   disproved the finding. This is an ingestable lesson, not a no-op.
10. Do not ingest because it is one-off or not reusable

## Workflow

1. Summarize the practice session in 3 to 7 facts.
2. Extract reusable lessons only.
3. For each lesson, choose the smallest durable destination.
4. Prefer updating an existing skill before adding a new skill.
5. Add a new skill only when the lesson has a distinct trigger and repeatable workflow.
6. Update `.agents/skills.registry.yaml` for new or changed skills.
7. Add or update an eval/example when the lesson can be tested.
8. For deliverable runtime work, link the lesson to its exact version in the
   [source archive](../../../deliveries/README.md) and follow
   [runtime delivery](../runtime-monkeypatch-delivery/SKILL.md). A report or
   a moving branch alone cannot reconstruct a measured plugin.
9. Run `mst-transformation-verification`.
10. If the repository has a confirmed git checkpoint policy, commit and push after validation.

## Ingestion quality gate

A lesson is ready to ingest only if it answers:

- What future task should trigger this knowledge?
- What should the agent do differently next time?
- Where should this knowledge live?
- How can we verify it did not break the skill tree?

## Verification

- Each ingested lesson answers all 4 ingestion quality gate questions: trigger, different action, destination, and verification method.
- The chosen destination for every lesson matches one of the 10 classification items (1–10) listed in the Classification section.
- `./scripts/validate-mst.sh` still passes after all ingestion changes are applied.

## Anti-patterns

Do not:

- paste long retrospectives into README,
- create broad skills from one isolated event,
- store raw chat transcripts as rules,
- duplicate the same lesson across many skills,
- hide tool-specific behavior inside canonical skills,
- or add experience that cannot guide future action.

## Required output

Report:

- practice source,
- lessons ingested,
- destination for each lesson,
- files changed,
- validation result,
- and commit/push status if applicable.

## Model switch feedback

Consult the [reviewed switch decisions](../ascend-inference-tuning-loop/references/switch-lessons.md).
Record the experimental verdict separately from adopting a procedural lesson.
Check the source digest, exact trigger, affected claim and a neighboring case.
Replay the memory inventory. A CPU diagnostic or an engine-only screen must
contribute zero service training samples, even after its lesson is adopted.

For the [model switch loop](../ascend-inference-tuning-loop/SKILL.md#model-switch-loop),
link the selected configuration and matched control to the measured run,
its frozen protocol and the experiment decision. Check source, model,
topology, workload, metric units and evidence identity before reuse. Preserve
the prior and the new observation separately so a reviewer can reproduce
the update. Count each receipt once.

Use a measured rejection as a negative example under its original conditions.
Keep failures and inconclusive runs for diagnosis without inventing numerical
targets. Transfer an estimate only as a prior and validate it on the new
target. A positive estimate cannot override a failed quality check or reopen
a closed route. Send recurring lessons to [skill governance](../mst-skill-governor/SKILL.md)
with a neighboring counterexample before changing policy.

## Candidate extraction

Run `python -B scripts/skill_evolution.py --json` at close. Inspect scope, source and limitations before promoting a candidate. Follow [experience checks](../../../docs/SKILL_EVOLUTION.md).

## Paper decision feedback

Compare reviewed successful and failed decisions under a matching scope using [graph refinement](../../../docs/PAPER_GRAPH.md). Retain rejection reasons, validate on separate cases and review candidate edits before integration.

## Automatic offline refinement

Use the [local optimizer](../../../docs/PG_OPTIMIZER.md) to partition audited decisions, propose edits with a local LLM and retain only improvements on held-out evidence. For automatic promotion use only the separately validated paired evidence workflow. Never repeat a device experiment for graph training.

## Reviewed practice

Run python -B scripts/lesson_review.py --json at close. Review new sources, including historical reports, independently of experimental outcomes. Keep unresolved records pending.

See [review ledger](../../lesson-review.json) for source fingerprints and scope. Check current status before reuse.

## Paired evidence learning

For matched score evidence, follow [autonomous learning](../../../docs/PG_AUTONOMY.md). Run scripts/evolve_paper_graph.py at close with external report storage. Use paired_observations only for triage where no explicit frozen verdict takes precedence. Publish only under existing main authorization.

## Historical decisions

- 每条经验明确触发条件、行为变化、落点和验证方式。按证据问题合并提案与验收记录，保留反例。路由通过率不能代替真实成本变化。 (`lesson-records-20261013`)

See [review history](../../lesson-review.json) for linked evidence and limits.

## General metric learning

Follow [general evolution](../../../docs/GENERAL_EVOLUTION.md) for paired observations in prose, logs or tables. Inspect the source scope, unit, line and digest. Preview with scripts/maintainer_evolution.py --input PATH --scope DOMAIN. Keep unresolved objectives and conflicting units out of promotion.

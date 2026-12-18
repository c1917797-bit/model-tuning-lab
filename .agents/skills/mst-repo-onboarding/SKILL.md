---
name: mst-repo-onboarding
description: Use when an agent first enters this repository, resumes a session, or needs to re-orient after structural changes. Do not use for routine code changes.
---

# Repository Onboarding

## Purpose

Ensure the agent understands this repository's structure, skill tree, and current state before making any changes.

## Workflow

1. Read `AGENTS.md` for the maintainer role and canonical sources.
2. Read `.agents/skills.registry.yaml` for the full skill catalog and selection rules.
3. List all skill directories under `.agents/skills/` and confirm each has a `SKILL.md`.
4. Check for repository-specific docs: `docs/ARCHITECTURE.md`, `CLAUDE.md`, tool adapters.
5. Read `.agents/HANDOFF.md` and `docs/ACTIVE_WORKSTREAMS.md`. Resolve the
   owning branch and check its `.agents/workstreams/<id>/task.json` and
   `HANDOFF.md` against current refs. A merged record is historical.
6. Run `./scripts/validate-mst.sh` and confirm PASS before proceeding.
7. Emit a structured Onboarding Report (see Required Output).

## Onboarding Report

After completing all steps, the agent must report:

```text
## Onboarding Report

- Repository: <path>
- Skills: <count> skills in registry
- Active tasks: <workstream IDs and states from current branches>
- Unconfirmed state: <unreachable branches or missing records>
- Validation: PASS / FAIL (<details>)
- Last significant change: <git log --oneline -1>
- Structural changes since last session: <none / list>
```

## Verification

- `./scripts/validate-mst.sh` must pass.
- Every skill ID in the registry must have a corresponding directory.
- No orphan skill directories without registry entries.

## Anti-patterns

Do not:

- skip reading the registry before starting work,
- start editing files before completing all workflow steps,
- assume the repository structure is unchanged from a previous session,
- claim readiness with a failed check (record the failure and repair in scope),
- or treat onboarding as optional because "I was here yesterday."

## When to re-onboard

Re-run this skill when:

- the agent is unsure about current state,
- the registry has been modified since last session,
- new skills have been added or removed,
- the agent is resuming after a checkpoint.
